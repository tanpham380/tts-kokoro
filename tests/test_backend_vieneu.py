"""Tests for the VieNeu backend: phonemizer, decoder, splitting, fitting."""

import numpy as np
import pytest
from fakes import FakeSDK

from app.backends.vieneu import (
    SAMPLE_RATE,
    SDK_CHUNK_CHARS,
    SpeakerProfileCache,
    VieNeuDecoder,
    VieNeuPhonemizer,
    fit_text,
    split_sentences,
)


class _StubPipeline:
    """sea-g2p stand-in: rune count equals character count."""

    def run(self, text: str, punc_norm: bool = True) -> str:
        return text


def test_sample_rate_is_48k():
    assert SAMPLE_RATE == 48000


def test_phonemizer_passes_text_through_and_counts_runes():
    phonemizer = VieNeuPhonemizer(factory=_StubPipeline)
    text, runes = phonemizer.phonemize("Xin chào world")
    assert text == "Xin chào world"
    assert runes == len("Xin chào world")


def test_decoder_passes_voice_speed_ref_and_disables_watermark():
    sdk = FakeSDK()
    decoder = VieNeuDecoder("repo", sdk=sdk)
    # speed 1.0 keeps the call in-process: the speed path shells out to ffmpeg.
    audio = decoder.decode("Xin chào.", "Hải Đăng", 1.0, ref_audio="/tmp/ref.wav")
    kind, text, kwargs = sdk.calls[0]
    assert kind == "infer"
    assert text == "Xin chào."
    assert kwargs["voice"] == "Hải Đăng"
    # Speed is never an SDK argument on v3 Turbo: the decoder resamples the
    # decoded array instead (see the resample test below).
    assert "speed" not in kwargs
    assert kwargs["ref_audio"] == "/tmp/ref.wav"
    assert kwargs["apply_watermark"] is False
    # The SDK re-splits grouped text at sentence boundaries and inserts its
    # natural pauses below this budget; the temperature drives sampling.
    assert kwargs["max_chars"] == SDK_CHUNK_CHARS
    assert kwargs["temperature"] == 0.8
    assert audio.dtype == np.float32

    # The streaming call carries the same kwargs, also without speed.
    list(decoder.decode_stream("Xin chào.", "Hải Đăng", 1.0, ref_audio="/tmp/ref.wav"))
    kind, text, kwargs = sdk.calls[1]
    assert kind == "infer_stream"
    assert kwargs["voice"] == "Hải Đăng"
    assert "speed" not in kwargs
    assert kwargs["ref_audio"] == "/tmp/ref.wav"
    assert kwargs["apply_watermark"] is False


def test_decoder_forwards_temperature_to_the_sdk():
    sdk = FakeSDK()
    decoder = VieNeuDecoder("repo", sdk=sdk)
    decoder.decode("X.", "Hải Đăng", 1.0, temperature=1.3)
    assert sdk.calls[0][2]["temperature"] == 1.3
    list(decoder.decode_stream("X.", "Hải Đăng", 1.0, temperature=0.5))
    assert sdk.calls[1][2]["temperature"] == 0.5
    decoder.decode_batch(["X.", "Y."], "Hải Đăng", 1.0, temperature=1.1)
    assert sdk.calls[2][2]["temperature"] == 1.1


def test_decoder_resamples_after_decode_and_leaves_speed_one_untouched():
    class _ToneSDK:
        """Returns a 440 Hz tone so the speed path is checkable by pitch."""

        def __init__(self) -> None:
            self.calls: list[dict] = []

        def infer(self, text: str, **kwargs) -> np.ndarray:
            self.calls.append(kwargs)
            # 0.1 s of 440 Hz at the decoder's real 48 kHz rate.
            t = np.arange(4800, dtype=np.float64) / 48000.0
            return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    sdk = _ToneSDK()
    decoder = VieNeuDecoder("repo", sdk=sdk)

    # speed == 1.0: the decoder's array comes back unchanged, byte for byte.
    native = sdk.infer("", voice="v", apply_watermark=False)
    assert np.array_equal(decoder.decode("X.", "v", 1.0), native)

    # speed == 1.2: length scales by 1/1.2 and the pitch stays at 440 Hz.
    # Linear interpolation would have pushed it to 528 Hz.
    fast = decoder.decode("X.", "v", 1.2)
    assert len(fast) == pytest.approx(4800 / 1.2, rel=0.05)
    spec = np.abs(np.fft.rfft(fast * np.hanning(fast.size)))
    assert abs(np.argmax(spec) * 48000 / fast.size - 440) < 20
    assert "speed" not in sdk.calls[0]


def test_decoder_stream_yields_float32_chunks():
    sdk = FakeSDK()
    decoder = VieNeuDecoder("repo", sdk=sdk)
    chunks = list(decoder.decode_stream("Xin chào.", "Hải Đăng", 1.0))
    assert len(chunks) == 2
    assert all(chunk.dtype == np.float32 for chunk in chunks)
    assert sdk.calls[0][0] == "infer_stream"
    assert sdk.calls[0][2]["apply_watermark"] is False


def test_split_sentences_keeps_terminators_attached():
    parts = split_sentences("Câu một. Câu hai!\nCâu ba?")
    assert parts == ["Câu một.", "Câu hai!", "Câu ba?"]


def test_split_sentences_spares_decimals_abbreviations_and_urls():
    # Decimals never break: the period has no whitespace after it.
    assert split_sentences("Nó là 3.14 và 1.000 đồng.") == ["Nó là 3.14 và 1.000 đồng."]
    # Abbreviation periods do not break the sentence.
    assert split_sentences("Sống ở TP.HCM nay.") == ["Sống ở TP.HCM nay."]
    assert split_sentences("Dr. Smith nói. Rồi.") == ["Dr. Smith nói.", "Rồi."]
    # URLs do not break.
    assert split_sentences("Xem https://vieneu.io/a.b rồi.") == [
        "Xem https://vieneu.io/a.b rồi."
    ]
    # v.v. has no space after its periods, so it never breaks either.
    assert split_sentences("Nhiều thứ v.v. cả.") == ["Nhiều thứ v.v. cả."]


def test_clause_end_finds_the_first_clause_break():
    from app.backends.vieneu import clause_end

    assert clause_end("Chào bạn, hôm nay trời đẹp.") == len("Chào bạn,")
    assert clause_end("Không có ngắt ở đây nhé") is None


class _EnrollingSDK(FakeSDK):
    """FakeSDK plus the enrollment surface the real SDK has."""

    def __init__(self) -> None:
        super().__init__()
        self.enrolled: list[tuple[str, str]] = []
        self.removed: list[str] = []

    def add_voice(self, name: str, ref_audio: str, **kwargs) -> None:
        self.enrolled.append((name, ref_audio))

    def remove_voice(self, name: str, save: bool = False) -> None:
        self.removed.append(name)


def test_speaker_profile_cache_enrolls_once_and_reuses(tmp_path):
    sdk = _EnrollingSDK()
    decoder = VieNeuDecoder("repo", sdk=sdk)
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"RIFFxxxxWAVEfmt ")
    decoder.decode("A.", "Hải Đăng", 1.0, ref_audio=str(ref))
    decoder.decode("B.", "Hải Đăng", 1.0, ref_audio=str(ref))
    decoder.decode("C.", "Hải Đăng", 1.0, ref_audio=str(ref))
    # One enrollment for three requests with the same reference.
    assert len(sdk.enrolled) == 1
    handle = sdk.enrolled[0][0]
    assert handle.startswith("_clone_")
    assert sdk.calls[0][2]["voice"] == handle
    assert "ref_audio" not in sdk.calls[0][2]
    stats = decoder.speakers.stats()
    assert stats == {"entries": 1, "hits": 2, "misses": 1, "evictions": 0}


def test_speaker_profile_cache_evicts_lru_and_calls_remove(tmp_path):
    sdk = _EnrollingSDK()
    decoder = VieNeuDecoder("repo", sdk=sdk)
    decoder.speakers = SpeakerProfileCache(max_entries=2)
    refs = []
    for i in range(3):
        ref = tmp_path / f"ref{i}.wav"
        ref.write_bytes(bytes([i]) * 16)
        refs.append(str(ref))
        decoder.decode("A.", "Hải Đăng", 1.0, ref_audio=str(ref))
    # Third enrollment evicted the first.
    assert decoder.speakers.stats()["evictions"] == 1
    assert sdk.removed == [sdk.enrolled[0][0]]


def test_fit_text_splits_over_limit_at_clause_breaks():
    phonemizer = VieNeuPhonemizer(factory=_StubPipeline)
    text = "một, hai, ba, " * 60
    parts = fit_text(text, phonemizer, 510)
    assert len(parts) > 1
    assert all(len(part) <= 510 for part in parts)
    # Nothing is rejected and nothing is lost.
    assert "".join(parts) == text


def test_fit_text_respects_depth_cap_on_boundary_less_text():
    phonemizer = VieNeuPhonemizer(factory=_StubPipeline)
    text = "x" * 2000
    parts = fit_text(text, phonemizer, 510)
    assert len(parts) <= 256
    assert "".join(parts) == text


def test_fit_text_leaves_short_text_alone():
    phonemizer = VieNeuPhonemizer(factory=_StubPipeline)
    assert fit_text("Ngắn.", phonemizer, 510) == ["Ngắn."]


def test_build_sdk_points_onnx_dir_at_a_local_mount(tmp_path, monkeypatch):
    """A mounted model directory must not reach hf_hub_download as a repo id."""
    import sys
    import types

    from app.backends import vieneu as vienu_module

    calls: list[dict] = []

    def fake_vieneu(**kwargs):
        calls.append(kwargs)
        return object()

    module = types.ModuleType("vieneu")
    module.Vieneu = fake_vieneu
    monkeypatch.setitem(sys.modules, "vieneu", module)

    mount = tmp_path / "model"
    onnx_update = mount / "onnx_update"
    onnx_update.mkdir(parents=True)
    (onnx_update / "vieneu_prefill.onnx").write_bytes(b"")

    vienu_module._build_sdk(str(mount), "fp32", "cpu")
    assert calls[0]["onnx_dir"] == str(mount / "onnx_update")

    # No onnx_int8 folder: use the available local graphs instead of the hub.
    vienu_module._build_sdk(str(mount), "int8", "cpu")
    assert calls[1]["onnx_dir"] == str(mount / "onnx_update")

    vienu_module._build_sdk("pnnbao-ump/VieNeu-TTS-v3-Turbo", "fp32", None)
    assert "onnx_dir" not in calls[2]


def test_build_sdk_finds_graphs_at_repo_root(tmp_path, monkeypatch):
    """Some mounted models place ONNX graph files at the repo root."""
    import sys
    import types

    from app.backends import vieneu as vienu_module

    calls: list[dict] = []

    def fake_vieneu(**kwargs):
        calls.append(kwargs)
        return object()

    module = types.ModuleType("vieneu")
    module.Vieneu = fake_vieneu
    monkeypatch.setitem(sys.modules, "vieneu", module)

    mount = tmp_path / "model"
    mount.mkdir()
    (mount / "vieneu_prefill.onnx").write_bytes(b"")

    vienu_module._build_sdk(str(mount), "int8", "cpu")
    assert calls[0]["onnx_dir"] == str(mount)
