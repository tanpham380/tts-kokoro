"""Request models and the OpenAI error envelope.

The error shape matters as much as the success shape: OpenAI SDKs read
``error.message`` / ``error.type`` / ``error.code``, and GPUStack surfaces
``error.code`` in its UI, so everything the server raises goes through
:class:`APIError` rather than FastAPI's default ``{"detail": ...}``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import (
    DEFAULT_RESPONSE_FORMAT,
    DEFAULT_SERVED_NAME,
    RESPONSE_FORMATS,
    STREAM_FORMATS,
    Settings,
)

#: Type string OpenAI uses for each status code we can return.
_ERROR_TYPES: dict[int, str] = {
    400: "invalid_request_error",
    401: "authentication_error",
    404: "invalid_request_error",
    409: "invalid_request_error",
    413: "invalid_request_error",
    422: "invalid_request_error",
    429: "rate_limit_error",
    500: "server_error",
    503: "server_error",
}


class APIError(Exception):
    """An error rendered as an OpenAI ``{"error": {...}}`` body."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        code: str | None = None,
        param: str | None = None,
        retry_after: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.param = param
        #: Seconds a client should wait before retrying. Only meaningful on a
        #: 503; rendered as the ``Retry-After`` header.
        self.retry_after = retry_after
        #: Extra structured detail (e.g. per-clip dataset reasons). Merged into
        #: the error object when present, so the envelope shape never changes.
        self.details = details

    @property
    def error_type(self) -> str:
        return _ERROR_TYPES.get(self.status_code, "invalid_request_error")

    def headers(self) -> dict[str, str]:
        """Response headers this error implies.

        ``Retry-After`` is only sent on a 503, and only when a wait was
        estimated — a bare ``Retry-After: 0`` would invite an immediate retry
        storm, which is the opposite of what backpressure is for.
        """
        if self.status_code == 503 and self.retry_after is not None:
            return {"Retry-After": str(max(1, round(self.retry_after)))}
        return {}

    def payload(self) -> dict[str, Any]:
        error: dict[str, Any] = {
            "message": self.message,
            "type": self.error_type,
            "param": self.param,
            "code": self.code,
        }
        if self.details:
            error["details"] = self.details
        return {"error": error}


class SpeechRequest(BaseModel):
    """Body of ``POST /v1/audio/speech``.

    Supports OpenAI standard fields as well as GPUStack TTS Playground /
    CustomVoice fields: ``task_type``, ``language``, ``instructions``,
    ``reference_audio`` / ``ref_audio`` (voice cloning), ``ref_text``,
    ``format`` and ``enable_streaming`` aliases, and ``text`` / ``prompt``
    input aliases.
    """

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    model: str = Field(default=DEFAULT_SERVED_NAME)
    input: str = Field(
        default="", description="Text to synthesize, Vietnamese or English"
    )
    text: str | None = Field(default=None, description="Alternative alias for input")
    prompt: str | None = Field(default=None, description="Alternative alias for input")

    voice: str | None = Field(default=None)
    response_format: str = Field(default=DEFAULT_RESPONSE_FORMAT)
    format: str | None = Field(
        default=None, description="GPUStack alias for response_format"
    )

    speed: float = Field(default=1.0)
    stream_format: Literal["sse", "audio"] | None = Field(default=None)
    stream: bool | None = Field(default=None)
    enable_streaming: bool | None = Field(
        default=None, description="GPUStack alias for stream"
    )

    # --- GPUStack Advanced Parameters ---
    task_type: str | None = Field(default=None)
    language: str | None = Field(default="vi")
    instructions: str | None = Field(default=None)
    max_new_tokens: int | None = Field(default=None)
    reference_audio: str | None = Field(default=None)
    ref_audio: str | None = Field(default=None)
    transcript_of_reference_audio: str | None = Field(default=None)
    ref_text: str | None = Field(default=None)
    use_speaker_embedding_only: bool | None = Field(default=None)

    @model_validator(mode="before")
    @classmethod
    def _normalize_gpustack_and_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        # 1. Alias input / text / prompt
        input_val = data.get("input")
        if not input_val or not str(input_val).strip():
            fallback_text = data.get("text") or data.get("prompt")
            if fallback_text and str(fallback_text).strip():
                data["input"] = str(fallback_text).strip()

        # 2. Alias format -> response_format
        fmt = data.get("format")
        if fmt and str(fmt).strip():
            cur_resp = data.get("response_format")
            if not cur_resp or cur_resp == DEFAULT_RESPONSE_FORMAT:
                data["response_format"] = str(fmt).strip().lower()

        # 3. Alias enable_streaming -> stream
        if "enable_streaming" in data and "stream" not in data:
            data["stream"] = bool(data["enable_streaming"])

        # 4. Alias ref_audio -> reference_audio
        if "ref_audio" in data and not data.get("reference_audio"):
            data["reference_audio"] = data["ref_audio"]

        # 5. Alias ref_text -> transcript_of_reference_audio
        if "ref_text" in data and not data.get("transcript_of_reference_audio"):
            data["transcript_of_reference_audio"] = data["ref_text"]

        # 6. Sanitize empty strings to None (Fixes GPUStack Issue #4565)
        for key in (
            "reference_audio",
            "ref_audio",
            "transcript_of_reference_audio",
            "ref_text",
        ):
            if key in data and isinstance(data[key], str) and not data[key].strip():
                data[key] = None

        return data

    @field_validator("input")
    @classmethod
    def _input_not_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("input must not be empty")
        return value

    @field_validator("speed")
    @classmethod
    def _speed_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("speed must be positive")
        return value

    @field_validator("response_format")
    @classmethod
    def _known_format(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in RESPONSE_FORMATS:
            raise ValueError(
                f"response_format must be one of {', '.join(RESPONSE_FORMATS)}"
            )
        return value

    @field_validator("stream_format")
    @classmethod
    def _known_stream_format(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip().lower()
        if value not in STREAM_FORMATS:
            raise ValueError(
                f"stream_format must be one of {', '.join(STREAM_FORMATS)}"
            )
        return value

    @field_validator("language")
    @classmethod
    def _normalize_language(cls, value: str | None) -> str | None:
        if not value:
            return "vi"
        val = value.strip().lower()
        if val in ("vietnamese", "tiếng việt", "vi-vn"):
            return "vi"
        if val in ("english", "tiếng anh", "en-us", "en-gb"):
            return "en"
        return val

    @field_validator("max_new_tokens")
    @classmethod
    def _positive_tokens(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError("max_new_tokens must be positive")
        return value

    def check_limits(self, settings: Settings) -> None:
        """Reject inputs the server is configured not to serve."""
        if settings.max_text_chars and len(self.input) > settings.max_text_chars:
            raise APIError(
                f"input is {len(self.input)} characters, which exceeds the "
                f"configured limit of {settings.max_text_chars}",
                status_code=413,
                code="input_too_long",
                param="input",
            )


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "local"
    language: str = "vi"
    sample_rate: int = 48000
    voices: int = 0


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


class VoiceCard(BaseModel):
    id: str
    name: str
    voice_id: str
    language: str
    gender: str
    style: str
    kind: Literal["preset", "cloned", "trained"] = "preset"
    device: Literal["any", "gpu"] = "any"
    state: str = "ready"
    #: Consent record for cloned and trained voices; null for presets.
    consent_owner: str | None = None
    consent_date: str | None = None
    consent_source: str | None = None


class VoiceList(BaseModel):
    object: Literal["list"] = "list"
    data: list[VoiceCard]


class HealthResponse(BaseModel):
    status: Literal["ok", "loading", "error"]
    engine: str = "vieneu-v3-turbo"
    model: str
    loaded: bool
    loading: bool
    device: str | None = None
    voices: int = 0
    version: str = ""
    error: str | None = None


class TrainClip(BaseModel):
    """One clip of a JSON training upload."""

    file_b64: str = Field(description="Base64-encoded audio clip (wav/flac/ogg/mp3)")
    text: str = Field(description="Transcript of the clip")


class TrainSubmitRequest(BaseModel):
    """Body of a JSON ``POST /v1/voices/train``."""

    name: str = Field(description="Voice name; must not collide with an existing voice")
    clips: list[TrainClip] = Field(min_length=1)


class TrainJobView(BaseModel):
    """One training job as returned by the train routes."""

    id: str
    name: str
    state: str
    reason: str | None = None
    error: str | None = None
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    phase_seconds: dict[str, float] = Field(default_factory=dict)
    wer: float | None = None
    voice_id: str | None = None
    clips: int = 0
    total_seconds: float = 0.0
