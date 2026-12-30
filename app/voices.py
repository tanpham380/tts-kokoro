"""The voice registry: ``data/voices.json`` plus presets merged at startup.

Three kinds of voice live here:

* ``preset`` — the 25 built-in v3 Turbo voices, merged from
  ``vieneu.list_preset_voices()`` when the engine loads.
* ``cloned`` — voices enrolled from a reference clip.
* ``trained`` — LoRA fine-tunes registered by the training service; each
  carries the merged model directory that serves it.

The registry file is data, not code. ``resolve`` keeps the historical order
(canonical id, OpenAI alias, label, composite prefixes, separator-free match)
and trained ids resolve through the same path because they are entries like
any other. Hot reload swaps the entry tuple under a lock; in-flight jobs keep
the voice object they resolved.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("vieneu_server.voices")

#: Voice kinds. ``preset`` ships with the SDK, ``cloned`` and ``trained`` are
#: added at runtime and persisted in the registry file.
KINDS = ("preset", "cloned", "trained")

#: Devices. ``gpu`` voices are listed everywhere but served only on CUDA;
#: asking for one on a CPU deployment returns 503 + Retry-After.
DEVICES = ("any", "gpu")

#: The twelve names OpenAI's ``tts-1`` accepts, pinned to v3 Turbo presets of
#: the matching gender. Clients that hard-code ``alloy`` or ``nova`` get
#: Vietnamese speech instead of a 400. An alias whose target preset is absent
#: is skipped, so the map never breaks after a preset rename.
OPENAI_VOICE_ALIASES: dict[str, str] = {
    "alloy": "Mai Anh",
    "ash": "Hải Đăng",
    "ballad": "Thiện Minh",
    "coral": "Trúc Ly",
    "echo": "Đức Trí",
    "fable": "Mỹ Duyên",
    "marin": "Ngọc Trân",
    "nova": "Trúc Ly",
    "onyx": "Adam bựa",
    "sage": "Ngọc Huyền",
    "shimmer": "Thùy Dung",
    "verse": "Quang Sơn",
    "cedar": "Thái Sơn",
}

#: Accepted as a prefix on a voice id and stripped, e.g. ``vi_Mai Anh``.
_COMPOSITE_PREFIXES = (
    "vi_vn_female_",
    "vi_vn_male_",
    "vi_vn_",
    "vn_female_",
    "vn_male_",
    "vn_",
    "vi_female_",
    "vi_male_",
    "vi_",
    "v_",
    "female_",
    "male_",
)


@dataclass(frozen=True, slots=True)
class VoiceEntry:
    """One voice, described well enough to advertise over HTTP and to serve."""

    id: str
    label: str
    kind: str = "preset"
    backend: str = "vieneu"
    device: str = "any"
    #: Merged model directory for trained voices; None for presets and clones.
    model_dir: str | None = None
    #: Per-voice ``voices.json`` payload written by the training service.
    voices_json: str | None = None
    gender: str = ""
    style: str = "general"
    language: str = "vi-VN"
    #: Training state for trained voices; ``ready`` once registered.
    state: str = "ready"
    created_at: float | None = None
    #: Consent record for cloned and trained voices: who owns the voice,
    #: when consent was given, and which clip it came from. Presets have none.
    consent_owner: str | None = None
    consent_date: str | None = None
    consent_source: str | None = None

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "label": self.label,
            "kind": self.kind,
            "backend": self.backend,
            "device": self.device,
            "gender": self.gender,
            "style": self.style,
            "language": self.language,
            "state": self.state,
        }
        if self.model_dir is not None:
            data["model_dir"] = self.model_dir
        if self.voices_json is not None:
            data["voices_json"] = self.voices_json
        if self.created_at is not None:
            data["created_at"] = self.created_at
        if self.consent_owner is not None:
            data["consent_owner"] = self.consent_owner
        if self.consent_date is not None:
            data["consent_date"] = self.consent_date
        if self.consent_source is not None:
            data["consent_source"] = self.consent_source
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> VoiceEntry:
        return cls(
            id=str(data["id"]),
            label=str(data.get("label") or data["id"]),
            kind=str(data.get("kind") or "preset"),
            backend=str(data.get("backend") or "vieneu"),
            device=str(data.get("device") or "any"),
            model_dir=data.get("model_dir"),
            voices_json=data.get("voices_json"),
            gender=str(data.get("gender") or ""),
            style=str(data.get("style") or "general"),
            language=str(data.get("language") or "vi-VN"),
            state=str(data.get("state") or "ready"),
            created_at=data.get("created_at"),
            consent_owner=data.get("consent_owner"),
            consent_date=data.get("consent_date"),
            consent_source=data.get("consent_source"),
        )


class VoiceError(ValueError):
    """Raised for a voice name that cannot be resolved."""


def _normalise(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def _clean(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def preset_entries(presets: Iterable[tuple[str, str]]) -> tuple[VoiceEntry, ...]:
    """Turn ``list_preset_voices()`` ``(label, voice_id)`` pairs into entries.

    The SDK label carries a ``⭐ `` editors'-pick prefix and a `` — description``
    suffix; the registry keeps the bare name as the label and the description
    as the style.
    """
    entries: list[VoiceEntry] = []
    for label, voice_id in presets:
        clean = label.removeprefix("⭐ ").strip()
        name, _, description = clean.partition(" — ")
        entries.append(
            VoiceEntry(
                id=voice_id,
                label=name,
                kind="preset",
                device="any",
                style=description or "general",
            )
        )
    return tuple(entries)


class VoiceRegistry:
    """The live voice list: presets merged over the persisted registry.

    Persistence is SQLite (the single source of truth). When a :class:`Store`
    is given, entries load from and write to the ``voices`` table; the legacy
    ``data/voices.json`` file is migrated once by :meth:`migrate_json` and
    then dropped. Without a store the registry falls back to the JSON file,
    which keeps the fake-double tests file-based.
    """

    def __init__(
        self,
        path: str | Path = "data/voices.json",
        presets: Iterable[VoiceEntry] = (),
        store: Any | None = None,
    ) -> None:
        self.path = Path(path)
        self._store = store
        self._lock = threading.RLock()
        self._presets: tuple[VoiceEntry, ...] = tuple(presets)
        self._file_entries: tuple[VoiceEntry, ...] = ()
        self._entries: tuple[VoiceEntry, ...] = ()
        self._load_file()
        self._merge()

    # -- internals -----------------------------------------------------------

    def _load_file(self) -> None:
        if self._store is not None:
            self._file_entries = tuple(
                VoiceEntry.from_json(row) for row in self._store.voices_all()
            )
            return
        if not self.path.is_file():
            self._file_entries = ()
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("registry file %s unreadable: %s", self.path, exc)
            self._file_entries = ()
            return
        voices = data.get("voices") if isinstance(data, dict) else data
        if not isinstance(voices, list):
            logger.warning("registry file %s has no voices list", self.path)
            self._file_entries = ()
            return
        self._file_entries = tuple(
            VoiceEntry.from_json(item) for item in voices if isinstance(item, dict)
        )

    def migrate_json(self) -> bool:
        """Move ``data/voices.json`` into SQLite once, then drop the file.

        Idempotent: does nothing when the store already has rows or the JSON
        file is gone. The old file is never overwritten before the migrate;
        it is deleted only after its rows are in.
        """
        if self._store is None or self._store.voices_count() > 0:
            return False
        if not self.path.is_file():
            return False
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("cannot migrate %s: %s", self.path, exc)
            return False
        voices = data.get("voices") if isinstance(data, dict) else data
        if not isinstance(voices, list):
            return False
        for item in voices:
            if isinstance(item, dict) and item.get("id"):
                self._store.voice_upsert(VoiceEntry.from_json(item).to_json())
        self.path.unlink(missing_ok=True)
        # Re-read the new source so the migrated entries are live at once.
        self._load_file()
        self._merge()
        logger.info("migrated %d voices from %s into SQLite", len(voices), self.path)
        return True

    def _merge(self) -> None:
        """Presets first (SDK order), then file entries that do not shadow them."""
        preset_ids = {p.id for p in self._presets}
        merged = [*self._presets]
        merged.extend(e for e in self._file_entries if e.id not in preset_ids)
        self._entries = tuple(merged)

    # -- public surface ------------------------------------------------------

    @property
    def lock(self) -> threading.RLock:
        """The swap lock. Hot reloads take it alongside the registry swap."""
        return self._lock

    def entries(self) -> tuple[VoiceEntry, ...]:
        with self._lock:
            return self._entries

    def get(self, voice_id: str) -> VoiceEntry | None:
        with self._lock:
            for entry in self._entries:
                if entry.id == voice_id:
                    return entry
        return None

    def merge_presets(self, presets: Iterable[VoiceEntry]) -> None:
        """Replace the preset set (called once at engine load) and re-merge."""
        with self._lock:
            self._presets = tuple(presets)
            self._merge()

    def reload(self) -> None:
        """Re-read the registry file and swap the entry tuple under the lock.

        In-flight jobs keep the voice object they resolved: the swap replaces
        the tuple, it never mutates an entry.
        """
        with self._lock:
            self._load_file()
            self._merge()
            logger.info("voice registry reloaded: %d entries", len(self._entries))

    def append(self, entry: VoiceEntry) -> None:
        """Persist ``entry`` (SQLite row, or the JSON file as fallback).

        The live entry tuple is re-merged right away, so the engine resolves
        the new voice without waiting for a :meth:`reload`.
        """
        with self._lock:
            if self._store is not None:
                self._store.voice_upsert(entry.to_json())
                self._load_file()
                self._merge()
                return
            self._load_file()
            kept = [e for e in self._file_entries if e.id != entry.id]
            kept.append(entry)
            self._write_file(kept)
            self._file_entries = tuple(kept)
            self._merge()

    def remove(self, voice_id: str) -> None:
        """Drop an entry (WER-gate rollback); re-merge immediately."""
        with self._lock:
            if self._store is not None:
                self._store.voice_delete(voice_id)
                self._load_file()
                self._merge()
                return
            self._load_file()
            kept = [e for e in self._file_entries if e.id != voice_id]
            self._write_file(kept)
            self._file_entries = tuple(kept)
            self._merge()

    def _write_file(self, entries: list[VoiceEntry]) -> None:
        payload = {"version": 1, "voices": [e.to_json() for e in entries]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        tmp.replace(self.path)

    def resolve(self, name: str | None, default: str) -> VoiceEntry:
        """Map a client-supplied voice name onto a registry entry.

        Keeps the historical order: canonical id, OpenAI alias, label,
        composite prefixes (``vi_vn_female_``, ``vi_``, ``female_``, …),
        separator-free match. Trained ids resolve through the same path.
        Raises :class:`VoiceError` when nothing matches.
        """
        with self._lock:
            entries = self._entries
        candidate = _normalise(name) if name else ""
        if not candidate:
            return self._require_id(default, entries)

        # Direct match on canonical id or OpenAI alias
        entry = self._by_id(candidate, entries)
        if entry is not None:
            return entry
        alias = OPENAI_VOICE_ALIASES.get(candidate)
        if alias is not None:
            aliased = self._by_id(_normalise(alias), entries)
            if aliased is not None:
                return aliased

        # Check direct match with label
        for voice in entries:
            if _normalise(voice.label) == candidate:
                return voice

        # Strip composite prefixes like vi_vn_, vn_, vi_, female_, male_
        stripped = candidate
        for prefix in _COMPOSITE_PREFIXES:
            if stripped.startswith(prefix):
                stripped = stripped[len(prefix) :]
                break

        entry = self._by_id(stripped, entries)
        if entry is not None:
            return entry
        alias = OPENAI_VOICE_ALIASES.get(stripped)
        if alias is not None:
            aliased = self._by_id(_normalise(alias), entries)
            if aliased is not None:
                return aliased
        for voice in entries:
            if _normalise(voice.label) == stripped:
                return voice

        # Try matching without any separators (e.g. maianh == Mai Anh)
        clean_target = _clean(candidate)
        for v in entries:
            clean_id = _clean(v.id)
            if clean_target.endswith(clean_id) or clean_target == clean_id:
                return v
        for alias_name, v_id in OPENAI_VOICE_ALIASES.items():
            clean_alias = _clean(alias_name)
            if clean_target.endswith(clean_alias) or clean_target == clean_alias:
                target = self._by_id(_normalise(v_id), entries)
                if target is not None:
                    return target

        known = ", ".join(v.id for v in entries)
        raise VoiceError(f"unknown voice {name!r}; known voices: {known}")

    def _require_id(self, voice_id: str, entries: tuple[VoiceEntry, ...]) -> VoiceEntry:
        entry = self._by_id(_normalise(voice_id), entries)
        if entry is None:
            raise VoiceError(f"unknown default voice {voice_id!r}")
        return entry

    @staticmethod
    def _by_id(voice_id: str, entries: tuple[VoiceEntry, ...]) -> VoiceEntry | None:
        for entry in entries:
            if _normalise(entry.id) == voice_id:
                return entry
        return None

    def catalogue(self) -> list[dict[str, Any]]:
        """The JSON shape used by ``/v1/voices``, trained voices included."""
        with self._lock:
            entries = self._entries
        return [describe(v) for v in entries]


def describe(voice: VoiceEntry) -> dict[str, Any]:
    """The JSON shape of one voice for ``/v1/voices``."""
    return {
        "id": voice.id,
        "name": voice.label,
        "voice_id": voice.id,
        "language": voice.language,
        "gender": voice.gender,
        "style": voice.style,
        "kind": voice.kind,
        "device": voice.device,
        "state": voice.state,
        "consent_owner": voice.consent_owner,
        "consent_date": voice.consent_date,
        "consent_source": voice.consent_source,
    }
