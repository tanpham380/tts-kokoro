"""Request models and the OpenAI error envelope.

The error shape matters as much as the success shape: OpenAI SDKs read
``error.message`` / ``error.type`` / ``error.code``, and GPUStack surfaces
``error.code`` in its UI, so everything the server raises goes through
:class:`APIError` rather than FastAPI's default ``{"detail": ...}``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import (
    DEFAULT_RESPONSE_FORMAT,
    DEFAULT_SERVED_NAME,
    RESPONSE_FORMATS,
    SAMPLE_RATES,
    STREAM_FORMATS,
    TEMPERATURE_MAX,
    TEMPERATURE_MIN,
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

    OpenAI-standard fields only: ``model``, ``input``, ``voice``,
    ``response_format``, ``speed`` and ``instructions`` (standard for
    gpt-4o-mini-tts; the v3 Turbo backbone has no instruction path, so the
    server accepts and ignores it). Two documented server extensions ride
    along: ``stream`` or ``stream_format`` for SSE/raw streaming, and
    ``reference_audio`` for cloned voices. Unknown fields are ignored, like
    OpenAI does.
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    model: str = Field(default=DEFAULT_SERVED_NAME)
    input: str = Field(
        default="", description="Text to synthesize, Vietnamese or English"
    )

    voice: str | None = Field(default=None)
    response_format: str = Field(default=DEFAULT_RESPONSE_FORMAT)

    speed: float = Field(default=1.0)
    instructions: str | None = Field(default=None)

    # --- documented server extensions -----------------------------------------
    stream: bool | None = Field(default=None)
    stream_format: Literal["sse", "audio"] | None = Field(default=None)
    reference_audio: str | None = Field(default=None)
    #: Output sample rate for telephony clients (48 kHz native by default).
    sample_rate: int | None = Field(default=None)
    #: Backbone sampling temperature: prosodic variation (0.2..1.5, 0.8 default).
    temperature: float | None = Field(default=None)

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

    @field_validator("sample_rate")
    @classmethod
    def _known_sample_rate(cls, value: int | None) -> int | None:
        if value is None:
            return None
        if value not in SAMPLE_RATES:
            raise ValueError(
                f"sample_rate must be one of {', '.join(map(str, SAMPLE_RATES))}"
            )
        return value

    @field_validator("temperature")
    @classmethod
    def _known_temperature(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if not (TEMPERATURE_MIN <= value <= TEMPERATURE_MAX):
            raise ValueError(
                f"temperature must be between {TEMPERATURE_MIN} and {TEMPERATURE_MAX}"
            )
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
