"""Application error types.

Every error that reaches the user carries a human-readable ``message`` and, where possible, a
``hint`` describing how to recover (retry, pick another backend, download a model...). Routers
raise these; ``app.main`` maps them to JSON responses of shape
``{"error": {"code", "message", "hint", "details"}}``. Job handlers raise them too, and the job
runner stores message + hint on the failed job.
"""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    status_code: int = 400
    code: str = "app_error"

    def __init__(
        self,
        message: str,
        *,
        hint: str | None = None,
        details: dict[str, Any] | None = None,
        status_code: int | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.details = details or {}
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "hint": self.hint,
            "details": self.details,
        }


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ValidationError(AppError):
    status_code = 422
    code = "validation_error"


class ConflictError(AppError):
    status_code = 409
    code = "conflict"


class MediaError(AppError):
    """FFmpeg/FFprobe failures, unsupported or corrupt media."""

    status_code = 422
    code = "media_error"


class ModelUnavailableError(AppError):
    """A requested backend is not installed, has no weights, or failed validation."""

    status_code = 503
    code = "model_unavailable"


class InferenceError(AppError):
    """A model ran but failed (including out-of-memory after fallbacks were exhausted)."""

    status_code = 500
    code = "inference_error"


class JobCancelledError(Exception):
    """Raised inside job handlers (via JobContext.check_cancelled) to abort cooperatively."""
