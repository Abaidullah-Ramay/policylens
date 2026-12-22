"""Explicit error types. The API maps each to a stable error code and HTTP status."""

from __future__ import annotations


class PolicyLensError(Exception):
    """Base class. ``code`` is a stable machine-readable identifier."""

    code = "internal_error"
    http_status = 500

    def __init__(self, message: str, *, details: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class InvalidInputError(PolicyLensError):
    code = "invalid_input"
    http_status = 422


class DocumentParseError(PolicyLensError):
    code = "document_parse_error"
    http_status = 422


class UnsupportedMediaError(PolicyLensError):
    code = "unsupported_media"
    http_status = 415


class PayloadTooLargeError(PolicyLensError):
    code = "payload_too_large"
    http_status = 413


class NotFoundError(PolicyLensError):
    code = "not_found"
    http_status = 404


class IndexNotReadyError(PolicyLensError):
    code = "index_not_ready"
    http_status = 503


class ProviderConfigurationError(PolicyLensError):
    """Live mode selected without the credentials/packages it needs."""

    code = "provider_not_configured"
    http_status = 503


class ProviderError(PolicyLensError):
    """A model provider failed (timeout, rate limit, refusal, invalid output)."""

    code = "provider_error"
    http_status = 502


class BudgetExceededError(PolicyLensError):
    """A per-run call/token/cost guard would be exceeded."""

    code = "budget_exceeded"
    http_status = 429
