"""Pure-plumbing exception hierarchy shared across gen2_thin modules."""

from __future__ import annotations


class PreflightBlocked(ValueError):
    """Raised when control-plane preflight or credential/route checks fail."""


class SubscriptionAuthError(ValueError):
    """Raised when subscription OAuth credentials are missing, malformed, or rejected."""


class SearchTransportError(RuntimeError):
    """Raised when an optional host search transport fails."""

    def __init__(self, error_code: str, message: str, *, http_status: int | None = None):
        super().__init__(message)
        self.error_code = str(error_code or "search_transport_error")
        self.message = str(message or self.error_code)
        self.http_status = http_status


class SubmitCircuitBreakerError(PermissionError):
    """Raised when an external submission channel trips its circuit breaker."""

    def __init__(self, reason: str, *, submission_id: str | None = None):
        super().__init__(f"submit_circuit_breaker_open: {reason}")
        self.error_code = "submit_circuit_breaker_open"
        self.http_status = 403
        self.retryable = False
        self.reason = reason
        self.submission_id = submission_id


def is_subscription_auth_error(exc: BaseException) -> bool:
    """Match both native gen2_thin and legacy gen2_ops SubscriptionAuthError classes."""
    return isinstance(exc, SubscriptionAuthError) or any(
        cls.__name__ == "SubscriptionAuthError" for cls in type(exc).__mro__
    )


def is_search_transport_error(exc: BaseException) -> bool:
    """Match both native gen2_thin and legacy gen2_ops SearchTransportError classes."""
    return isinstance(exc, SearchTransportError) or any(
        cls.__name__ == "SearchTransportError" for cls in type(exc).__mro__
    )
