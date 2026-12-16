"""Pure-plumbing exception hierarchy shared across ouroboros_core modules."""
from __future__ import annotations

class PreflightBlocked(ValueError):
    pass
class SubscriptionAuthError(ValueError):
    pass
class SearchTransportError(RuntimeError):
    def __init__(self, error_code: str, message: str, *, http_status: int | None = None):
        super().__init__(message)
        self.error_code, self.message, self.http_status = str(error_code or "search_transport_error"), str(message or error_code), http_status
class SubmitCircuitBreakerError(PermissionError):
    def __init__(self, reason: str, *, submission_id: str | None = None):
        super().__init__(f"submit_circuit_breaker_open: {reason}")
        self.error_code, self.http_status, self.retryable, self.reason, self.submission_id = "submit_circuit_breaker_open", 403, False, reason, submission_id
def is_subscription_auth_error(exc: BaseException) -> bool:
    return isinstance(exc, SubscriptionAuthError) or any(c.__name__ == "SubscriptionAuthError" for c in type(exc).__mro__)
def is_search_transport_error(exc: BaseException) -> bool:
    return isinstance(exc, SearchTransportError) or any(c.__name__ == "SearchTransportError" for c in type(exc).__mro__)
