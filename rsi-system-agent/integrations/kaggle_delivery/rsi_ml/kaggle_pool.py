"""Host-side Kaggle account pool with quota/eligibility tracking."""
import os
from pathlib import Path
from rsi_ml.io import _extract_http_body, _iter_exc_chain, load, save, utc_day_str
POOL_ENV_VAR = "RSI_KAGGLE_ACCOUNT_POOL"
_QUOTA_TOK = ("daily submission limit", "maximum daily submissions", "max daily submissions", "submission limit", "too many submissions", "exceeded your daily", "quota exhausted", "reserving final submission slot", "429")
_ELIG_TOK = ("rulesacceptancerequired", "must accept", "accept this competition", "accept the rules", "competition rules", "phone verification", "verify your phone", "identity verification", "identity_verification", "must join", "not joined", "join the competition", "new entrant", "not entered", "403", "forbidden", "unauthorized", "401")
resolve_pool_path = lambda settings=None: p if (raw := str((settings.get("account_pool_file") if isinstance(settings, dict) else settings) or os.environ.get(POOL_ENV_VAR, "") or "").strip()) and (p := Path(raw).expanduser()).is_file() else None
is_pool_configured = lambda settings=None: resolve_pool_path(settings) is not None
_error_text = lambda exc: " | ".join(f"{type(c).__name__}: {c} {_extract_http_body(c)}" for c in _iter_exc_chain(exc)).lower()
is_quota_error = lambda exc: any(t in _error_text(exc) for t in _QUOTA_TOK)
is_eligibility_error = lambda exc: any(t in _error_text(exc) for t in _ELIG_TOK)
load_pool_config = lambda pool_path=None: d if (p := resolve_pool_path(pool_path)) and isinstance(d := load(p, default={}), dict) else {"accounts": []}
def build_api_for_account(acc, base_dir=None):
    if (tf := str(acc.get("token_file") or "").strip()):
        p = (Path(base_dir) / Path(tf).expanduser()) if not Path(tf).expanduser().is_absolute() and base_dir else Path(tf).expanduser()
        if p.is_symlink():
            raise PermissionError(f"token_file must not be symlink: {p}")
        tok = p.read_text("utf-8").strip()
    else:
        tok = str(acc.get("token") or "").strip()
    if not tok:
        raise RuntimeError(f"empty Kaggle token for {acc.get('name') or acc.get('owner')}")
    prev = {k: os.environ.get(k) for k in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME")}
    os.environ["KAGGLE_API_TOKEN"] = tok
    if acc.get("owner"):
        os.environ["KAGGLE_USERNAME"] = str(acc["owner"])
    try:
        from rsi_ml.baseline_sources import host_kaggle_api
        return host_kaggle_api()
    finally:
        [os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v) for k, v in prev.items()]
class KaggleAccountPool:
    def __init__(self, pool_path=None, state_path=None):
        self.pool_path = resolve_pool_path(pool_path)
        self.base_dir = self.pool_path.parent if self.pool_path else None
        self.accounts = [a for a in (load_pool_config(self.pool_path).get("accounts") or []) if isinstance(a, dict) and a.get("enabled", True)]
        self.state_path = Path(state_path) if state_path else (self.base_dir / "kaggle_pool_state.json" if self.base_dir else None)
        self.state = st if self.state_path and isinstance(st := load(self.state_path, default={}), dict) else {}
    get_account = lambda self, aid: next((a for a in self.accounts if str(aid or "").strip().lower() in {str(a.get(f) or "").strip().lower() for f in ("name", "owner", "id")}), None)
    def get_api(self, account):
        if not isinstance(acc := self.get_account(account) if isinstance(account, str) else account, dict):
            raise KeyError(f"Unknown pool account: {account}")
        return build_api_for_account(acc, self.base_dir)
    build_api = get_api
    list_accounts = lambda self, *, role=None: [a for a in self.accounts if role is None or str(a.get("role") or "test") in ({role} if isinstance(role, str) else set(role))]
    def _mark(self, bucket, aid, comp, reason):
        self.state.setdefault(bucket, {})[f"{aid}:{comp}"] = {"day": utc_day_str(), "reason": str(reason)}
        if self.state_path:
            save(self.state_path, self.state)
    mark_exhausted = lambda self, aid, comp, reason="quota_exhausted": self._mark("exhausted", aid, comp, reason)
    mark_ineligible = lambda self, aid, comp, reason="ineligible": self._mark("ineligible", aid, comp, reason)
    is_available = lambda self, aid, comp: not (((isinstance(ex := (self.state.get("exhausted") or {}).get(k := f"{aid}:{comp}"), dict) and ex.get("day") == utc_day_str()) or k in (self.state.get("ineligible") or {})))
