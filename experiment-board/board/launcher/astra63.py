"""Opt-in director binding for new subscription runs. Never write task files."""
from pathlib import Path
from copy import deepcopy
from decimal import Decimal, InvalidOperation


ROOT = Path.home() / ".local/state/gen2-model-bindings/astra63-v3"
MODEL = "gpt-6.3-astra"
BASE = "gpt-6.2-astra"
OPTION = {"value": MODEL, "label": MODEL + " (订阅主控 · pause)"}


def valid(doc, model=MODEL):
    try:
        budget = doc["model_budget"]
        pricing = budget["pricing"]
        allowed = budget["allowed_models"]
        return (
            doc["auth_mode"] == "subscription" and doc["pi_api"] == "openai-responses"
            and doc["model"] == pricing["model"] == model
            and isinstance(allowed, list) and allowed.count(model) == 1
            and all(isinstance(item, str) and item for item in allowed)
            and not pricing.get("allowed_models") and not pricing.get("accepted_models")
            and doc["context_window"] == pricing["context_window"] == 272000 and pricing["max_output_tokens"] == 32768
            and all(Decimal(str(pricing[k])) == 0 for k in (
                "input_per_million", "output_per_million", "cached_input_per_million", "cache_write_per_million"))
            and budget.get("subagent_model") not in (BASE, MODEL)
            and (not budget.get("subagent_model") or budget["subagent_model"] in allowed)
        )
    except (KeyError, TypeError, AttributeError, InvalidOperation):
        return False


def derive(doc):
    if not valid(doc, BASE) or MODEL in doc["model_budget"]["allowed_models"]:
        raise ValueError("astra63_incompatible_base")
    result = deepcopy(doc)
    budget = result["model_budget"]
    result["model"] = budget["pricing"]["model"] = MODEL
    allowed = budget["allowed_models"]
    allowed[allowed.index(BASE)] = MODEL
    return result


def binding(path, doc):
    from board.launcher.store import _read_json_safe, _safe_resolve_under
    if not path:
        return None
    if valid(doc):
        return path
    candidate = ROOT / path.parent.name / "kaggle_contract.json"
    bound = _safe_resolve_under(candidate, [ROOT], expect="file")
    if bound:
        try:
            if _read_json_safe(bound) == derive(doc):
                return bound
        except ValueError:
            pass
    return None


def valid_quota(value):
    try:
        n = Decimal(str(value))
        return n.is_finite() and 0 <= n <= 100 and n == int(n)
    except InvalidOperation:
        return False


def subscription_target(target):
    return target["line"] == "darvin" and target["capabilities"].get("astra63", False)


def declared(spec):
    return (spec.get("subscription_models") == [MODEL]
            and spec.get("auth_mode_locked") is None
            and (spec.get("defaults") or {}).get("auth_mode") == "gateway"
            and (spec.get("defaults") or {}).get("model") != MODEL)
