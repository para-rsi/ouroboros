"""Read-only versioned static contract loader and Host preflight version verifier.

Never imports execution-side source code across repositories and never invokes CLI
from dashboard page loads. Reads the in-repo read-only copy synced from
`rsi-system-agent/packaging/board_contract.v1.json`.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CONTRACT_FILE_PATH = Path(__file__).resolve().parent / "contracts" / "board_contract.v1.json"
EXPECTED_CONTRACT_SCHEMA = "rsi-board-contract/v1"
EXPECTED_CONTRACT_VERSION = "1.0.0"
_REQUIRED_SECTIONS = (
    "capabilities",
    "lifecycle",
    "quota_routing",
    "timeouts",
    "purity",
    "live_board_fields",
    "final_selection",
    "skills",
)


def _major_version(ver: str) -> Optional[int]:
    parts = str(ver or "").strip().split(".")
    if not parts or not parts[0].isdigit():
        return None
    return int(parts[0])


@lru_cache(maxsize=4)
def load_board_contract(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load and validate the in-repo read-only static contract copy (fail-closed)."""
    target = Path(path) if path is not None else CONTRACT_FILE_PATH
    if not target.is_file():
        raise RuntimeError(f"board_contract_missing: {target}")
    try:
        doc = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"board_contract_invalid_json: {exc}") from exc
    if not isinstance(doc, dict):
        raise RuntimeError("board_contract_not_object")
    if doc.get("schema") != EXPECTED_CONTRACT_SCHEMA:
        raise RuntimeError(
            f"board_contract_schema_mismatch: got={doc.get('schema')!r} expected={EXPECTED_CONTRACT_SCHEMA!r}"
        )
    ver = str(doc.get("contract_version") or "").strip()
    if _major_version(ver) != _major_version(EXPECTED_CONTRACT_VERSION):
        raise RuntimeError(
            f"board_contract_major_version_mismatch: got={ver!r} expected={EXPECTED_CONTRACT_VERSION!r}"
        )
    for sec in _REQUIRED_SECTIONS:
        if not isinstance(doc.get(sec), dict):
            raise RuntimeError(f"board_contract_missing_section:{sec}")
    return doc


def verify_contract_parity(external_json_path: Path, *, local_path: Optional[Path] = None) -> Tuple[bool, List[str]]:
    """Offline exact field-by-field parity check between exported G2 JSON and in-repo copy."""
    local_doc = load_board_contract(local_path)
    if not external_json_path.is_file():
        return False, [f"external_contract_missing: {external_json_path}"]
    try:
        ext_doc = json.loads(external_json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, [f"external_contract_invalid_json: {exc}"]
    if local_doc == ext_doc:
        return True, []
    diffs: List[str] = []
    all_keys = sorted(set(local_doc.keys()) | set(ext_doc.keys() if isinstance(ext_doc, dict) else ()))
    for k in all_keys:
        if local_doc.get(k) != (ext_doc.get(k) if isinstance(ext_doc, dict) else None):
            diffs.append(f"section_mismatch:{k}")
    return False, diffs


def check_host_preflight_contract(
    host_pf: Dict[str, Any],
    *,
    line: str = "kaggle",
    requires_pool_routing: bool = False,
) -> Dict[str, Any]:
    """Validate Host `--preflight-only` contract version and capabilities without silently passing mismatches.

    Legacy frozen runners (e.g. Darvin v0.1.7 wheel) omit contract fields; safe legacy features
    remain usable with a compatibility notice while explicit version/schema mismatches warn or block.
    """
    local = load_board_contract()
    local_ver = str(local.get("contract_version") or EXPECTED_CONTRACT_VERSION)
    local_caps = local.get("capabilities") if isinstance(local.get("capabilities"), dict) else {}

    host_schema = host_pf.get("contract_schema")
    host_ver = host_pf.get("contract_version")
    host_prod_ver = host_pf.get("producer_version")
    host_caps = host_pf.get("capabilities") if isinstance(host_pf.get("capabilities"), dict) else None

    warnings: List[str] = []
    errors: List[str] = []

    if host_schema is None and host_ver is None:
        # Legacy frozen runner without v1 contract envelope -> known compat mode (do not fabricate wheel JSON).
        return {
            "mode": "legacy_compat",
            "local_contract_version": local_ver,
            "host_contract_version": None,
            "host_producer_version": str(host_prod_ver) if host_prod_ver else None,
            "warnings": warnings,
            "errors": errors,
        }

    if host_schema != EXPECTED_CONTRACT_SCHEMA:
        errors.append(
            f"host_contract_schema_mismatch: host={host_schema!r} board={EXPECTED_CONTRACT_SCHEMA!r}"
        )

    hv_str = str(host_ver or "").strip()
    if not hv_str:
        errors.append("host_contract_version_missing")
    elif _major_version(hv_str) != _major_version(local_ver):
        errors.append(
            f"host_contract_major_version_mismatch: host={hv_str!r} board={local_ver!r}"
        )
    elif hv_str != local_ver:
        warnings.append(
            f"Host 静态契约版本 ({hv_str}) 与看板副本 ({local_ver}) 存在次版本差异，请核对有效参数"
        )

    if host_caps is not None:
        for cap_name, min_ver in local_caps.items():
            got = host_caps.get(cap_name)
            if not isinstance(got, int) or isinstance(got, bool) or got < int(min_ver):
                msg = f"Host 缺少或低于预期能力 {cap_name} (host={got!r}, expected>={min_ver})"
                if cap_name == "quota_routing_v2" and requires_pool_routing:
                    errors.append(f"host_capability_unsupported:{cap_name}")
                else:
                    warnings.append(msg)

    return {
        "mode": "versioned",
        "local_contract_version": local_ver,
        "host_contract_version": hv_str or None,
        "host_producer_version": str(host_prod_ver) if host_prod_ver else None,
        "warnings": warnings,
        "errors": errors,
    }
