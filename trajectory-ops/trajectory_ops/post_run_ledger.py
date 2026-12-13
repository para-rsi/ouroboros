"""Post-run publish state, per-attempt receipts, revocation/unlisting ledger, and read-only asset queries.

Design guarantees (#357 T):
- Never mutates frozen run artifacts (`RUN.json`, `JUDGE.json`, `SEAL.json`, `LAUNCH_POLICY.json`).
- Never deletes original run evidence or host promoted artifacts on `save_assets=False` or revocation.
- Append-only `REVOCATION_LEDGER.jsonl` + atomic `PUBLISH_STATE.json` alongside `u-local/`.
- Unverified candidates (`pending_calibration`, `keep_t0`, `blocked_unverified`) never masquerade as promoted T0.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import fcntl
import os
from pathlib import Path
import secrets
import time
from typing import Any, Iterator

from .common import (
    assert_confined_to,
    atomic_write_json,
    ensure_private_dir,
    file_lock,
    read_json_object,
    strict_json_loads,
    validate_single_segment,
)


@contextmanager
def readonly_shared_lock(lock_path: Path) -> Iterator[None]:
    """Strictly read-only LOCK_SH on an existing non-symlink lock file (zero O_RDWR / fchmod)."""
    lp = Path(lock_path)
    if not lp.is_file() or lp.is_symlink():
        yield
        return
    with lp.open("rb") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

PUBLISH_STATE_SCHEMA = "post-run-publish-state-v1"
REVOCATION_EVENT_SCHEMA = "post-run-revocation-event-v1"
ATTEMPT_RECEIPT_SCHEMA = "post-run-attempt-receipt-v1"

VALID_REVOKE_TARGETS: frozenset[str] = frozenset({"all", "tree", "assets", "pending"})
UNSUPPORTED_MEMORY_TASKS: frozenset[str] = frozenset({"rsi_research", "traffic"})


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _default_publish_state() -> dict[str, Any]:
    return {
        "schema": PUBLISH_STATE_SCHEMA,
        "exists": False,
        "revoked": False,
        "tree_revoked": False,
        "assets_revoked": False,
        "pending_cancelled": False,
        "revocation_count": 0,
        "last_revocation": None,
    }


def read_publish_state(u_local_dir: Path) -> dict[str, Any]:
    """Read-only inspection of `<u_local_dir>/PUBLISH_STATE.json` (rejects symlinks)."""
    udir = Path(u_local_dir)
    state_path = udir / "PUBLISH_STATE.json"
    if not udir.is_dir() or udir.is_symlink():
        return _default_publish_state()
    if not state_path.exists():
        return _default_publish_state()
    if state_path.is_symlink() or not state_path.is_file():
        return {
            **_default_publish_state(),
            "exists": True,
            "revoked": True,
            "tree_revoked": True,
            "assets_revoked": True,
            "invalid_state_file": True,
        }
    try:
        doc = read_json_object(state_path)
    except Exception:
        return {
            **_default_publish_state(),
            "exists": True,
            "revoked": True,
            "tree_revoked": True,
            "assets_revoked": True,
            "invalid_state_file": True,
        }
    if doc.get("schema") != PUBLISH_STATE_SCHEMA:
        return {
            **_default_publish_state(),
            "exists": True,
            "revoked": True,
            "tree_revoked": True,
            "assets_revoked": True,
            "invalid_state_file": True,
        }
    tree_rev = bool(doc.get("tree_revoked", False))
    assets_rev = bool(doc.get("assets_revoked", False))
    revoked = bool(doc.get("revoked", False)) or (tree_rev and assets_rev)
    return {
        "schema": PUBLISH_STATE_SCHEMA,
        "exists": True,
        "revoked": revoked,
        "tree_revoked": tree_rev or revoked,
        "assets_revoked": assets_rev or revoked,
        "pending_cancelled": bool(doc.get("pending_cancelled", False)),
        "revocation_count": int(doc.get("revocation_count") or 0),
        "last_revocation": doc.get("last_revocation"),
        "updated_at_utc": doc.get("updated_at_utc"),
    }


def revoke_post_run_publication(
    u_local_dir: Path,
    *,
    target: str = "all",
    reason: str,
    attempt_id: str | None = None,
    actor: str = "operator",
    confined_root: Path | None = None,
) -> dict[str, Any]:
    """Non-destructively revoke or unlist a post-run publication (`tree`, `assets`, `pending`, or `all`).

    Writes append-only `REVOCATION_LEDGER.jsonl` and atomically updates `PUBLISH_STATE.json`.
    Never modifies frozen run files or deletes original evidence.
    """
    if target not in VALID_REVOKE_TARGETS:
        raise ValueError(f"Unsupported revoke target: {target!r}")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Revocation requires a non-empty reason")
    if attempt_id is not None:
        validate_single_segment(attempt_id, "attempt_id")

    udir = Path(u_local_dir)
    if udir.is_symlink() or not udir.is_dir():
        raise ValueError(f"u_local_dir must be an existing non-symlink directory: {udir}")
    if confined_root is not None:
        assert_confined_to(udir, confined_root, allow_missing_leaf=False)

    lock_path = udir.parent / f".{udir.name}.publish.lock"
    with file_lock(lock_path, confined_root=confined_root):
        prior = read_publish_state(udir)
        now_utc = _utc_now()
        event = {
            "schema": REVOCATION_EVENT_SCHEMA,
            "event_id": f"rev-{secrets.token_hex(6)}",
            "timestamp_utc": now_utc,
            "target": target,
            "reason": reason.strip(),
            "attempt_id": attempt_id,
            "actor": str(actor or "operator").strip() or "operator",
            "prior_tree_revoked": bool(prior.get("tree_revoked", False)),
            "prior_assets_revoked": bool(prior.get("assets_revoked", False)),
            "prior_pending_cancelled": bool(prior.get("pending_cancelled", False)),
        }

        ledger_path = udir / "REVOCATION_LEDGER.jsonl"
        if ledger_path.is_symlink():
            raise ValueError(f"Refusing symlink revocation ledger: {ledger_path}")
        line = (
            strict_json_loads.__module__  # keep import used
            and __import__("json").dumps(event, ensure_ascii=False, sort_keys=True) + "\n"
        )
        fd = os.open(ledger_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            raise

        tree_rev = bool(prior.get("tree_revoked", False)) or target in ("all", "tree")
        assets_rev = bool(prior.get("assets_revoked", False)) or target in ("all", "assets")
        pending_cancelled = bool(prior.get("pending_cancelled", False)) or target in ("all", "pending")
        revoked = bool(prior.get("revoked", False)) or target == "all" or (tree_rev and assets_rev)

        new_state = {
            "schema": PUBLISH_STATE_SCHEMA,
            "updated_at_utc": now_utc,
            "revoked": revoked,
            "tree_revoked": tree_rev,
            "assets_revoked": assets_rev,
            "pending_cancelled": pending_cancelled,
            "revocation_count": int(prior.get("revocation_count") or 0) + 1,
            "last_revocation": event,
        }
        atomic_write_json(udir / "PUBLISH_STATE.json", new_state, mode=0o600, confined_root=udir)

    return {
        "ok": True,
        "u_local_dir": str(udir),
        "event": event,
        "publish_state": read_publish_state(udir),
    }


def record_attempt_post_run_receipt(
    receipt_root: Path,
    *,
    run_id: str,
    attempt_id: str,
    auto_u_local: dict[str, Any],
    tree_writeback: dict[str, Any],
    save_assets: dict[str, Any],
    notify: dict[str, Any],
    executor: str = "board_hook",
    confined_root: Path | None = None,
) -> Path:
    """Write a per-attempt itemized post-run receipt without modifying any frozen run file."""
    validate_single_segment(run_id, "run_id")
    validate_single_segment(attempt_id, "attempt_id")
    root = Path(receipt_root)
    if confined_root is not None:
        assert_confined_to(root, confined_root, allow_missing_leaf=True)
    receipts_dir = root / "POST_RUN_RECEIPTS"
    ensure_private_dir(receipts_dir, confined_root=confined_root)
    out_path = receipts_dir / f"{attempt_id}.json"
    doc = {
        "schema": ATTEMPT_RECEIPT_SCHEMA,
        "recorded_at_utc": _utc_now(),
        "run_id": run_id,
        "attempt_id": attempt_id,
        "executor": str(executor or "board_hook"),
        "items": {
            "auto_u_local": dict(auto_u_local),
            "tree_writeback": dict(tree_writeback),
            "save_assets": dict(save_assets),
            "notify": dict(notify),
        },
    }
    atomic_write_json(out_path, doc, mode=0o600, confined_root=receipts_dir)
    return out_path


def list_selectable_reusable_assets(
    u_local_dir: Path,
    *,
    expected_lane: str = "live",
    expected_ruler_id: str | None = None,
) -> dict[str, Any]:
    """Read-only inspection of selectable reusable assets from a published U-Local directory.

    Enforces:
    - Live lane only (research_dev / rsi_research / traffic never selectable for live).
    - Respects `save_assets_enabled=False` and `PUBLISH_STATE.json` revocations.
    - Cross-checks `T0_PROMOTION.json` so unverified candidates never masquerade as promoted T0.
    """
    udir = Path(u_local_dir)
    if not udir.is_dir() or udir.is_symlink():
        return {
            "selectable": False,
            "reason": "u_local_dir_missing_or_symlink",
            "assets": [],
            "publish_state": _default_publish_state(),
        }

    lock_path = udir.parent / f".{udir.name}.publish.lock"
    with readonly_shared_lock(lock_path):
        pub_state = read_publish_state(udir)
        if pub_state.get("assets_revoked") or pub_state.get("revoked"):
            return {
                "selectable": False,
                "reason": "assets_revoked",
                "assets": [],
                "publish_state": pub_state,
            }

        manifest_p = udir / "REUSABLE_ASSETS_MANIFEST.json"
        if not manifest_p.is_file() or manifest_p.is_symlink():
            return {
                "selectable": False,
                "reason": "missing_reusable_assets_manifest",
                "assets": [],
                "publish_state": pub_state,
            }
        try:
            manifest = read_json_object(manifest_p)
        except Exception:
            return {
                "selectable": False,
                "reason": "invalid_reusable_assets_manifest",
                "assets": [],
                "publish_state": pub_state,
            }

        lane = str(manifest.get("lane") or "")
        task = str(manifest.get("task") or "")
        if lane != expected_lane or lane != "live" or task in UNSUPPORTED_MEMORY_TASKS:
            return {
                "selectable": False,
                "reason": "unsupported_lane_or_task",
                "assets": [],
                "publish_state": pub_state,
            }
        if manifest.get("allow_live_export") is not True:
            return {
                "selectable": False,
                "reason": "live_export_disallowed",
                "assets": [],
                "publish_state": pub_state,
            }
        if manifest.get("save_assets_enabled") is False or manifest.get("selectable_for_next_run") is False:
            return {
                "selectable": False,
                "reason": str(manifest.get("disabled_reason") or "save_assets_disabled"),
                "assets": [],
                "publish_state": pub_state,
            }

        manifest_ruler = manifest.get("semantic_ruler_id")
        if expected_ruler_id is not None:
            if not isinstance(manifest_ruler, str) or not manifest_ruler.strip():
                return {
                    "selectable": False,
                    "reason": "ruler_missing",
                    "assets": [],
                    "publish_state": pub_state,
                }
            if manifest_ruler.strip() != expected_ruler_id:
                return {
                    "selectable": False,
                    "reason": "ruler_mismatch",
                    "assets": [],
                    "publish_state": pub_state,
                }

        # Cross-verify promotion state against T0_PROMOTION.json (never let unverified masquerade as promoted!)
        promo_action = "unknown"
        promoted_cid: str | None = None
        t0p_path = udir / "T0_PROMOTION.json"
        if t0p_path.is_file() and not t0p_path.is_symlink():
            try:
                t0p = read_json_object(t0p_path)
                promo_action = str(t0p.get("action") or "unknown")
                pc = t0p.get("promoted_candidate")
                if promo_action == "promote" and isinstance(pc, dict) and isinstance(pc.get("candidate_id"), str):
                    promoted_cid = pc["candidate_id"]
            except Exception:
                promo_action = "unreadable"

        raw_assets = manifest.get("assets")
        if not isinstance(raw_assets, list):
            return {
                "selectable": False,
                "reason": "invalid_assets_list",
                "assets": [],
                "publish_state": pub_state,
            }

        projected: list[dict[str, Any]] = []
        for row in raw_assets:
            if not isinstance(row, dict):
                continue
            cid = str(row.get("candidate_id") or "")
            if not cid:
                continue
            is_promoted = bool(promo_action == "promote" and promoted_cid is not None and cid == promoted_cid)
            projected.append(
                {
                    **row,
                    "is_promoted_t0": is_promoted,
                    "promotion_verified": is_promoted,
                    "promotion_action": promo_action,
                    "selection_role": "promoted_t0" if is_promoted else "verified_candidate_only",
                    "manifest_role": "candidate_index_only",
                }
            )

        return {
            "selectable": True,
            "reason": "ok",
            "run_id": manifest.get("run_id"),
            "semantic_ruler_id": manifest_ruler,
            "manifest_role": "candidate_index_only",
            "save_assets_enabled": True,
            "assets": projected,
            "publish_state": pub_state,
        }
