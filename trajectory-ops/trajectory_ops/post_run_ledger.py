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
import json
import os
from pathlib import Path
import secrets
import shutil
import time
from typing import Any, Iterator

from .common import (
    _prepare_lock_parent,
    assert_confined_to,
    atomic_write_json,
    chmod_tree_private,
    ensure_private_dir,
    file_lock,
    publish_lock_path,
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
U_LOCAL_CURRENT_SCHEMA = "u-local-current-v1"
CURRENT_POINTER_FILENAME = "CURRENT.json"
GENERATIONS_DIRNAME = "generations"

VALID_REVOKE_TARGETS: frozenset[str] = frozenset({"all", "tree", "assets", "pending"})
UNSUPPORTED_MEMORY_TASKS: frozenset[str] = frozenset({"rsi_research", "traffic"})
_REVOCATION_STATE_FILES: frozenset[str] = frozenset({"PUBLISH_STATE.json", "REVOCATION_LEDGER.jsonl"})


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


def _invalid_publish_state() -> dict[str, Any]:
    return {
        **_default_publish_state(),
        "exists": True,
        "revoked": True,
        "tree_revoked": True,
        "assets_revoked": True,
        "invalid_state_file": True,
    }


def has_any_revocation(state: dict[str, Any]) -> bool:
    """Return True if any revocation or invalid state flag is set on a publish-state dict."""
    return bool(
        state.get("revoked")
        or state.get("tree_revoked")
        or state.get("assets_revoked")
        or state.get("invalid_state_file")
    )


def publish_state_block_reason(
    state: dict[str, Any],
    *,
    check_tree_revoked: bool = True,
    check_pending_cancelled: bool = False,
) -> str | None:
    """Canonical blocking check on a publish-state dict (returns None if publication/consumption is allowed)."""
    if state.get("invalid_state_file"):
        return "invalid_publish_state_file"
    if check_pending_cancelled and state.get("pending_cancelled"):
        return "publish_pending_cancelled"
    if state.get("revoked"):
        return "revoked"
    if check_tree_revoked and state.get("tree_revoked"):
        return "tree_revoked"
    return None


def read_publish_state(u_local_dir: Path) -> dict[str, Any]:
    """Read-only inspection of `<u_local_dir>/PUBLISH_STATE.json` (rejects symlinks)."""
    udir = Path(u_local_dir)
    state_path = udir / "PUBLISH_STATE.json"
    if not udir.is_dir() or udir.is_symlink():
        return _default_publish_state()
    if not state_path.exists():
        return _default_publish_state()
    if state_path.is_symlink() or not state_path.is_file():
        return _invalid_publish_state()
    try:
        doc = read_json_object(state_path)
    except Exception:
        return _invalid_publish_state()
    if doc.get("schema") != PUBLISH_STATE_SCHEMA:
        return _invalid_publish_state()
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


def _append_revocation_event_and_state(
    udir: Path,
    *,
    prior: dict[str, Any],
    target: str,
    reason: str,
    attempt_id: str | None,
    actor: str,
    new_revoked: bool,
    new_tree: bool,
    new_assets: bool,
    new_pending: bool,
) -> dict[str, Any]:
    """Append one REVOCATION_LEDGER.jsonl entry (0600, O_NOFOLLOW, fsync) and atomically update PUBLISH_STATE.json."""
    now_utc = _utc_now()
    event = {
        "schema": REVOCATION_EVENT_SCHEMA,
        "event_id": f"rev-{secrets.token_hex(6)}",
        "timestamp_utc": now_utc,
        "target": target,
        "reason": reason,
        "attempt_id": attempt_id,
        "actor": actor,
        "prior_tree_revoked": bool(prior.get("tree_revoked", False)),
        "prior_assets_revoked": bool(prior.get("assets_revoked", False)),
        "prior_pending_cancelled": bool(prior.get("pending_cancelled", False)),
    }
    ledger_path = udir / "REVOCATION_LEDGER.jsonl"
    if ledger_path.is_symlink():
        raise ValueError(f"Refusing symlink revocation ledger: {ledger_path}")
    line = json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n"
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

    new_state = {
        "schema": PUBLISH_STATE_SCHEMA,
        "updated_at_utc": now_utc,
        "revoked": new_revoked,
        "tree_revoked": new_tree,
        "assets_revoked": new_assets,
        "pending_cancelled": new_pending,
        "revocation_count": int(prior.get("revocation_count") or 0) + 1,
        "last_revocation": event,
    }
    atomic_write_json(udir / "PUBLISH_STATE.json", new_state, mode=0o600, confined_root=udir)
    return event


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

    with file_lock(publish_lock_path(udir), confined_root=confined_root, chmod_parent=False):
        prior = read_publish_state(udir)
        tree_rev = bool(prior.get("tree_revoked", False)) or target in ("all", "tree")
        assets_rev = bool(prior.get("assets_revoked", False)) or target in ("all", "assets")
        pending_cancelled = bool(prior.get("pending_cancelled", False)) or target in ("all", "pending")
        revoked = bool(prior.get("revoked", False)) or target == "all" or (tree_rev and assets_rev)
        event = _append_revocation_event_and_state(
            udir,
            prior=prior,
            target=target,
            reason=reason.strip(),
            attempt_id=attempt_id,
            actor=str(actor or "operator").strip() or "operator",
            new_revoked=revoked,
            new_tree=tree_rev,
            new_assets=assets_rev,
            new_pending=pending_cancelled,
        )

    return {
        "ok": True,
        "u_local_dir": str(udir),
        "event": event,
        "publish_state": read_publish_state(udir),
    }


def resolve_u_local_root_for_artifact(artifact_path: Path) -> Path:
    """Resolve the owning `u-local` root directory for an artifact path in either generations or legacy flat layout."""
    p = Path(artifact_path)
    parent = p.parent
    if parent.parent.name == GENERATIONS_DIRNAME:
        return parent.parent.parent
    return parent


def resolve_u_local_generation(
    u_local_dir: Path,
    *,
    allow_legacy_flat: bool = True,
) -> dict[str, Any]:
    """Authoritative read-only resolver for a `u-local` directory (`CURRENT.json` + immutable generations, or legacy flat).

    Contract (Item #431 v2 §5 / P1-1):
    - If `<u_local_dir>/CURRENT.json` exists (or is a symlink): MUST be a valid regular JSON pointer to an
      existing non-symlink `generations/<generation_id>` directory containing `U_REPORT.json`. Any corruption,
      symlink, traversal, or missing target FAILS CLOSED and NEVER falls back to legacy flat files.
    - If `CURRENT.json` does NOT exist and `allow_legacy_flat=True`: read-only compatibility with legacy flat
      files directly under `<u_local_dir>`.
    """
    udir = Path(u_local_dir)
    if udir.is_symlink() or not udir.is_dir():
        return {
            "ok": False,
            "layout": "missing",
            "root_dir": udir,
            "payload_dir": None,
            "generation_id": None,
            "current": None,
            "error_code": "u_local_dir_missing_or_symlink",
        }

    current_p = udir / CURRENT_POINTER_FILENAME
    if current_p.exists() or current_p.is_symlink():
        if current_p.is_symlink() or not current_p.is_file():
            return {
                "ok": False,
                "layout": "generations_v1",
                "root_dir": udir,
                "payload_dir": None,
                "generation_id": None,
                "current": None,
                "error_code": "invalid_current_pointer",
            }
        try:
            doc = read_json_object(current_p)
        except Exception:
            return {
                "ok": False,
                "layout": "generations_v1",
                "root_dir": udir,
                "payload_dir": None,
                "generation_id": None,
                "current": None,
                "error_code": "invalid_current_pointer",
            }
        if doc.get("schema") != U_LOCAL_CURRENT_SCHEMA:
            return {
                "ok": False,
                "layout": "generations_v1",
                "root_dir": udir,
                "payload_dir": None,
                "generation_id": None,
                "current": None,
                "error_code": "invalid_current_pointer_schema",
            }
        raw_gen_id = doc.get("generation_id")
        try:
            gen_id = validate_single_segment(str(raw_gen_id or ""), "generation_id")
        except ValueError:
            return {
                "ok": False,
                "layout": "generations_v1",
                "root_dir": udir,
                "payload_dir": None,
                "generation_id": None,
                "current": None,
                "error_code": "invalid_current_generation_id",
            }
        expected_rel = f"{GENERATIONS_DIRNAME}/{gen_id}"
        if doc.get("generation_rel") != expected_rel:
            return {
                "ok": False,
                "layout": "generations_v1",
                "root_dir": udir,
                "payload_dir": None,
                "generation_id": None,
                "current": None,
                "error_code": "invalid_current_generation_rel",
            }
        gens_root = udir / GENERATIONS_DIRNAME
        if gens_root.is_symlink() or not gens_root.is_dir():
            return {
                "ok": False,
                "layout": "generations_v1",
                "root_dir": udir,
                "payload_dir": None,
                "generation_id": gen_id,
                "current": doc,
                "error_code": "missing_generations_dir",
            }
        gen_dir = gens_root / gen_id
        if gen_dir.is_symlink() or not gen_dir.is_dir():
            return {
                "ok": False,
                "layout": "generations_v1",
                "root_dir": udir,
                "payload_dir": None,
                "generation_id": gen_id,
                "current": doc,
                "error_code": "missing_current_generation_dir",
            }
        try:
            assert_confined_to(gen_dir, gens_root, allow_missing_leaf=False)
        except Exception:
            return {
                "ok": False,
                "layout": "generations_v1",
                "root_dir": udir,
                "payload_dir": None,
                "generation_id": gen_id,
                "current": doc,
                "error_code": "current_generation_dir_escaped",
            }
        urep_p = gen_dir / "U_REPORT.json"
        if urep_p.is_symlink() or not urep_p.is_file():
            return {
                "ok": False,
                "layout": "generations_v1",
                "root_dir": udir,
                "payload_dir": None,
                "generation_id": gen_id,
                "current": doc,
                "error_code": "missing_current_u_report",
            }
        return {
            "ok": True,
            "layout": "generations_v1",
            "root_dir": udir,
            "payload_dir": gen_dir,
            "generation_id": gen_id,
            "current": doc,
            "error_code": None,
        }

    if not allow_legacy_flat:
        return {
            "ok": False,
            "layout": "empty",
            "root_dir": udir,
            "payload_dir": None,
            "generation_id": None,
            "current": None,
            "error_code": "missing_current_pointer",
        }

    urep_flat = udir / "U_REPORT.json"
    if urep_flat.is_symlink():
        return {
            "ok": False,
            "layout": "legacy_flat",
            "root_dir": udir,
            "payload_dir": None,
            "generation_id": None,
            "current": None,
            "error_code": "invalid_legacy_u_report_symlink",
        }
    if urep_flat.is_file():
        gen_id_legacy: str | None = None
        try:
            udoc = read_json_object(urep_flat)
            if isinstance(udoc.get("generation_id"), str) and udoc["generation_id"].strip():
                gen_id_legacy = udoc["generation_id"].strip()
        except Exception:
            pass
        return {
            "ok": True,
            "layout": "legacy_flat",
            "root_dir": udir,
            "payload_dir": udir,
            "generation_id": gen_id_legacy,
            "current": None,
            "error_code": None,
        }
    for legacy_name in ("DEV_BRIEF_NEXT.md", "TREE_NEXT.md", "REUSABLE_ASSETS_MANIFEST.json"):
        lp = udir / legacy_name
        if lp.is_file() and not lp.is_symlink():
            return {
                "ok": True,
                "layout": "legacy_flat",
                "root_dir": udir,
                "payload_dir": udir,
                "generation_id": None,
                "current": None,
                "error_code": None,
            }
    return {
        "ok": False,
        "layout": "empty",
        "root_dir": udir,
        "payload_dir": None,
        "generation_id": None,
        "current": None,
        "error_code": "no_published_generation",
    }


def _verify_existing_u_local_identity(
    target_u_local_dir: Path,
    *,
    run_id: str,
    lane: str,
) -> None:
    """Refuse overwriting an unrelated existing directory (MF#13 identity guard across CURRENT.json or legacy flat)."""
    tdir = Path(target_u_local_dir)
    if not tdir.exists():
        return
    if tdir.is_symlink() or not tdir.is_dir():
        raise ValueError(f"Refusing non-directory or symlink u_local_dir: {tdir}")
    current_p = tdir / CURRENT_POINTER_FILENAME
    if current_p.exists() or current_p.is_symlink():
        if current_p.is_symlink() or not current_p.is_file():
            raise ValueError(f"Refusing to publish over invalid CURRENT.json: {current_p}")
        cdoc = read_json_object(current_p)
        if cdoc.get("schema") != U_LOCAL_CURRENT_SCHEMA:
            raise ValueError(f"Refusing to publish over unknown CURRENT.json schema: {cdoc.get('schema')!r}")
        if cdoc.get("run_id") != run_id or cdoc.get("lane") != lane:
            raise ValueError(
                f"Existing CURRENT.json identity mismatch: expected ({run_id!r}, {lane!r}), "
                f"got ({cdoc.get('run_id')!r}, {cdoc.get('lane')!r})"
            )
        return
    # Allow empty or revocation-only u-local directory (e.g. created before first publish)
    entries = {child.name for child in tdir.iterdir()}
    non_state_entries = entries - _REVOCATION_STATE_FILES - {GENERATIONS_DIRNAME}
    if not non_state_entries:
        return
    urep_p = tdir / "U_REPORT.json"
    if not urep_p.is_file() or urep_p.is_symlink():
        raise ValueError(f"Refusing to publish into existing directory without U_REPORT.json or CURRENT.json: {tdir}")
    udoc = read_json_object(urep_p)
    if udoc.get("run_id") != run_id or udoc.get("lane") != lane:
        raise ValueError(
            f"Existing legacy U_REPORT.json identity mismatch: expected ({run_id!r}, {lane!r}), "
            f"got ({udoc.get('run_id')!r}, {udoc.get('lane')!r})"
        )


def commit_u_local_generation(
    staging_dir: Path,
    target_u_local_dir: Path,
    *,
    run_id: str,
    lane: str,
    generation_id: str,
    u_report: dict[str, Any],
    confined_root: Path | None = None,
    already_locked: bool = False,
    chmod_parent: bool = False,
    check_revocation: bool = True,
) -> Path:
    """Atomically commit an immutable generation into `<target_u_local_dir>/generations/<generation_id>/` and flip `CURRENT.json`.

    - Never copies or mutates writable revocation state (`PUBLISH_STATE.json` / `REVOCATION_LEDGER.jsonl`) inside generations.
    - Leaves `<target_u_local_dir>/PUBLISH_STATE.json` and prior `generations/<old_id>/` directories intact and immutable.
    - Enforces `.u-local.publish.lock` exclusion, single-segment `generation_id`, 0700/0600 permissions, and identity checks.
    """
    gen_id = validate_single_segment(generation_id, "generation_id")
    staging = Path(staging_dir)
    target = Path(target_u_local_dir)
    if confined_root is not None:
        assert_confined_to(staging, confined_root, allow_missing_leaf=False)
        assert_confined_to(target, confined_root, allow_missing_leaf=True)
    for bad_state in _REVOCATION_STATE_FILES:
        bad_p = staging / bad_state
        if bad_p.exists() or bad_p.is_symlink():
            raise ValueError(f"Immutable generation staging must not contain writable state file: {bad_state}")

    _prepare_lock_parent(target.parent, confined_root=confined_root, chmod_parent=chmod_parent)
    chmod_tree_private(staging)

    lock_ctx = (
        nullcontext()
        if already_locked
        else file_lock(publish_lock_path(target), confined_root=confined_root, chmod_parent=chmod_parent)
    )
    with lock_ctx:
        _verify_existing_u_local_identity(target, run_id=run_id, lane=lane)
        if check_revocation:
            blk = publish_state_block_reason(
                read_publish_state(target),
                check_tree_revoked=True,
                check_pending_cancelled=True,
            )
            if blk is not None:
                raise PermissionError(f"u_local_publish_blocked:{blk}")

        if not target.exists():
            target.mkdir(mode=0o700, parents=False, exist_ok=False)
            os.chmod(target, 0o700)
        gens_root = target / GENERATIONS_DIRNAME
        if gens_root.is_symlink():
            raise ValueError(f"Refusing symlink generations dir: {gens_root}")
        if not gens_root.exists():
            gens_root.mkdir(mode=0o700, parents=False, exist_ok=False)
            os.chmod(gens_root, 0o700)
        elif not gens_root.is_dir():
            raise ValueError(f"Non-directory generations path: {gens_root}")

        gen_dir = gens_root / gen_id
        if gen_dir.is_symlink():
            raise ValueError(f"Refusing symlink generation dir: {gen_dir}")
        if gen_dir.exists():
            if not gen_dir.is_dir():
                raise ValueError(f"Non-directory existing generation target: {gen_dir}")
            existing_urep_p = gen_dir / "U_REPORT.json"
            if existing_urep_p.is_symlink() or not existing_urep_p.is_file():
                raise ValueError(f"Existing generation dir missing U_REPORT.json: {gen_dir}")
            existing_urep = read_json_object(existing_urep_p)
            if (
                existing_urep.get("run_id") != run_id
                or existing_urep.get("lane") != lane
                or existing_urep.get("generation_id") != gen_id
                or (
                    u_report.get("artifact_manifest_digest")
                    and existing_urep.get("artifact_manifest_digest") != u_report.get("artifact_manifest_digest")
                )
            ):
                raise ValueError(f"Immutable generation collision mismatch for {gen_id!r}: {gen_dir}")
            shutil.rmtree(staging, ignore_errors=True)
        else:
            os.rename(staging, gen_dir)

        current_doc = {
            "schema": U_LOCAL_CURRENT_SCHEMA,
            "generation_id": gen_id,
            "generation_rel": f"{GENERATIONS_DIRNAME}/{gen_id}",
            "run_id": run_id,
            "lane": lane,
            "attempt_id": u_report.get("attempt_id"),
            "artifact_manifest_digest": u_report.get("artifact_manifest_digest"),
            "status": u_report.get("status"),
            "updated_at_utc": _utc_now(),
        }
        atomic_write_json(target / CURRENT_POINTER_FILENAME, current_doc, mode=0o600, confined_root=target)
        return gen_dir


def inspect_u_local_publication(
    u_local_dir: Path,
    *,
    check_tree_auth: bool = False,
) -> dict[str, Any]:
    """Single authoritative read-only view of a `u-local` directory for brief, tree, materials, and assets (P0-3 / P1-1).

    Acquires shared LOCK_SH on `.u-local.publish.lock`, reads the single revocation authority at `<u_local_dir>/PUBLISH_STATE.json`,
    resolves `<u_local_dir>/CURRENT.json` (fail-closed if corrupt; legacy flat read-only only when absent), and applies uniform
    revocation semantics across brief / tree / materials / assets matching Runner (`launch_memory.py`).
    """
    udir = Path(u_local_dir)
    if udir.is_symlink() or not udir.is_dir():
        return {
            "ok": False,
            "layout": "missing",
            "root_dir": str(udir),
            "payload_dir": None,
            "generation_id": None,
            "error_code": "u_local_dir_missing_or_symlink",
            "publish_state": _default_publish_state(),
            "parts": {
                k: {"available": False, "path": None, "reason": "u_local_dir_missing_or_symlink"}
                for k in ("brief", "tree", "materials", "assets")
            },
        }

    with readonly_shared_lock(publish_lock_path(udir)):
        pub_state = read_publish_state(udir)
        gen = resolve_u_local_generation(udir, allow_legacy_flat=True)
        global_rev = bool(pub_state.get("revoked") or pub_state.get("invalid_state_file"))
        tree_rev = bool(global_rev or pub_state.get("tree_revoked"))
        assets_rev = bool(global_rev or pub_state.get("assets_revoked"))

        if not gen["ok"] or gen["payload_dir"] is None:
            err = str(gen.get("error_code") or "no_published_generation")
            return {
                "ok": False,
                "layout": gen.get("layout"),
                "root_dir": str(udir),
                "payload_dir": None,
                "generation_id": gen.get("generation_id"),
                "error_code": err,
                "publish_state": pub_state,
                "parts": {
                    k: {"available": False, "path": None, "reason": "revoked" if global_rev else err}
                    for k in ("brief", "tree", "materials", "assets")
                },
            }

        pdir = Path(gen["payload_dir"])
        brief_p = pdir / "DEV_BRIEF_NEXT.md"
        tree_p = pdir / "TREE_NEXT.md"
        mat_p = pdir / "readonly_notes_bundle"
        assets_p = pdir / "REUSABLE_ASSETS_MANIFEST.json"
        pmeta_p = pdir / "PUBLISH_META.json"

        brief_ok = (not global_rev) and brief_p.is_file() and (not brief_p.is_symlink()) and brief_p.stat().st_size > 0
        brief_reason = None if brief_ok else ("revoked" if global_rev else "missing_brief")

        tree_auth_ok = True
        if check_tree_auth:
            tree_auth_ok = False
            if pmeta_p.is_file() and not pmeta_p.is_symlink():
                try:
                    tree_auth_ok = read_json_object(pmeta_p).get("publish_authorized") is True
                except Exception:
                    tree_auth_ok = False
        tree_exists = tree_p.is_file() and (not tree_p.is_symlink()) and tree_p.stat().st_size > 0
        tree_ok = (not tree_rev) and tree_exists and tree_auth_ok
        if tree_ok:
            tree_reason = None
        elif global_rev:
            tree_reason = "revoked"
        elif pub_state.get("tree_revoked"):
            tree_reason = "tree_revoked"
        elif not tree_exists:
            tree_reason = "missing_tree"
        else:
            tree_reason = "tree_not_publish_authorized"

        mat_exists = (
            mat_p.is_dir()
            and not mat_p.is_symlink()
            and any(mat_p.iterdir())
            and not any(child.is_symlink() for child in mat_p.rglob("*"))
        )
        mat_ok = (not global_rev) and mat_exists
        mat_reason = None if mat_ok else ("revoked" if global_rev else "missing_materials")

        assets_exists = assets_p.is_file() and not assets_p.is_symlink()
        assets_ok = (not assets_rev) and assets_exists
        assets_reason = None if assets_ok else ("revoked" if global_rev else ("assets_revoked" if pub_state.get("assets_revoked") else "missing_assets"))

        return {
            "ok": not global_rev,
            "layout": gen["layout"],
            "root_dir": str(udir),
            "payload_dir": str(pdir),
            "generation_id": gen["generation_id"],
            "error_code": "revoked" if global_rev else None,
            "publish_state": pub_state,
            "parts": {
                "brief": {"available": brief_ok, "path": str(brief_p) if brief_ok else None, "reason": brief_reason},
                "tree": {"available": tree_ok, "path": str(tree_p) if tree_ok else None, "reason": tree_reason},
                "materials": {"available": mat_ok, "path": str(mat_p) if mat_ok else None, "reason": mat_reason},
                "assets": {"available": assets_ok, "path": str(assets_p) if assets_ok else None, "reason": assets_reason},
            },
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

    with readonly_shared_lock(publish_lock_path(udir)):
        pub_state = read_publish_state(udir)
        if pub_state.get("assets_revoked") or pub_state.get("revoked"):
            return {
                "selectable": False,
                "reason": "assets_revoked",
                "assets": [],
                "publish_state": pub_state,
            }

        gen = resolve_u_local_generation(udir, allow_legacy_flat=True)
        if not gen["ok"] or gen["payload_dir"] is None:
            return {
                "selectable": False,
                "reason": str(gen.get("error_code") or "no_published_generation"),
                "assets": [],
                "publish_state": pub_state,
            }
        pdir = Path(gen["payload_dir"])

        manifest_p = pdir / "REUSABLE_ASSETS_MANIFEST.json"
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
        if manifest.get("save_assets_enabled") is not True or manifest.get("selectable_for_next_run") is not True:
            return {
                "selectable": False,
                "reason": str(manifest.get("disabled_reason") or "save_assets_disabled"),
                "assets": [],
                "publish_state": pub_state,
            }
        urep_p = pdir / "U_REPORT.json"
        if urep_p.is_symlink():
            return {
                "selectable": False,
                "reason": "invalid_u_report",
                "assets": [],
                "publish_state": pub_state,
            }
        if urep_p.is_file():
            try:
                urep_doc = read_json_object(urep_p)
            except Exception:
                return {
                    "selectable": False,
                    "reason": "invalid_u_report",
                    "assets": [],
                    "publish_state": pub_state,
                }
            if urep_doc.get("save_assets_enabled") is not True or urep_doc.get("selectable_for_next_run") is not True:
                return {
                    "selectable": False,
                    "reason": "report_assets_not_authorized",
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
        t0p_path = pdir / "T0_PROMOTION.json"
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
            "generation_id": gen.get("generation_id"),
            "layout": gen.get("layout"),
            "semantic_ruler_id": manifest_ruler,
            "manifest_role": "candidate_index_only",
            "save_assets_enabled": True,
            "assets": projected,
            "publish_state": pub_state,
        }
