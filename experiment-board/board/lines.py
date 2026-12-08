"""Read-only Three-Line (Darvin / RSI Research), Delivery Guard, and Authoritative GPU Lease loaders."""

from __future__ import annotations

import json
import sqlite3
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from board.gen2 import _pid_is_alive

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore

_TERMINAL_DARVIN = {"SUCCEEDED", "FAILED", "CANCELLED", "CANCELED", "TIMEOUT"}


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return raw if isinstance(raw, dict) else None
    except (OSError, ValueError):
        return None


def _read_yaml_safe(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.is_file():
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
        if yaml is not None:
            parsed = yaml.safe_load(text)
            return parsed if isinstance(parsed, dict) else None
        # Fallback minimal key: value parser
        out: Dict[str, Any] = {}
        for line in text.splitlines():
            if ":" in line and not line.lstrip().startswith("#") and not line.startswith(" "):
                k, _, v = line.partition(":")
                out[k.strip()] = v.strip().strip('"').strip("'")
        return out
    except Exception:
        return None


def _read_md_excerpt(path: Path, max_chars: int = 900) -> Tuple[Optional[str], str]:
    try:
        if not path.is_file():
            return None, ""
        text = path.read_text(encoding="utf-8", errors="replace")[: max_chars * 2]
        title = None
        body_lines: List[str] = []
        for line in text.splitlines():
            s = line.strip()
            if not s:
                continue
            if title is None and s.startswith("#"):
                title = s.lstrip("#").strip()
                continue
            body_lines.append(s)
            if sum(len(x) for x in body_lines) >= max_chars:
                break
        return title, "\n".join(body_lines)[:max_chars]
    except OSError:
        return None, ""


def _infer_darvin_slug(study: Dict[str, Any], run_dir_name: str, known_by_subnet: Dict[int, str]) -> Optional[str]:
    for key in ("ui_subnet_id", "api_subnet_id", "subnet_id"):
        val = study.get(key)
        if isinstance(val, int) and val in known_by_subnet:
            return known_by_subnet[val]
    low = f"{study.get('slug') or ''} {study.get('title') or ''} {run_dir_name}".lower()
    for slug in ("ppt322", "action314", "asr277", "face255", "obstacle270", "vop294"):
        prefix = "".join(ch for ch in slug if ch.isalpha())
        if slug in low or (prefix and prefix in low):
            return slug
    return None


def _read_darvin_sqlite_ro(db_path: Path) -> Optional[Dict[str, Any]]:
    """Strictly read-only SQLite URI connection so active Darvin runs are never locked."""
    try:
        quoted = urllib.parse.quote(str(db_path.resolve()))
        conn = sqlite3.connect(f"file:{quoted}?mode=ro", uri=True, timeout=1.5)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error:
        return None

    try:
        st_row = conn.execute("SELECT body FROM study WHERE id = 1").fetchone()
        if st_row is None:
            return None
        study = json.loads(st_row["body"])
        cands = [json.loads(r["body"]) for r in conn.execute("SELECT body FROM candidate ORDER BY id")]
        bindings = [dict(r) for r in conn.execute("SELECT * FROM binding")]
        jobs = [dict(r) for r in conn.execute("SELECT * FROM job ORDER BY updated_at DESC, job_id")]
        local_rows = conn.execute("SELECT COUNT(*) AS cnt FROM local_result").fetchone()
        local_count = int(local_rows["cnt"]) if local_rows else 0
        return {
            "db_path": str(db_path),
            "run_name": db_path.parent.parent.name if db_path.parent.name == "ledger" else db_path.parent.name,
            "study": study,
            "candidates": cands,
            "bindings": bindings,
            "jobs": jobs,
            "local_results_count": local_count,
        }
    except (sqlite3.Error, ValueError, KeyError):
        return None
    finally:
        try:
            conn.close()
        except sqlite3.Error:
            pass


def load_darvin_line(
    *,
    repo_dir: Optional[Path],
    run_dirs: Sequence[str],
    gen2_runs: Sequence[Dict[str, Any]] = (),
    now: Optional[float] = None,
) -> Dict[str, Any]:
    now_ts = time.time() if now is None else float(now)
    boards: Dict[str, Dict[str, Any]] = {}
    subnet_to_slug: Dict[int, str] = {}

    if repo_dir is not None and repo_dir.is_dir():
        # Load boards/*.yaml
        bdir = repo_dir / "boards"
        if bdir.is_dir():
            for yf in sorted(bdir.glob("*.yaml")):
                doc = _read_yaml_safe(yf)
                if not doc:
                    continue
                slug = str(doc.get("slug") or yf.stem).strip()
                sid = doc.get("subnet_id")
                if isinstance(sid, int):
                    subnet_to_slug[sid] = slug
                scoring = doc.get("scoring") if isinstance(doc.get("scoring"), dict) else {}
                direction = "min" if str(scoring.get("direction") or "").lower().startswith("min") else "max"
                boards[slug] = {
                    "slug": slug,
                    "subnet_id": sid,
                    "title": str(doc.get("title") or slug),
                    "protocol": doc.get("protocol"),
                    "direction": direction,
                    "online_best": None,
                    "round2_submission": None,
                    "dev_metric": None,
                    "best_score": None,
                    "latest_score": None,
                    "best_candidate_id": None,
                    "candidate_count": 0,
                    "binding_count": 0,
                    "job_count": 0,
                    "succeeded_jobs": 0,
                    "active_jobs": 0,
                    "failed_jobs": 0,
                    "latest_job_status": None,
                    "latest_updated_at": None,
                    "local_results_count": 0,
                    "ledger_runs": [],
                }

        # Load competitions/*/MANIFEST.yaml
        cdir = repo_dir / "competitions"
        if cdir.is_dir():
            for mf in sorted(cdir.glob("*/MANIFEST.yaml")):
                doc = _read_yaml_safe(mf)
                if not doc:
                    continue
                slug = str(doc.get("slug") or mf.parent.name).strip()
                sid = doc.get("subnet_id")
                if isinstance(sid, int):
                    subnet_to_slug[sid] = slug
                entry = boards.setdefault(
                    slug,
                    {
                        "slug": slug,
                        "subnet_id": sid,
                        "title": str(doc.get("title") or slug),
                        "protocol": doc.get("protocol"),
                        "direction": "max",
                        "online_best": None,
                        "round2_submission": None,
                        "dev_metric": None,
                        "best_score": None,
                        "latest_score": None,
                        "best_candidate_id": None,
                        "candidate_count": 0,
                        "binding_count": 0,
                        "job_count": 0,
                        "succeeded_jobs": 0,
                        "active_jobs": 0,
                        "failed_jobs": 0,
                        "latest_job_status": None,
                        "latest_updated_at": None,
                        "local_results_count": 0,
                        "ledger_runs": [],
                    },
                )
                if sid is not None and entry.get("subnet_id") is None:
                    entry["subnet_id"] = sid
                if doc.get("title"):
                    entry["title"] = str(doc["title"])
                ob = doc.get("online_best") if isinstance(doc.get("online_best"), dict) else None
                if ob and ob.get("score") is not None:
                    entry["online_best"] = {
                        "score": ob.get("score"),
                        "submission_id": ob.get("submission_id"),
                        "commit": ob.get("commit"),
                    }
                r2 = doc.get("round2_submission") if isinstance(doc.get("round2_submission"), dict) else None
                if r2:
                    entry["round2_submission"] = {
                        "submission_id": r2.get("submission_id"),
                        "model_app_id": r2.get("model_app_id"),
                        "model_name": r2.get("model_name"),
                        "task_id": r2.get("task_id"),
                        "submitted_at": r2.get("submitted_at"),
                        "dev_metric": r2.get("dev_metric"),
                        "commit": str(r2.get("commit") or "")[:10],
                    }
                    if r2.get("dev_metric"):
                        entry["dev_metric"] = str(r2["dev_metric"])

    # Scan SQLite ledgers read-only + disk4 evidence manifests
    disk4_evidence: List[Dict[str, Any]] = []
    seen_dbs: set[Path] = set()
    for raw_dir in run_dirs:
        if not raw_dir:
            continue
        base = Path(raw_dir)
        if not base.is_dir():
            continue
        # SQLite ledgers (depth <= 3)
        for pattern in ("ledger.sqlite3", "*/ledger.sqlite3", "*/*/ledger.sqlite3"):
            for db_p in sorted(base.glob(pattern)):
                r_db = db_p.resolve()
                if r_db in seen_dbs:
                    continue
                seen_dbs.add(r_db)
                parsed = _read_darvin_sqlite_ro(r_db)
                if not parsed:
                    continue
                study = parsed["study"]
                slug = _infer_darvin_slug(study, parsed["run_name"], subnet_to_slug)
                if not slug:
                    continue
                entry = boards.setdefault(
                    slug,
                    {
                        "slug": slug,
                        "subnet_id": study.get("ui_subnet_id"),
                        "title": str(study.get("title") or slug),
                        "protocol": None,
                        "direction": str(study.get("direction") or "max"),
                        "online_best": None,
                        "round2_submission": None,
                        "dev_metric": None,
                        "best_score": None,
                        "latest_score": None,
                        "best_candidate_id": None,
                        "candidate_count": 0,
                        "binding_count": 0,
                        "job_count": 0,
                        "succeeded_jobs": 0,
                        "active_jobs": 0,
                        "failed_jobs": 0,
                        "latest_job_status": None,
                        "latest_updated_at": None,
                        "local_results_count": 0,
                        "ledger_runs": [],
                    },
                )
                direction = str(study.get("direction") or entry.get("direction") or "max")
                entry["direction"] = direction
                entry["candidate_count"] += len(parsed["candidates"])
                entry["binding_count"] += len(parsed["bindings"])
                entry["local_results_count"] += parsed["local_results_count"]
                jobs = parsed["jobs"]
                entry["job_count"] += len(jobs)

                run_best = None
                run_latest = None
                run_latest_status = None
                run_latest_ts = None
                for j in jobs:
                    st = str(j.get("status") or "").upper()
                    sc = j.get("final_score")
                    ts = j.get("updated_at")
                    if st == "SUCCEEDED":
                        entry["succeeded_jobs"] += 1
                    elif st in _TERMINAL_DARVIN:
                        entry["failed_jobs"] += 1
                    else:
                        entry["active_jobs"] += 1

                    if run_latest_ts is None or (isinstance(ts, (int, float)) and ts > run_latest_ts):
                        run_latest_ts = ts
                        run_latest_status = st
                        if isinstance(sc, (int, float)):
                            run_latest = float(sc)

                    if isinstance(sc, (int, float)):
                        if run_best is None or (sc < run_best if direction == "min" else sc > run_best):
                            run_best = float(sc)
                        cur_best = entry["best_score"]
                        if cur_best is None or (sc < cur_best if direction == "min" else sc > cur_best):
                            entry["best_score"] = round(float(sc), 4)
                            entry["best_candidate_id"] = j.get("candidate_id")

                if run_latest_ts is not None and (
                    entry["latest_updated_at"] is None or run_latest_ts > entry["latest_updated_at"]
                ):
                    entry["latest_updated_at"] = run_latest_ts
                    entry["latest_job_status"] = run_latest_status
                    if run_latest is not None:
                        entry["latest_score"] = round(run_latest, 4)

                entry["ledger_runs"].append(
                    {
                        "run_name": parsed["run_name"],
                        "candidates": len(parsed["candidates"]),
                        "bindings": len(parsed["bindings"]),
                        "jobs": len(jobs),
                        "best_score": round(run_best, 4) if run_best is not None else None,
                        "latest_status": run_latest_status,
                        "updated_at": run_latest_ts,
                    }
                )

        # Evidence manifests & receipts under disk4/darvin-rsi
        try:
            for child in sorted(base.iterdir()):
                if not child.is_dir():
                    continue
                em = _read_json_safe(child / "EVIDENCE_MANIFEST.json")
                ver = _read_json_safe(child / "VERSIONS.json")
                rpt_title, rpt_excerpt = _read_md_excerpt(child / "REPORT.md", max_chars=420)
                receipts_dir = child / "receipts"
                receipt_files = (
                    sorted(p.name for p in receipts_dir.glob("*.json")) if receipts_dir.is_dir() else []
                )
                if em or ver or rpt_title or receipt_files:
                    disk4_evidence.append(
                        {
                            "name": child.name,
                            "path": str(child),
                            "created_utc": (em or {}).get("created_utc"),
                            "title": rpt_title or child.name,
                            "excerpt": rpt_excerpt,
                            "receipt_count": len(receipt_files),
                            "receipts": receipt_files[:8],
                            "has_manifest": em is not None,
                            "runs_compared": list(((em or {}).get("runs_compared") or {}).keys()),
                        }
                    )
        except OSError:
            pass

    # Keep runs sorted newest first per board
    preferred_order = ["ppt322", "action314", "asr277", "face255", "obstacle270", "vop294"]
    ordered_slugs = [s for s in preferred_order if s in boards] + sorted(
        s for s in boards if s not in preferred_order
    )
    items = []
    for slug in ordered_slugs:
        b = boards[slug]
        b["ledger_runs"].sort(key=lambda x: float(x.get("updated_at") or 0), reverse=True)
        b["ledger_runs"] = b["ledger_runs"][:6]
        items.append(b)

    darvin_gen2 = [
        r for r in gen2_runs if any(k in str(r.get("competition") or "").lower() for k in ("ppt", "darvin", "action", "asr", "face", "obstacle", "vop"))
    ]

    return {
        "generated_at": now_ts,
        "board_count": len(items),
        "boards": items,
        "disk4_evidence": disk4_evidence,
        "gen2_runs": darvin_gen2,
    }


def load_rsi_research_line(
    *,
    research_dir: Optional[Path],
    mlebench_summary: Optional[Dict[str, Any]] = None,
    bench_ledger_summary: Optional[Dict[str, Any]] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    now_ts = time.time() if now is None else float(now)
    campaigns: List[Dict[str, Any]] = []
    firewall: Optional[Dict[str, Any]] = None
    frozen_baselines: Optional[Dict[str, Any]] = None

    if research_dir is not None and research_dir.is_dir():
        try:
            for child in sorted(research_dir.iterdir()):
                if not child.is_dir() or child.name.startswith("."):
                    continue
                fw = _read_json_safe(child / "inputs" / "firewall_state.json") or _read_json_safe(
                    child / "firewall_state.json"
                )
                if fw and firewall is None:
                    def _safe_fw_int(v: Any, default: int = 0) -> int:
                        if isinstance(v, bool):
                            return default
                        if isinstance(v, int):
                            return v
                        if isinstance(v, float):
                            return int(v)
                        if isinstance(v, str) and v.strip().isdigit():
                            return int(v.strip())
                        return default

                    def _safe_fw_float(v: Any, default: float = 0.0) -> float:
                        if isinstance(v, bool):
                            return default
                        try:
                            return float(v)
                        except (TypeError, ValueError):
                            return default

                    firewall = {
                        "campaign_id": str(fw.get("campaign_id") or "") or None,
                        "weekly_spend_usd": _safe_fw_float(fw.get("weekly_spend_usd"), 0.0),
                        "weekly_budget_usd": _safe_fw_float(fw.get("weekly_budget_usd"), 0.0),
                        "gen_runs": _safe_fw_int(fw.get("gen_runs"), 0),
                        "gen_gpu_hours": _safe_fw_float(fw.get("gen_gpu_hours"), 0.0),
                        "weekly_live_prs": _safe_fw_int(fw.get("weekly_live_prs"), 0),
                        "active_deadlines": len([d for d in (fw.get("deadlines") or []) if isinstance(d, dict) and d.get("active")]),
                    }
                fb = _read_json_safe(child / "FROZEN_BASELINES.json")
                if fb and frozen_baselines is None:
                    repos = fb.get("repos") if isinstance(fb.get("repos"), dict) else {}
                    frozen_baselines = {
                        "frozen_utc": fb.get("frozen_utc"),
                        "repos": [
                            {
                                "name": k,
                                "branch": v.get("branch"),
                                "head_short": v.get("head_short"),
                                "head_subject": v.get("head_subject"),
                            }
                            for k, v in repos.items()
                            if isinstance(v, dict)
                        ],
                    }

                combined = _read_json_safe(child / "eval_12slots" / "COMBINED_12_RESULTS.json") or _read_json_safe(
                    child / "COMBINED_12_RESULTS.json"
                )
                proposals = _read_json_safe(child / "proposals" / "PROPOSALS_SUMMARY.json")
                versions = _read_json_safe(child / "freeze" / "versions.json")
                rpt_path = child / "FINAL_REPORT.md"
                if not rpt_path.is_file():
                    rpt_path = child / "REPORT.md"
                title, excerpt = _read_md_excerpt(rpt_path, max_chars=520)

                campaigns.append(
                    {
                        "id": child.name,
                        "path": str(child),
                        "title": title or child.name,
                        "excerpt": excerpt,
                        "has_final_report": (child / "FINAL_REPORT.md").is_file(),
                        "status": (combined or {}).get("status") or ("archived" if rpt_path.is_file() else "active"),
                        "model": (combined or {}).get("model"),
                        "host": (combined or {}).get("host"),
                        "finished_utc": (combined or {}).get("finished_utc") or (fb or {}).get("frozen_utc"),
                        "has_combined_12": combined is not None,
                        "has_proposals": proposals is not None,
                        "has_versions": versions is not None,
                    }
                )
        except OSError:
            pass

    return {
        "generated_at": now_ts,
        "campaign_count": len(campaigns),
        "campaigns": campaigns,
        "firewall": firewall,
        "frozen_baselines": frozen_baselines,
        "mlebench_summary": mlebench_summary,
        "bench_ledger_summary": bench_ledger_summary,
    }


def _host_key(raw: Any) -> str:
    low = str(raw or "").strip().lower()
    if low in {"local", "gpu16"}:
        return "gpu16"
    return low


def load_authoritative_gpu_leases(
    shared_sched_path: Optional[Path],
    *,
    gen2_runs: Sequence[Dict[str, Any]] = (),
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Read active GPU reservations from authoritative /mnt/disk3/zengzhitao/rsi-global-gpu-sched.json."""
    now_ts = time.time() if now is None else float(now)
    leases: List[Dict[str, Any]] = []
    seen_keys: set[Tuple[str, int, str]] = set()

    if shared_sched_path is not None and shared_sched_path.is_file():
        data = _read_json_safe(shared_sched_path)
        reservations = (data or {}).get("reservations") if isinstance(data, dict) else None
        if isinstance(reservations, dict):
            for res_id, rec in reservations.items():
                if not isinstance(rec, dict) or not rec.get("active"):
                    continue
                if _pid_is_alive(rec.get("controller_pid")) is False:
                    continue
                lease_until = rec.get("lease_until") or rec.get("deadline_epoch")
                if isinstance(lease_until, (int, float)) and float(lease_until) < now_ts - 120.0:
                    continue
                host = _host_key(rec.get("host"))
                if not host:
                    continue
                raw_indices = rec.get("gpu_indices")
                if isinstance(raw_indices, list) and raw_indices:
                    indices = [int(i) for i in raw_indices if isinstance(i, int) or str(i).isdigit()]
                else:
                    idx = rec.get("gpu_index") if rec.get("gpu_index") is not None else rec.get("index")
                    indices = [int(idx)] if (isinstance(idx, int) or (idx is not None and str(idx).isdigit())) else []

                rem_sec = (
                    max(0.0, float(lease_until) - now_ts)
                    if isinstance(lease_until, (int, float))
                    else None
                )
                run_id = str(rec.get("run_id") or rec.get("resource_owner") or rec.get("cid") or res_id)
                for idx in indices:
                    k = (host, idx, run_id)
                    if k in seen_keys:
                        continue
                    seen_keys.add(k)
                    leases.append(
                        {
                            "host": host,
                            "gpu_index": idx,
                            "group_id": rec.get("group_id"),
                            "job_id": str(rec.get("job_id") or res_id),
                            "run_id": run_id,
                            "container_id": rec.get("container_id"),
                            "container_name": rec.get("container_name"),
                            "status": str(rec.get("status") or "running"),
                            "exclusive": bool(rec.get("exclusive", True)),
                            "mib": rec.get("mib"),
                            "allocated_epoch": rec.get("allocated_epoch") or rec.get("lease_started_at"),
                            "lease_until": lease_until,
                            "remaining_sec": round(rem_sec, 1) if rem_sec is not None else None,
                            "source": "rsi-global-gpu-sched",
                        }
                    )

    # Supplement with active Gen 2 runs if lease not yet in sched snapshot
    for gr in gen2_runs:
        if gr.get("effective_status") != "running":
            continue
        gl = gr.get("gpu_lease")
        if not isinstance(gl, dict) or not gl.get("active", True):
            continue
        if _pid_is_alive(gl.get("controller_pid")) is False:
            continue
        lease_until = gl.get("lease_until") or gl.get("deadline_epoch")
        if isinstance(lease_until, (int, float)) and float(lease_until) < now_ts - 120.0:
            continue
        host = _host_key(gl.get("host") or gr.get("worker"))
        if not host:
            continue
        indices = gl.get("gpu_indices") if isinstance(gl.get("gpu_indices"), list) else []
        if not indices and gl.get("gpu_index") is not None:
            indices = [gl["gpu_index"]]
        elif not indices and gl.get("index") is not None:
            indices = [gl["index"]]
        run_id = str(gr.get("run_id") or "")
        for idx in indices:
            try:
                i_idx = int(idx)
            except (TypeError, ValueError):
                continue
            k = (host, i_idx, run_id)
            if k in seen_keys:
                continue
            seen_keys.add(k)
            rem_sec = (
                max(0.0, float(lease_until) - now_ts)
                if isinstance(lease_until, (int, float))
                else gr.get("remaining_sec")
            )
            leases.append(
                {
                    "host": host,
                    "gpu_index": i_idx,
                    "group_id": gl.get("group_id"),
                    "job_id": str(gl.get("job_id") or run_id),
                    "run_id": run_id,
                    "container_id": gl.get("container_id") or gr.get("container_id"),
                    "container_name": gl.get("container_name") or gr.get("container_name"),
                    "status": "running",
                    "exclusive": bool(gl.get("exclusive", True)),
                    "mib": gl.get("mib"),
                    "allocated_epoch": gl.get("allocated_epoch") or gl.get("lease_started_at"),
                    "lease_until": lease_until,
                    "remaining_sec": round(float(rem_sec), 1) if isinstance(rem_sec, (int, float)) else None,
                    "source": "gen2_run",
                }
            )

    leases.sort(key=lambda x: (0 if x["host"] == "gpu52" else 1, x["host"], x["gpu_index"]))
    return {
        "source_path": str(shared_sched_path) if shared_sched_path else None,
        "source_exists": bool(shared_sched_path and shared_sched_path.is_file()),
        "active_count": len(leases),
        "leases": leases,
    }


def enrich_gpu_machines_with_leases(
    machines: Sequence[Dict[str, Any]],
    gpu_leases_payload: Dict[str, Any],
    gen2_runs: Sequence[Dict[str, Any]] = (),
) -> List[Dict[str, Any]]:
    leases = gpu_leases_payload.get("leases") or []
    by_host_idx: Dict[Tuple[str, int], Dict[str, Any]] = {}
    by_host: Dict[str, List[Dict[str, Any]]] = {}
    for l in leases:
        hk = _host_key(l.get("host"))
        idx = int(l.get("gpu_index"))
        by_host_idx[(hk, idx)] = l
        by_host.setdefault(hk, []).append(l)

    gen2_by_id = {str(r.get("run_id")): r for r in gen2_runs if r.get("run_id")}

    enriched: List[Dict[str, Any]] = []
    for m in machines:
        mc = dict(m)
        hk = _host_key(mc.get("machine_id") or mc.get("name"))
        is_gpu52 = hk == "gpu52"
        mc["priority_pool"] = is_gpu52
        mc["tier_label"] = "6×H100 优先池" if is_gpu52 else ("8×A100" if mc.get("gpu_total") == 8 else f"{mc.get('gpu_total', 0)}×A100")

        host_leases = list(by_host.get(hk, []))
        gpus_out: List[Dict[str, Any]] = []
        for g in mc.get("gpus") or []:
            gc = dict(g)
            l = by_host_idx.get((hk, int(gc.get("index", -1))))
            if l:
                gr = gen2_by_id.get(str(l.get("run_id") or ""))
                gc["lease"] = {
                    **l,
                    "competition": gr.get("competition") if gr else None,
                    "phase": gr.get("phase") if gr else None,
                    "model": ((gr.get("cost_summary") or {}).get("model")) if gr else None,
                }
            else:
                gc["lease"] = None
            gpus_out.append(gc)
        mc["gpus"] = gpus_out
        mc["leases"] = host_leases
        mc["lease_count"] = len(host_leases)
        enriched.append(mc)

    # Sort GPU52 (6×H100 priority pool) first, preserve relative order for others
    enriched.sort(key=lambda x: (0 if x.get("priority_pool") else 1))
    return enriched


def build_unified_delivery_guard(
    benchmarks: Dict[str, Dict[str, Any]],
    gen2_runs: Sequence[Dict[str, Any]],
    *,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Aggregate 4-light delivery safety guard across Kaggle benchmarks and Gen 2 runs."""
    by_competition: Dict[str, Dict[str, Any]] = {}
    by_gen2_run: Dict[str, Dict[str, Any]] = {}
    items: List[Dict[str, Any]] = []

    gen2_by_comp: Dict[str, List[Dict[str, Any]]] = {}
    for r in gen2_runs:
        rid = str(r.get("run_id") or "")
        dg = dict(r.get("delivery_guard") or {})
        by_gen2_run[rid] = dg
        comp = str(r.get("competition") or "").strip()
        if comp:
            gen2_by_comp.setdefault(comp, []).append(r)

    # Deduplicate alias keys in benchmarks (e.g. "enveda" vs "enveda-CASMI26-...")
    grouped: Dict[str, Tuple[List[str], Dict[str, Any]]] = {}
    for slug, bm in (benchmarks or {}).items():
        if not isinstance(bm, dict) or bm.get("group") != "board":
            continue
        if bm.get("ended"):
            continue
        dedup_key = str(
            bm.get("kaggle_url")
            or bm.get("competition")
            or bm.get("title")
            or slug
        ).strip().lower()
        if dedup_key not in grouped:
            grouped[dedup_key] = ([slug], bm)
        else:
            grouped[dedup_key][0].append(slug)

    for _dedup_key, (aliases, bm) in grouped.items():
        # Prefer shortest canonical slug for display (e.g. "enveda", "quantum")
        slug = min(aliases, key=lambda s: (len(s), s))
        fs = bm.get("final_selection") if isinstance(bm.get("final_selection"), dict) else {}
        issues = fs.get("issues") if isinstance(fs.get("issues"), list) else []
        sec_to_dl = fs.get("seconds_to_deadline")
        hours_left = round(float(sec_to_dl) / 3600.0, 1) if isinstance(sec_to_dl, (int, float)) else None

        has_dup_fp = any(isinstance(i, dict) and i.get("reason") == "duplicate_fingerprint" for i in issues)
        confirmed_accts = fs.get("confirmed_accounts") or []
        unconfirmed_accts = fs.get("unconfirmed_accounts") or []
        req_accts = fs.get("required_accounts") or []

        if has_dup_fp:
            hetero_ok: Optional[bool] = False
        elif confirmed_accts and not unconfirmed_accts and fs.get("receipt_exists"):
            hetero_ok = True
        else:
            hetero_ok = None

        if confirmed_accts and not unconfirmed_accts and not issues:
            manual_status = "confirmed"
        elif not req_accts:
            manual_status = "not_applicable"
        elif hours_left is not None and hours_left <= 6.0:
            manual_status = "critical_6h"
        elif hours_left is not None and hours_left <= 24.0:
            manual_status = "urgent_24h"
        else:
            manual_status = "pending_manual_confirmation"

        # Overlay any matching Gen 2 run probe/circuit breaker across all aliases
        matched_g2: List[Dict[str, Any]] = []
        seen_g2_ids: set[str] = set()
        for al in aliases:
            for gr in gen2_by_comp.get(al, []):
                gid = str(gr.get("run_id") or "")
                if gid not in seen_g2_ids:
                    seen_g2_ids.add(gid)
                    matched_g2.append(gr)
        deploy_probe_ok: Optional[bool] = None
        cb_open = False
        cb_reason = None
        for gr in matched_g2:
            gdg = gr.get("delivery_guard") or {}
            if gdg.get("deploy_probe_ok") is not None:
                deploy_probe_ok = gdg["deploy_probe_ok"]
            if gdg.get("circuit_breaker_open"):
                cb_open = True
                cb_reason = gdg.get("circuit_breaker_reason")
            if hetero_ok is None and gdg.get("heterogeneous_pair_ok") is not None:
                hetero_ok = gdg["heterogeneous_pair_ok"]

        if cb_open or manual_status == "critical_6h" or (has_dup_fp and hours_left is not None and hours_left <= 24.0):
            overall = "crit"
        elif manual_status == "urgent_24h" or has_dup_fp or deploy_probe_ok is False or (
            manual_status == "pending_manual_confirmation" and hours_left is not None and hours_left <= 168.0
        ):
            overall = "warn"
        else:
            overall = "ok"

        rec = {
            "scope": "competition",
            "id": slug,
            "competition": slug,
            "heterogeneous_pair_ok": hetero_ok,
            "manual_selection_status": manual_status,
            "deploy_probe_ok": deploy_probe_ok,
            "circuit_breaker_open": cb_open,
            "circuit_breaker_reason": cb_reason,
            "hours_to_deadline": hours_left,
            "issues": [str(i.get("reason")) for i in issues if isinstance(i, dict) and i.get("reason")],
            "submissions_url": fs.get("submissions_url"),
            "overall_level": overall,
        }
        for al in aliases:
            by_competition[al] = rec
        items.append(rec)

    # Also include active/recent Gen 2 runs that are not already represented as Kaggle board slugs
    for r in gen2_runs:
        rid = str(r.get("run_id") or "")
        comp = str(r.get("competition") or "")
        if comp in by_competition:
            continue
        dg = dict(r.get("delivery_guard") or {})
        items.append(
            {
                "scope": "gen2_run",
                "id": rid,
                "competition": comp,
                "run_id": rid,
                "heterogeneous_pair_ok": dg.get("heterogeneous_pair_ok"),
                "manual_selection_status": dg.get("manual_selection_status") or "not_applicable",
                "deploy_probe_ok": dg.get("deploy_probe_ok"),
                "circuit_breaker_open": bool(dg.get("circuit_breaker_open")),
                "circuit_breaker_reason": dg.get("circuit_breaker_reason"),
                "hours_to_deadline": dg.get("hours_to_deadline"),
                "issues": [],
                "submissions_url": None,
                "overall_level": dg.get("overall_level") or "ok",
            }
        )

    sev_rank = {"crit": 0, "warn": 1, "ok": 2}
    items.sort(
        key=lambda x: (
            sev_rank.get(str(x.get("overall_level")), 2),
            float(x["hours_to_deadline"]) if isinstance(x.get("hours_to_deadline"), (int, float)) else 1e9,
            str(x.get("id") or ""),
        )
    )

    return {
        "summary": {
            "total": len(items),
            "crit_count": sum(1 for x in items if x.get("overall_level") == "crit"),
            "warn_count": sum(1 for x in items if x.get("overall_level") == "warn"),
            "ok_count": sum(1 for x in items if x.get("overall_level") == "ok"),
            "circuit_breakers_open": sum(1 for x in items if x.get("circuit_breaker_open")),
            "duplicate_fp_count": sum(1 for x in items if x.get("heterogeneous_pair_ok") is False),
            "urgent_manual_count": sum(
                1 for x in items if x.get("manual_selection_status") in {"urgent_24h", "critical_6h"}
            ),
            "probe_failed_count": sum(1 for x in items if x.get("deploy_probe_ok") is False),
        },
        "items": items,
        "by_competition": by_competition,
        "by_gen2_run": by_gen2_run,
    }
