"""Competition-level grouping and cross-round evolution comparison."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


ACTIVE_OR_CRASHED_STATUSES = frozenset({"running", "closeout", "crashed"})
_ACTIVE_STATUSES = set(ACTIVE_OR_CRASHED_STATUSES)


def _is_better(candidate: float, current: Optional[float], mode: str) -> bool:
    if current is None:
        return True
    return candidate < current if mode == "min" else candidate > current


def group_runs_by_competition(runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group runs by normalized competition and sort rounds chronologically."""
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for run in runs:
        comp = str(run.get("competition") or "unknown")
        buckets.setdefault(comp, []).append(run)

    groups: List[Dict[str, Any]] = []
    for comp, comp_runs in buckets.items():
        comp_runs_sorted = sorted(
            comp_runs,
            key=lambda r: (
                r.get("started_epoch")
                if r.get("started_epoch") is not None
                else (r.get("last_activity_epoch") or 0.0),
                str(r.get("run_id") or ""),
            ),
        )

        # Pick canonical metric_name and metric_mode (prefer active or latest run)
        metric_name = "score"
        metric_mode = "max"
        for r in reversed(comp_runs_sorted):
            if r.get("metric_name"):
                metric_name = str(r["metric_name"])
                metric_mode = str(r.get("metric_mode") or "max")
                break

        active_count = sum(
            1 for r in comp_runs_sorted if r.get("effective_status") in _ACTIVE_STATUSES
        )
        latest_activity = max(
            (
                float(r.get("last_activity_epoch") or r.get("started_epoch") or 0.0)
                for r in comp_runs_sorted
            ),
            default=0.0,
        )

        best_local: Optional[Dict[str, Any]] = None
        best_deliverable: Optional[Dict[str, Any]] = None
        best_public: Optional[Dict[str, Any]] = None

        rows: List[Dict[str, Any]] = []
        for r in comp_runs_sorted:
            local_sc = r.get("best_local_score")
            deliv_sc = r.get("best_deliverable_score")
            pub_sc = r.get("best_public_score")

            if isinstance(local_sc, (int, float)):
                if best_local is None or _is_better(local_sc, best_local["score"], metric_mode):
                    best_local = {"score": local_sc, "run_id": r["run_id"], "name": r["name"]}

            if isinstance(deliv_sc, (int, float)):
                if best_deliverable is None or _is_better(deliv_sc, best_deliverable["score"], metric_mode):
                    best_deliverable = {"score": deliv_sc, "run_id": r["run_id"], "name": r["name"]}

            if isinstance(pub_sc, (int, float)):
                if best_public is None or _is_better(pub_sc, best_public["score"], metric_mode):
                    best_public = {"score": pub_sc, "run_id": r["run_id"], "name": r["name"]}

            anomalies = r.get("anomalies") or []
            rows.append(
                {
                    "run_id": r["run_id"],
                    "name": r["name"],
                    "batch": r["batch"],
                    "effective_status": r["effective_status"],
                    "started_epoch": r.get("started_epoch"),
                    "last_activity_epoch": r.get("last_activity_epoch"),
                    "elapsed_seconds": r.get("elapsed_seconds"),
                    "p_version": r.get("p_version"),
                    "m_version": r.get("m_version"),
                    "u_enabled": bool(r.get("u_enabled")),
                    "baseline_score": r.get("baseline_score"),
                    "best_local_score": local_sc,
                    "best_deliverable_score": deliv_sc,
                    "best_public_score": pub_sc,
                    "cost_usd": r.get("cost_usd"),
                    "model_requests": r.get("model_requests"),
                    "anomalies_count": len(anomalies),
                }
            )

        groups.append(
            {
                "competition": comp,
                "metric_name": metric_name,
                "metric_mode": metric_mode,
                "active_count": active_count,
                "total_count": len(rows),
                "latest_activity_epoch": latest_activity,
                "best_local": best_local,
                "best_deliverable": best_deliverable,
                "best_public": best_public,
                "runs": rows,
            }
        )

    groups.sort(
        key=lambda g: (
            0 if g["active_count"] > 0 else 1,
            -g["active_count"],
            -g["latest_activity_epoch"],
            g["competition"],
        )
    )
    return groups
