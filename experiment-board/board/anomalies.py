"""Deterministic anomaly detection rules for RSI Director runs."""

from __future__ import annotations

from typing import Any, Dict, List


def _build_deadline_selection_alert(
    fs_status: Dict[str, Any],
    *,
    competition: str = "",
) -> Dict[str, str] | None:
    if not isinstance(fs_status, dict) or not fs_status.get("needs_confirmation"):
        return None
    unconfirmed = [str(a) for a in (fs_status.get("unconfirmed_accounts") or []) if str(a).strip()]
    issues = [i for i in (fs_status.get("issues") or []) if isinstance(i, dict)]
    sec_left = fs_status.get("seconds_to_deadline")
    hrs_str = f"{max(0.0, float(sec_left)) / 3600.0:.1f}h" if isinstance(sec_left, (int, float)) else "<=24h"
    reasons = sorted({str(i.get("reason") or "unconfirmed") for i in issues})
    comp_tag = f"{competition} " if competition else ""
    acct_list = ", ".join(unconfirmed) if unconfirmed else "未核销账号"
    url = str(fs_status.get("submissions_url") or "").strip()
    detail_parts = [f"距截榜仅剩 {hrs_str}，待确认账号：{acct_list}"]
    if reasons:
        detail_parts.append(f"问题：{', '.join(reasons)}")
    if url:
        detail_parts.append(f"请核对勾选并登记回执：{url}")
    return {
        "code": "DEADLINE_FINAL_SELECTION_UNCONFIRMED",
        "severity": "critical",
        "title": f"截榜前24h未确认最终勾选（{comp_tag}剩 {hrs_str}，缺 {len(unconfirmed) or 1} 账号）",
        "detail": "；".join(detail_parts) + "。",
    }


def detect_deadline_selection_anomalies(
    benchmarks: Dict[str, Dict[str, Any]],
    now: float,
) -> List[Dict[str, Any]]:
    """Emit red critical board alerts for competitions within 24h of deadline lacking confirmed receipts."""
    out: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for slug, bm in (benchmarks or {}).items():
        if not isinstance(bm, dict):
            continue
        comp = str(bm.get("competition") or slug)
        if comp != slug or comp in seen:
            continue
        seen.add(comp)
        fs_status = bm.get("final_selection")
        alert = _build_deadline_selection_alert(fs_status, competition=comp)
        if alert is None:
            continue
        out.append(
            {
                "run_id": f"competition::{comp}",
                "run_name": str(bm.get("title") or comp),
                "batch": "deadline",
                "competition": comp,
                "effective_status": "deadline_alert",
                "last_activity_epoch": float(now),
                "unconfirmed_accounts": list(fs_status.get("unconfirmed_accounts") or []),
                "submissions_url": fs_status.get("submissions_url"),
                **alert,
            }
        )
    return out


def detect_anomalies(
    summary: Dict[str, Any],
    now: float,
    stall_threshold_seconds: int = 1200,
    deadline_warning_seconds: int = 2700,
) -> List[Dict[str, str]]:
    """Evaluate deterministic anomaly rules against a run summary."""
    alerts: List[Dict[str, str]] = []
    effective_status = str(summary.get("effective_status") or "").lower()
    raw_status = str(summary.get("raw_status") or "").lower()
    phase = str(summary.get("phase") or "").lower()
    systemd = summary.get("systemd") if isinstance(summary.get("systemd"), dict) else None
    sd_active = str((systemd or {}).get("active_state") or "").lower()

    # 1. SERVICE_DEAD
    if effective_status == "crashed":
        alerts.append(
            {
                "code": "SERVICE_DEAD",
                "severity": "critical",
                "title": "服务已崩溃退出",
                "detail": "STATE.status 仍为 running，但 systemd 服务已非 active 且本地 Director/Task 进程均无存活迹象。",
            }
        )

    # 2. RUN_FAILED
    if raw_status == "failed" or sd_active == "failed":
        alerts.append(
            {
                "code": "RUN_FAILED",
                "severity": "critical",
                "title": "实验运行失败",
                "detail": f"STATE.status={raw_status or 'unknown'}"
                + (f"，systemd={sd_active}" if sd_active else ""),
            }
        )

    # 3. STALLED
    last_act = summary.get("last_activity_epoch")
    if (
        effective_status in {"running", "closeout"}
        and isinstance(last_act, (int, float))
        and (now - float(last_act)) > stall_threshold_seconds
    ):
        idle_mins = int((now - float(last_act)) // 60)
        alerts.append(
            {
                "code": "STALLED",
                "severity": "critical",
                "title": f"疑似卡死（已静默 {idle_mins} 分钟）",
                "detail": f"最近文件写入距今 {int(now - float(last_act))}s，超过阈值 {stall_threshold_seconds}s。",
            }
        )

    # 4. HTTP_ERRORS
    http_tail = summary.get("http_tail") if isinstance(summary.get("http_tail"), dict) else {}
    err_cnt = int(http_tail.get("recent_error_count") or 0)
    latest_err = bool(http_tail.get("latest_request_error"))
    if effective_status in {"running", "closeout"} and (err_cnt >= 3 or latest_err):
        checked = int(http_tail.get("recent_completed_count") or 0)
        alerts.append(
            {
                "code": "HTTP_ERRORS",
                "severity": "warning",
                "title": "模型请求出现 HTTP 报错",
                "detail": f"最近 {checked} 条已完成请求中存在 {err_cnt} 条 HTTP >= 400"
                + ("（最新请求报错）" if latest_err else "")
                + "。",
            }
        )

    # 5. DEADLINE_NO_GAIN
    deadline_ep = summary.get("deadline_epoch")
    has_gain = bool(summary.get("has_non_baseline_deliverable_gain"))
    if str(summary.get("profile") or "").lower() == "competition" and bool(summary.get("has_public_gain_over_t0")):
        has_gain = True
    if (
        effective_status in {"running", "closeout"}
        and isinstance(deadline_ep, (int, float))
        and (float(deadline_ep) - now) < deadline_warning_seconds
        and not has_gain
    ):
        rem_mins = max(0, int((float(deadline_ep) - now) // 60))
        alerts.append(
            {
                "code": "DEADLINE_NO_GAIN",
                "severity": "warning",
                "title": f"临近截止尚无超基线可交付候选（剩 {rem_mins} 分钟）",
                "detail": "尚无任何通过 delivery_validation 且优于基线的非基线候选。",
            }
        )

    # 6. ALL_TASKS_BLOCKED
    nb_total = int(summary.get("non_baseline_tasks") or 0)
    nb_counts = summary.get("non_baseline_task_counts") or summary.get("task_counts") or {}
    if (
        effective_status == "running"
        and phase == "research"
        and nb_total >= 2
        and int(nb_counts.get("running") or 0) == 0
        and int(nb_counts.get("pending") or 0) == 0
        and int(nb_counts.get("evaluating") or 0) == 0
        and int(nb_counts.get("completed") or 0) == 0
        and (int(nb_counts.get("blocked") or 0) + int(nb_counts.get("failed") or 0)) >= nb_total
    ):
        alerts.append(
            {
                "code": "ALL_TASKS_BLOCKED",
                "severity": "warning",
                "title": f"非基线任务全部阻塞/失败（{nb_total} 条）",
                "detail": "处于 research 阶段，当前无 running/pending/completed 非基线任务，全部处于 blocked 或 failed。",
            }
        )

    # 7. MID_PIPELINE_ALERT (Type C / MID latest failed or stuck in kernel_wait > 60m)
    if effective_status in {"running", "closeout"} and bool(summary.get("mid_enabled")):
        in_flight_phase = str(summary.get("mid_in_flight_phase") or "").lower()
        in_flight_upd = summary.get("mid_in_flight_updated_epoch")
        if bool(summary.get("mid_latest_failed")):
            alerts.append(
                {
                    "code": "MID_PIPELINE_ALERT",
                    "severity": "warning",
                    "title": "最新公榜 MID 提交失败",
                    "detail": "最近一条 MID 流水线落入 failed，请进入详情查看阶段回执与错误详情。",
                }
            )
        elif (
            in_flight_phase == "kernel_wait"
            and isinstance(in_flight_upd, (int, float))
            and (now - float(in_flight_upd)) > 3600
        ):
            wait_mins = int((now - float(in_flight_upd)) // 60)
            alerts.append(
                {
                    "code": "MID_PIPELINE_ALERT",
                    "severity": "warning",
                    "title": f"MID Kaggle Kernel 等待超时（已等 {wait_mins} 分钟）",
                    "detail": "MID 处于 kernel_wait 超过 60 分钟，可能存在 Kaggle 排队或运行卡死。",
                }
            )

    # 8. DEADLINE_FINAL_SELECTION_UNCONFIRMED (within 24h of competition deadline without valid receipt)
    fs_alert = _build_deadline_selection_alert(
        summary.get("final_selection"),
        competition=str(summary.get("competition") or ""),
    )
    if fs_alert is not None:
        alerts.append(fs_alert)

    return alerts
