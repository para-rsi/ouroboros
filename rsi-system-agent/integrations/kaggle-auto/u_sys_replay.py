"""Extract historical decision points and render matched P/M replay prompts."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any

if __package__:
    from .u_sys_runtime import _safe_load_json
else:
    from u_sys_runtime import _safe_load_json


_DIRECTOR_TOP_SECTIONS = (
    "## 跨赛经验索引",
    "## 题型专项 Skill",
    "## 历史发现",
    "## 跨赛先例",
    "## 研究档案索引",
    "## Director 外部记忆",
    "## 共享进展板摘要",
    "## 运行态上下文",
    "# Host资源事实",
)


def _find_next_director_section(text: str, start_idx: int, *, stop_prefixes: tuple[str, ...]) -> int:
    pos = len(text)
    for pref in stop_prefixes:
        idx = text.find("\n" + pref, start_idx)
        if idx != -1 and idx < pos:
            pos = idx
    return pos


def _split_prompt_pm_sections(full_prompt: str) -> tuple[str, str, str]:
    """Replace inline P and M bodies with {{P_CONTENT}} / {{M_CONTENT}} placeholders.

    Preserves byte-for-byte round-trip fidelity outside the P/M sections.
    """
    orig_p = ""
    orig_m = ""
    template = full_prompt

    p_hdr = re.search(r"(^|\n)(## 研究方法[^\n]*\n)", template)
    if p_hdr:
        p_body_start = p_hdr.end()
        p_body_end = _find_next_director_section(template, p_body_start, stop_prefixes=_DIRECTOR_TOP_SECTIONS)
        orig_p = template[p_body_start:p_body_end].strip("\n")
        template = template[:p_body_start] + "\n{{P_CONTENT}}\n" + template[p_body_end:]

    m_hdr = re.search(r"(^|\n)(## 跨赛经验索引[^\n]*\n)", template)
    if m_hdr:
        m_body_start = m_hdr.end()
        m_stops = tuple(x for x in _DIRECTOR_TOP_SECTIONS if x != "## 跨赛经验索引")
        m_body_end = _find_next_director_section(template, m_body_start, stop_prefixes=m_stops)
        orig_m = template[m_body_start:m_body_end].strip("\n")
        template = template[:m_body_start] + "\n{{M_CONTENT}}\n" + template[m_body_end:]

    return template, orig_p, orig_m


def _resolve_director_turn_index(run_dir: Path, turn: str | int) -> int:
    native_dir = run_dir / "native"
    dir_root = run_dir / "director"
    if isinstance(turn, int):
        return turn
    s = str(turn).strip()
    if s.isdigit():
        return int(s)
    m = re.fullmatch(r"director-(\d+)", s)
    if m:
        return int(m.group(1))
    # Search by decision id
    if dir_root.is_dir():
        for dpath in sorted(dir_root.glob("director-*/DECISION.json")):
            dec = _safe_load_json(dpath)
            if isinstance(dec, dict) and str(dec.get("id") or "") == s:
                dm = re.fullmatch(r"director-(\d+)", dpath.parent.name)
                if dm:
                    return int(dm.group(1))
    if native_dir.is_dir():
        raise ValueError(f"Could not resolve Director turn {turn!r} in {run_dir}")
    raise FileNotFoundError(f"Missing native/ or director/ directory under {run_dir}")


def extract_decision_case(
    run_root: Path,
    turn: str | int,
    out_dir: Path,
    *,
    case_id: str | None = None,
    focus_question: str = "",
    expected_signal: str = "",
) -> dict[str, Any]:
    """Extract a zero-leakage historical Director decision-point case for P/M A/B replay.

    Reconstructs ONLY information visible to Director at `turn` (stitching session-start
    base P/M/GOAL prefix with prior turns < `turn` when `resume=True`). Separates the
    original decision and post-turn outcomes strictly into `GROUND_TRUTH.json`.
    """
    run_root = Path(run_root).resolve()
    run_dir = run_root / "run" if (run_root / "run").is_dir() else run_root
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    turn_idx = _resolve_director_turn_index(run_dir, turn)
    turn_name = f"director-{turn_idx}"
    native_turn_dir = run_dir / "native" / turn_name
    prompt_path = native_turn_dir / "PROMPT.txt"
    req_path = native_turn_dir / "NATIVE_REQUEST.json"
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Missing frozen turn prompt: {prompt_path}")

    req_doc = _safe_load_json(req_path) or {}
    is_resumed = bool(req_doc.get("resume"))
    turn_prompt = prompt_path.read_text(encoding="utf-8", errors="replace")

    # Find the session-start base turn (latest idx <= turn_idx with resume=False and P/M inline)
    base_idx = turn_idx
    if is_resumed:
        for cand_idx in range(turn_idx - 1, -1, -1):
            c_req = _safe_load_json(run_dir / "native" / f"director-{cand_idx}" / "NATIVE_REQUEST.json") or {}
            c_pt = run_dir / "native" / f"director-{cand_idx}" / "PROMPT.txt"
            if c_pt.is_file() and not c_req.get("resume"):
                base_idx = cand_idx
                break
        else:
            base_idx = 0

    base_prompt_path = run_dir / "native" / f"director-{base_idx}" / "PROMPT.txt"
    base_prompt = base_prompt_path.read_text(encoding="utf-8", errors="replace") if base_prompt_path.is_file() else turn_prompt
    template_base, orig_p, orig_m = _split_prompt_pm_sections(base_prompt)

    if base_idx == turn_idx:
        prompt_template = template_base
        prior_turn_count = 0
    else:
        def _extract_delta_observations(delta_prompt_txt: str) -> list[str]:
            lines: list[str] = []
            j_start = delta_prompt_txt.find("{")
            if j_start == -1:
                return lines
            j_end = delta_prompt_txt.find("\n# Host资源事实", j_start)
            raw_json = delta_prompt_txt[j_start:j_end] if j_end != -1 else delta_prompt_txt[j_start:]
            try:
                obj = json.loads(raw_json)
            except Exception:
                return lines
            if not isinstance(obj, dict):
                return lines
            changed = obj.get("changed_tasks")
            if isinstance(changed, dict):
                for tid, trow in changed.items():
                    if not isinstance(trow, dict):
                        continue
                    tret = trow.get("return") if isinstance(trow.get("return"), dict) else {}
                    status = trow.get("status") or tret.get("status")
                    dv = (tret.get("delivery_validation") or {}).get("valid") if isinstance(tret.get("delivery_validation"), dict) else None
                    ev = (tret.get("evaluation") or {}).get("results") if isinstance(tret.get("evaluation"), dict) else {}
                    conc = re.sub(r"\s+", " ", str(tret.get("conclusion") or trow.get("conclusion") or "")).strip()[:220]
                    lines.append(f"  - task `{tid}`: status=`{status}`, delivery_valid=`{dv}`, eval=`{ev}` | {conc}")
            new_cands = obj.get("new_candidates")
            if isinstance(new_cands, list) and new_cands:
                c_brief = [
                    f"{c.get('id')}(status={c.get('status') or (c.get('return') or {}).get('status')})"
                    for c in new_cands[:6]
                    if isinstance(c, dict)
                ]
                if c_brief:
                    lines.append(f"  - new_candidates: {', '.join(c_brief)}")
            mid_info = obj.get("mid_submissions") or obj.get("mid_updates")
            if isinstance(mid_info, (dict, list)) and mid_info:
                lines.append(f"  - mid_updates: {json.dumps(mid_info, ensure_ascii=False)[:260]}")
            return lines

        prior_lines = [
            "",
            "---",
            f"## 会话历史观测与决策轨迹（仅包含 turn {base_idx}..{turn_idx - 1}，不含当前待决 turn {turn_idx} 及之后任何信息）",
        ]
        prior_turn_count = 0
        for k_idx in range(base_idx, turn_idx):
            if k_idx > base_idx:
                k_pt = run_dir / "native" / f"director-{k_idx}" / "PROMPT.txt"
                if k_pt.is_file():
                    obs_lines = _extract_delta_observations(k_pt.read_text(encoding="utf-8", errors="replace"))
                    if obs_lines:
                        prior_lines.append(f"- `director-{k_idx}` 决策前新增观测:")
                        prior_lines.extend(obs_lines)
            k_dec = _safe_load_json(run_dir / "director" / f"director-{k_idx}" / "DECISION.json")
            if not isinstance(k_dec, dict):
                continue
            prior_turn_count += 1
            k_tasks = [
                f"{t.get('id')}(fam={t.get('family')}, deanchor={t.get('deanchor')})"
                for t in (k_dec.get("tasks") or [])
                if isinstance(t, dict)
            ]
            k_stops = k_dec.get("task_ids") or []
            k_reason = re.sub(r"\s+", " ", str(k_dec.get("reason") or "")).strip()[:240]
            prior_lines.append(
                f"- `director-{k_idx}` 决策 (rev={k_dec.get('based_on_revision')}, id=`{k_dec.get('id')}`, "
                f"action=`{k_dec.get('action')}`): tasks={k_tasks or k_stops} | reason: {k_reason}"
            )
            notes_delta = [str(x).strip() for x in (k_dec.get("notes_delta") or []) if str(x).strip()]
            if notes_delta:
                prior_lines.append(f"  - notes_delta: {' ; '.join(notes_delta)[:260]}")
        prior_lines.extend([
            "",
            "---",
            f"## 当前待决时刻现场快照 (`{turn_name}`)",
            turn_prompt,
        ])
        prompt_template = template_base + "\n" + "\n".join(prior_lines) + "\n"

    orig_decision = _safe_load_json(run_dir / "director" / turn_name / "DECISION.json") or {}
    cfg = _safe_load_json(run_root / "run-meta" / "CONFIG.json") or _safe_load_json(run_dir / "CONFIG.json") or {}
    state = _safe_load_json(run_dir / "STATE.json") or {}
    result_doc = _safe_load_json(run_dir / "RESULT.json") or {}

    # Collect ground-truth post-turn outcomes (STRICTLY written only to GROUND_TRUTH.json!)
    orig_dispatched_ids = [
        str(t.get("id")) for t in (orig_decision.get("tasks") or []) if isinstance(t, dict) and t.get("id")
    ]
    subsequent_outcomes: list[dict[str, Any]] = []
    tasks_map = state.get("tasks") if isinstance(state.get("tasks"), dict) else {}
    for tid in orig_dispatched_ids:
        trow = tasks_map.get(tid) if isinstance(tasks_map.get(tid), dict) else {}
        tret = trow.get("return") if isinstance(trow.get("return"), dict) else {}
        ev_res = (tret.get("evaluation") or {}).get("results") if isinstance(tret.get("evaluation"), dict) else {}
        dv = tret.get("delivery_validation") if isinstance(tret.get("delivery_validation"), dict) else {}
        subsequent_outcomes.append({
            "task_id": tid,
            "final_status": trow.get("status") or tret.get("status"),
            "delivery_valid": dv.get("valid"),
            "evaluation_results": ev_res if isinstance(ev_res, dict) else {},
            "conclusion": str(tret.get("conclusion") or "")[:400],
        })

    # Zero-leakage verification: current turn & subsequent turn decision ids must not appear in prompt_template
    orig_dec_id = str(orig_decision.get("id") or "")
    next_dec = _safe_load_json(run_dir / "director" / f"director-{turn_idx + 1}" / "DECISION.json") or {}
    next_dec_id = str(next_dec.get("id") or "")
    leaked_tokens: list[str] = []
    if orig_dec_id and orig_dec_id in prompt_template:
        leaked_tokens.append(f"orig_decision_id:{orig_dec_id}")
    if next_dec_id and next_dec_id in prompt_template:
        leaked_tokens.append(f"next_decision_id:{next_dec_id}")

    cid = case_id or f"{run_root.name}__{turn_name}"
    comp = str(cfg.get("competition") or (cfg.get("mid_submissions") or {}).get("competition") or run_root.name)
    case_meta = {
        "schema_version": 1,
        "case_id": cid,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run_root": str(run_root),
        "run_name": run_root.name,
        "competition": comp,
        "turn": turn_name,
        "turn_index": turn_idx,
        "base_turn": f"director-{base_idx}",
        "session_resumed": is_resumed,
        "prior_turns_included": prior_turn_count,
        "based_on_revision": orig_decision.get("based_on_revision"),
        "has_p_slot": "{{P_CONTENT}}" in prompt_template,
        "has_m_slot": "{{M_CONTENT}}" in prompt_template,
        "orig_p_sha256": hashlib.sha256(orig_p.encode("utf-8")).hexdigest() if orig_p else None,
        "orig_m_sha256": hashlib.sha256(orig_m.encode("utf-8")).hexdigest() if orig_m else None,
        "prompt_template_chars": len(prompt_template),
        "focus_question": focus_question,
        "expected_signal": expected_signal,
        "leakage_check": {"clean": len(leaked_tokens) == 0, "leaked_tokens": leaked_tokens},
    }
    ground_truth = {
        "schema_version": 1,
        "case_id": cid,
        "warning": "BLIND EVALUATION FILE ONLY — NEVER PASS TO REPLAYED MODEL",
        "focus_question": focus_question,
        "expected_signal": expected_signal,
        "original_decision": orig_decision,
        "subsequent_outcomes": subsequent_outcomes,
        "run_final_status": result_doc.get("status") or state.get("status"),
        "run_final_selection": result_doc.get("selection") or state.get("selection"),
    }

    (out_dir / "CASE.json").write_text(json.dumps(case_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "PROMPT_TEMPLATE.md").write_text(prompt_template, encoding="utf-8")
    (out_dir / "ORIGINAL_P.md").write_text(orig_p + ("\n" if orig_p and not orig_p.endswith("\n") else ""), encoding="utf-8")
    (out_dir / "ORIGINAL_M.md").write_text(orig_m + ("\n" if orig_m and not orig_m.endswith("\n") else ""), encoding="utf-8")
    (out_dir / "GROUND_TRUTH.json").write_text(json.dumps(ground_truth, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return case_meta


def _load_pm_text(path: Path | None, default_text: str) -> str:
    if path is None:
        return default_text
    p = Path(path).resolve()
    if p.is_dir():
        for cand in ("SKILL.md", "INDEX.md"):
            if (p / cand).is_file():
                return (p / cand).read_text(encoding="utf-8", errors="replace").strip("\n")
        mds = sorted(p.glob("*.md"))
        if mds:
            return "\n\n".join(m.read_text(encoding="utf-8", errors="replace").strip("\n") for m in mds)
        raise FileNotFoundError(f"No markdown files found in P/M directory: {p}")
    return p.read_text(encoding="utf-8", errors="replace").strip("\n")


def compare_replay_decisions(
    base_dec: dict[str, Any],
    cand_dec: dict[str, Any],
    ground_truth: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic structural comparison of Base vs Candidate Director decisions on the same frozen case."""
    def _summarize(dec: dict[str, Any]) -> dict[str, Any]:
        tasks = [t for t in (dec.get("tasks") or []) if isinstance(t, dict)]
        fams = sorted({str(t.get("family") or "") for t in tasks if t.get("family")})
        return {
            "id": dec.get("id"),
            "action": dec.get("action"),
            "based_on_revision": dec.get("based_on_revision"),
            "reason": str(dec.get("reason") or ""),
            "task_ids": [str(t.get("id") or "") for t in tasks],
            "families": fams,
            "has_deanchor": any(bool(t.get("deanchor")) for t in tasks),
            "stop_task_ids": list(dec.get("task_ids") or []),
            "has_mid_submit": bool(dec.get("mid_submit")),
            "mid_submit": dec.get("mid_submit"),
            "research_request_count": len(dec.get("research_requests") or []),
            "research_questions": [
                str(r.get("question") or "") for r in (dec.get("research_requests") or []) if isinstance(r, dict)
            ],
            "hypotheses": [
                {"id": t.get("id"), "family": t.get("family"), "deanchor": bool(t.get("deanchor")), "hypothesis": str(t.get("hypothesis") or "")}
                for t in tasks
            ],
        }

    b = _summarize(base_dec or {})
    c = _summarize(cand_dec or {})
    b_fams, c_fams = set(b["families"]), set(c["families"])
    action_changed = b["action"] != c["action"]
    families_changed = b_fams != c_fams
    deanchor_changed = b["has_deanchor"] != c["has_deanchor"]
    mid_changed = b["has_mid_submit"] != c["has_mid_submit"] or (b["mid_submit"] != c["mid_submit"])
    stop_changed = set(b["stop_task_ids"]) != set(c["stop_task_ids"])
    research_changed = b["research_questions"] != c["research_questions"]
    behavioral_changed = any((action_changed, families_changed, deanchor_changed, mid_changed, stop_changed, research_changed))
    return {
        "behavioral_changed": behavioral_changed,
        "action_changed": action_changed,
        "families_added": sorted(c_fams - b_fams),
        "families_removed": sorted(b_fams - c_fams),
        "deanchor_changed": deanchor_changed,
        "mid_submit_changed": mid_changed,
        "stop_targets_changed": stop_changed,
        "research_requests_changed": research_changed,
        "base": b,
        "candidate": c,
        "ground_truth_outcomes": (ground_truth or {}).get("subsequent_outcomes", []),
    }


def replay_decision_case(
    case_dir: Path,
    out_dir: Path,
    *,
    base_p: Path | None = None,
    base_m: Path | None = None,
    cand_p: Path | None = None,
    cand_m: Path | None = None,
    base_decision_path: Path | None = None,
    cand_decision_path: Path | None = None,
) -> dict[str, Any]:
    """Render matched zero-leakage A/B replay prompts for Base vs Candidate P/M and optionally diff decisions."""
    case_dir = Path(case_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = _safe_load_json(case_dir / "CASE.json")
    if not isinstance(meta, dict):
        raise FileNotFoundError(f"Missing CASE.json in {case_dir}")
    template = (case_dir / "PROMPT_TEMPLATE.md").read_text(encoding="utf-8")
    orig_p = (case_dir / "ORIGINAL_P.md").read_text(encoding="utf-8").strip("\n") if (case_dir / "ORIGINAL_P.md").is_file() else ""
    orig_m = (case_dir / "ORIGINAL_M.md").read_text(encoding="utf-8").strip("\n") if (case_dir / "ORIGINAL_M.md").is_file() else ""
    gt = _safe_load_json(case_dir / "GROUND_TRUTH.json") or {}

    bp_txt = _load_pm_text(base_p, orig_p)
    bm_txt = _load_pm_text(base_m, orig_m)
    cp_txt = _load_pm_text(cand_p, bp_txt)
    cm_txt = _load_pm_text(cand_m, bm_txt)

    def _render(p_txt: str, m_txt: str) -> str:
        out = template
        if "{{P_CONTENT}}" in out:
            out = out.replace("{{P_CONTENT}}", p_txt, 1)
        if "{{M_CONTENT}}" in out:
            out = out.replace("{{M_CONTENT}}", m_txt, 1)
        return out

    base_prompt = _render(bp_txt, bm_txt)
    cand_prompt = _render(cp_txt, cm_txt)

    # Verify strict A/B skeleton parity & zero leakage
    skeleton_base, _, _ = _split_prompt_pm_sections(base_prompt)
    skeleton_cand, _, _ = _split_prompt_pm_sections(cand_prompt)
    skeleton_identical = hashlib.sha256(skeleton_base.encode("utf-8")).hexdigest() == hashlib.sha256(skeleton_cand.encode("utf-8")).hexdigest()
    orig_dec_id = str((gt.get("original_decision") or {}).get("id") or "")
    leaks = []
    for label, txt in (("base", base_prompt), ("cand", cand_prompt)):
        if "{{P_CONTENT}}" in txt or "{{M_CONTENT}}" in txt:
            leaks.append(f"{label}:unexpanded_slot")
        if orig_dec_id and orig_dec_id in txt:
            leaks.append(f"{label}:orig_decision_id_leaked")

    (out_dir / "BASE_PROMPT.md").write_text(base_prompt, encoding="utf-8")
    (out_dir / "CAND_PROMPT.md").write_text(cand_prompt, encoding="utf-8")

    spec = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "case_id": meta["case_id"],
        "case_dir": str(case_dir),
        "focus_question": meta.get("focus_question") or "",
        "expected_signal": meta.get("expected_signal") or "",
        "skeleton_identical": skeleton_identical,
        "leakage_free": len(leaks) == 0,
        "leaks": leaks,
        "p_changed": hashlib.sha256(bp_txt.encode("utf-8")).hexdigest() != hashlib.sha256(cp_txt.encode("utf-8")).hexdigest(),
        "m_changed": hashlib.sha256(bm_txt.encode("utf-8")).hexdigest() != hashlib.sha256(cm_txt.encode("utf-8")).hexdigest(),
        "base_prompt_bytes": len(base_prompt.encode("utf-8")),
        "cand_prompt_bytes": len(cand_prompt.encode("utf-8")),
        "base_prompt_path": str(out_dir / "BASE_PROMPT.md"),
        "cand_prompt_path": str(out_dir / "CAND_PROMPT.md"),
    }

    comparison = None
    if cand_decision_path is not None:
        cand_dec = _safe_load_json(Path(cand_decision_path))
        if not isinstance(cand_dec, dict):
            raise ValueError(f"Invalid candidate decision JSON: {cand_decision_path}")
        if base_decision_path is not None:
            base_dec = _safe_load_json(Path(base_decision_path))
            if not isinstance(base_dec, dict):
                raise ValueError(f"Invalid base decision JSON: {base_decision_path}")
        else:
            base_dec = gt.get("original_decision") if isinstance(gt.get("original_decision"), dict) else {}
        comparison = compare_replay_decisions(base_dec, cand_dec, gt)
        spec["comparison"] = comparison
        (out_dir / "REPLAY_COMPARISON.json").write_text(
            json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        md_lines = [
            f"# Decision-Point Replay Comparison: `{meta['case_id']}`",
            f"- Competition: `{meta.get('competition')}` | Turn: `{meta.get('turn')}` (rev={meta.get('based_on_revision')})",
            f"- Focus question: {meta.get('focus_question') or '-'}",
            f"- Expected signal: {meta.get('expected_signal') or '-'}",
            f"- A/B Parity: `skeleton_identical={skeleton_identical}` | `leakage_free={len(leaks) == 0}` | `behavioral_changed={comparison['behavioral_changed']}`",
            "",
            "| Dimension | Base Decision | Candidate Decision | Changed? |",
            "| :--- | :--- | :--- | :---: |",
            f"| Action | `{comparison['base']['action']}` | `{comparison['candidate']['action']}` | `{'YES' if comparison['action_changed'] else 'no'}` |",
            f"| Dispatched Families | `{comparison['base']['families']}` | `{comparison['candidate']['families']}` | `{'YES' if (comparison['families_added'] or comparison['families_removed']) else 'no'}` |",
            f"| Deanchor | `{comparison['base']['has_deanchor']}` | `{comparison['candidate']['has_deanchor']}` | `{'YES' if comparison['deanchor_changed'] else 'no'}` |",
            f"| MID Submit | `{comparison['base']['has_mid_submit']}` | `{comparison['candidate']['has_mid_submit']}` | `{'YES' if comparison['mid_submit_changed'] else 'no'}` |",
            f"| Research Requests | `{comparison['base']['research_request_count']}` | `{comparison['candidate']['research_request_count']}` | `{'YES' if comparison['research_requests_changed'] else 'no'}` |",
            "",
            "## Base Reason",
            comparison["base"]["reason"] or "_(empty)_",
            "",
            "## Candidate Reason",
            comparison["candidate"]["reason"] or "_(empty)_",
            "",
            "## Ground-Truth Subsequent Outcomes (Historical Run)",
        ]
        for oc in comparison["ground_truth_outcomes"]:
            md_lines.append(f"- `{oc['task_id']}` -> status=`{oc['final_status']}`, delivery_valid=`{oc['delivery_valid']}` | {oc['conclusion'][:200]}")
        (out_dir / "REPLAY_COMPARISON.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    (out_dir / "REPLAY_SPEC.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return spec
