"""Scheme A objective technical memory synthesizer (deterministic & LLM modes)."""
from __future__ import annotations
from dataclasses import dataclass, field
from http import client as http_client
import ipaddress, json, math, os, re, socket, subprocess, time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from urllib import error as urllib_error, parse as urllib_parse, request as urllib_request
from . import common as _c, note_bundle as _nb, redactor as _red, schemas as _sch

TECH_MEMORY_SCHEMA_VERSION, DEFAULT_LLM_TIMEOUT_SEC, MAX_LLM_RESPONSE_BYTES = "stage-b-tech-memory-v1", 180.0, 512 * 1024
DEFAULT_LLM_API_KEY_ENVS = ("TRAJECTORY_OPS_LLM_API_KEY", "KAGGLE_PHANROUTER_API_KEY", "OPENAI_API_KEY")
_LLM_SYS = "Return strict JSON with keys mechanism_changes, falsified_dead_ends, unverified_hypotheses; facts only."

def resolve_llm_runtime_config(*, llm_endpoint: str | None = None, llm_model: str | None = None, llm_timeout_sec: float | None = None, default_timeout_sec: float = DEFAULT_LLM_TIMEOUT_SEC, env: Mapping[str, str] | None = None) -> tuple[str | None, str | None, float]:
    em = os.environ if env is None else env
    ep, md = (llm_endpoint or "").strip() or em.get("TRAJECTORY_OPS_LLM_ENDPOINT", "").strip() or None, (llm_model or "").strip() or em.get("TRAJECTORY_OPS_LLM_MODEL", "").strip() or None
    try: to = float(llm_timeout_sec if llm_timeout_sec is not None else (em.get("TRAJECTORY_OPS_LLM_TIMEOUT_SEC", "").strip() or default_timeout_sec))
    except ValueError: to = float(default_timeout_sec)
    return ep, md, to if math.isfinite(to) and to > 0 else float(default_timeout_sec)

@dataclass
class SynthesizerRawResult:
    mechanism_changes: list[dict[str, Any]] = field(default_factory=list)
    falsified_dead_ends: list[dict[str, Any]] = field(default_factory=list)
    unverified_hypotheses: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)
    failed: bool = False
    failure_reason_code: str | None = None
    backend_mode: str = "deterministic"

class SynthesizerBackend:
    mode_name: str = "deterministic"
    def synthesize(self, inputs: _nb.RedactedNoteInputs) -> SynthesizerRawResult:
        raise TypeError(f"{type(self).__name__} must implement synthesize")

def _clean_deterministic_prose(text: str, *, max_len: int = 240) -> str:
    return re.sub(r"\s+", " ", re.sub(r"`([^`]*)`|\[([^\]]+)\]\([^)]+\)|\*{1,2}([^*]+)\*{1,2}", lambda m: next(g for g in m.groups() if g is not None), str(text or ""))).strip(" -*•\t\r\n")[:max_len].rstrip()
def _is_internal_url(url: str) -> bool:
    try:
        host = (urllib_parse.urlparse(url).hostname or "").strip().lower()
        return bool(host) and (host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal")) or ((ip := ipaddress.ip_address(host)).is_private or ip.is_loopback or ip.is_link_local))
    except ValueError: return False
def _extract_json_obj(raw_out: str) -> dict[str, Any] | None:
    text = re.sub(r"(?is)<think>.*?</think>", "", str(raw_out or "")).strip()
    for c in ([text] if text else []) + [m.group(1).strip() for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S | re.I)] + ([text[i : j + 1].strip()] if (i := text.find("{")) != -1 and (j := text.rfind("}")) > i else []):
        try:
            if isinstance(obj := _c.strict_json_loads(c), dict): return obj
        except ValueError: continue
    return None
def _protected_ids(inputs: _nb.RedactedNoteInputs) -> set[str]:
    return set(inputs.protected_winner_ids) | ({inputs.t0_id} if inputs.t0_id else set()) | {eid for eid, row in inputs.eval_rows_by_id.items() if row.get("state") == "scored" and row.get("score_finite") and inputs.t0_dev_score is not None and isinstance(sc := row.get("dev_score"), (int, float)) and not isinstance(sc, bool) and (sc - inputs.t0_dev_score) * inputs.direction >= 0}

def _load_prior_handoff_items(prior_dirs: Iterable[Path], *, lane: str | None = None, expected_lane: str | None = None, allowed_prior_roots: tuple[Path, ...], context: _red.ChainRedactionContext, diagnostics: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    from . import post_run_ledger as _prl
    eff_lane, dead_ends, unverified, loaded = lane or expected_lane or context.lane, [], [], []
    sa, sb = _red.RuleStructuredScanner(deny_list=context.deny_list), _red.IndependentByteEntropyScanner()
    for pdir in prior_dirs:
        ok_b, err_b = _nb._validate_prior_dir_boundary(p := Path(pdir), lane=eff_lane, allowed_prior_roots=allowed_prior_roots)
        if not ok_b:
            diagnostics.extend([err_b] if err_b else [])
            continue
        try:
            with _prl.readonly_shared_lock(_c.publish_lock_path(p)):
                ps, gen = _prl.read_publish_state(p), _prl.resolve_u_local_generation(p, allow_legacy_flat=True)
                if ps.get("revoked") or not gen["ok"] or gen["payload_dir"] is None or not (tm_p := Path(gen["payload_dir"]) / "TECH_MEMORY.json").is_file() or not (rep_p := Path(gen["payload_dir"]) / "U_REPORT.json").is_file():
                    continue
                for f in (tm_p, rep_p):
                    _c.validate_no_symlink_ancestors(f)
                    _c.assert_confined_to(f, p, allow_missing_leaf=False)
                rep, tm = _c.read_json_object(rep_p), _c.read_json_object(tm_p)
                if rep.get("lane") != eff_lane or tm.get("lane") != eff_lane or tm.get("run_id") != rep.get("run_id"):
                    diagnostics.append("prior_u_local_identity_mismatch")
                    continue
                loaded.append(str(rep.get("run_id") or p.name))
                for key, flds, dst, is_uh in (("falsified_dead_ends", ("hypothesis_tried", "objective_failure_reason", "reopen_condition"), dead_ends, False), ("unverified_hypotheses", ("hypothesis", "applicable_conditions", "unverified_reason"), unverified, True)):
                    dst.extend({**row, "carried_forward": True} for row in (tm.get(key) or []) if isinstance(row, dict) and not sa.scan_record(row) and not sb.scan_record(row) and (not is_uh or not _sch.validate_unverified_hypothesis(row)) and not (_nb._contains_g5_strategy(txt := " ".join(str(row.get(k) or "") for k in flds)) or _nb._contains_marker_injection(txt) or _nb._UNIT_NUM_RE.search(txt)))
        except (OSError, ValueError):
            diagnostics.append("prior_u_local_read_error")
    return dead_ends, unverified, loaded

class DeterministicNoteSynthesizer(SynthesizerBackend):
    mode_name = "deterministic"
    def synthesize(self, inputs: _nb.RedactedNoteInputs) -> SynthesizerRawResult:
        prot = _protected_ids(inputs)
        mechs = [{"entry_id": f"mc-{_nb._short_hash(f'{inputs.run_id}|{i}|{d.candidate_ref}|{d.safe_filename}')}", "candidate_ref": d.candidate_ref, "summary_objective": _clean_deterministic_prose(f"Modified {', '.join(d.touched_modules[:8]) or d.safe_filename}"), "touched_modules": list(d.touched_modules[:8]), "reproduction_hint": f"Inspect {d.safe_filename}", "note_anchor": f"diff:{d.safe_filename}", "provenance_run_id": inputs.run_id, "metric_claims": []} for i, d in enumerate(inputs.diffs[:24]) if d.g2_passed]
        des = [{"dead_end_id": _nb._normalize_dead_end_id(hyp := f"Candidate {eid} tested under ruler {inputs.current_ruler_id}", rsn := _clean_deterministic_prose(str(fc.get("falsified_hypothesis_code") or "host_falsified")), evr := str(fc.get("ev_ref") or f"ev:eval/{eid}")), "hypothesis_tried": hyp, "objective_failure_reason": rsn, "reopen_condition": "Only if ruler or data regime changes", "evidence_ref": evr, "provenance_run_id": inputs.run_id, "carried_forward": False} for fc in inputs.falsified_certs[:32] if (eid := str(fc.get("entity_id") or "")) and eid not in prot]
        return SynthesizerRawResult(mechs[:24], des[:32], list(inputs.host_unverified_hypotheses[:32]))

class _NoRedirect(urllib_request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        raise urllib_error.HTTPError(req.full_url, code, "Redirects blocked", headers, fp)

class LLMNoteSynthesizer(SynthesizerBackend):
    mode_name = "llm"
    def __init__(self, *, endpoint_url: str | None = None, model: str | None = None, api_key_env: str | None = None, command_hook: list[str] | None = None, timeout_sec: float = DEFAULT_LLM_TIMEOUT_SEC, max_response_bytes: int = MAX_LLM_RESPONSE_BYTES) -> None:
        self.endpoint_url, self.model, self.api_key_env = endpoint_url, model or "gpt-4o-mini", api_key_env
        self.command_hook, self.timeout_sec, self.max_response_bytes = (list(command_hook) if command_hook else None), max(0.5, float(timeout_sec)), max(1024, int(max_response_bytes))
    def _call(self, payload: dict[str, Any]) -> tuple[str | None, str | None]:
        if self.command_hook:
            try:
                proc = subprocess.Popen(self.command_hook, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                out, _ = proc.communicate(json.dumps({"system": _LLM_SYS, "input": payload}, ensure_ascii=False).encode(), timeout=self.timeout_sec)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                return None, "llm_timeout_fallback_deterministic"
            except OSError: return None, "llm_endpoint_unavailable_fallback_deterministic"
            return (None, "llm_hook_nonzero_fallback_deterministic") if proc.returncode != 0 else ((None, "llm_response_oversize_fallback_deterministic") if len(out) > self.max_response_bytes else (out.decode("utf-8", errors="replace"), None))
        if not self.endpoint_url: return None, "llm_endpoint_unconfigured_fallback_deterministic"
        u = self.endpoint_url.rstrip("/")
        url = u if u.endswith("/chat/completions") else f"{u}/chat/completions"
        key = next((os.environ.get(n, "").strip() for n in ((self.api_key_env,) if self.api_key_env else DEFAULT_LLM_API_KEY_ENVS) if os.environ.get(n, "").strip()), "")
        body = json.dumps({"model": self.model, "temperature": 0, "messages": [{"role": "system", "content": _LLM_SYS}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]}, ensure_ascii=False).encode()
        opener, dl, buf = urllib_request.build_opener(_NoRedirect(), *([urllib_request.ProxyHandler({})] if _is_internal_url(url) else [])), time.monotonic() + self.timeout_sec, bytearray()
        try:
            with opener.open(urllib_request.Request(url, data=body, headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}, method="POST"), timeout=self.timeout_sec) as resp:
                while chunk := resp.read(16384):
                    if time.monotonic() > dl: return None, "llm_timeout_fallback_deterministic"
                    buf.extend(chunk)
                    if len(buf) > self.max_response_bytes: return None, "llm_response_oversize_fallback_deterministic"
        except (TimeoutError, socket.timeout): return None, "llm_timeout_fallback_deterministic"
        except (urllib_error.URLError, http_client.HTTPException, OSError): return None, "llm_endpoint_unavailable_fallback_deterministic"
        raw = buf.decode("utf-8", errors="replace")
        try:
            if isinstance(env := _c.strict_json_loads(raw), dict) and isinstance(env.get("choices"), list) and env["choices"] and isinstance(c := (env["choices"][0].get("message") or {}).get("content"), str): return c, None
        except ValueError: pass
        return raw, None
    def synthesize(self, inputs: _nb.RedactedNoteInputs) -> SynthesizerRawResult:
        raw_t, err = self._call({"run_id": inputs.run_id, "lane": inputs.lane, "task": inputs.task, "current_ruler_id": inputs.current_ruler_id, "notes_redacted_excerpt": (inputs.notes_redacted_text or "")[:16000], "falsified_redacted_excerpt": (inputs.falsified_redacted_text or "")[:12000], "diffs_index": [{"safe_filename": d.safe_filename, "candidate_ref": d.candidate_ref, "touched_modules": d.touched_modules} for d in inputs.diffs[:20] if d.g2_passed]})
        if err or not raw_t or not isinstance(obj := _extract_json_obj(raw_t), dict):
            return SynthesizerRawResult(failed=True, failure_reason_code=err or ("llm_empty_output_fallback_deterministic" if not raw_t else "llm_invalid_json_fallback_deterministic"), backend_mode="llm")
        return SynthesizerRawResult([x for x in (obj.get("mechanism_changes") or []) if isinstance(x, dict)], [x for x in (obj.get("falsified_dead_ends") or []) if isinstance(x, dict)], [x for x in (obj.get("unverified_hypotheses") or []) if isinstance(x, dict)], backend_mode="llm")

def synthesize_tech_memory(*, run_id: str, lane: str, task: str, run_path: Path, current_ruler_id: str, eval_rows_by_id: dict[str, dict[str, Any]], falsified_certs: list[dict[str, Any]], proposal_verifier: Callable[[int, dict[str, Any]], tuple[dict[str, Any] | None, dict[str, Any] | None]], g5_number_checker: Callable[[str, Iterable[str]], list[str]], mode: str = "deterministic", backend: SynthesizerBackend | None = None, llm_endpoint: str | None = None, llm_model: str | None = None, llm_command_hook: list[str] | None = None, llm_timeout_sec: float = DEFAULT_LLM_TIMEOUT_SEC, llm_max_response_bytes: int = MAX_LLM_RESPONSE_BYTES, prior_u_local_dirs: Iterable[Path] = (), allowed_prior_roots: tuple[Path, ...] = (), deny_list_path: Path | None = None, deny_list: _red.LaneDenyList | None = None, agent_context: _red.ChainRedactionContext | None = None, host_unverified_hypotheses: Iterable[dict[str, Any]] = (), t0_id: str | None = None, t0_dev_score: float | None = None, direction: int = 1, protected_winner_ids: Iterable[str] = ()) -> dict[str, Any]:
    if mode not in _nb.VALID_TECH_MEMORY_MODES: raise ValueError(f"Unsupported tech_memory_mode: {mode!r}")
    ctx = agent_context or _red.ChainRedactionContext(lane=lane, lane_salt=f"scheme-a-notes-{lane}-v1", chain_root=f"notes-{run_id}", deny_list_path=deny_list_path, deny_list=deny_list)
    if mode == "off": return {"enabled": False, "mode_requested": "off", "mode_effective": "off", "fallback_used": False, "fallback_reason_code": None, "tech_memory_doc": None, "redacted_inputs": None, "context": ctx, "accepted_metric_certs": []}
    inputs = _nb.prepare_redacted_note_inputs(run_id=run_id, lane=lane, task=task, run_path=run_path, current_ruler_id=current_ruler_id, eval_rows_by_id=eval_rows_by_id, falsified_certs=falsified_certs, context=ctx, prior_u_local_dirs=prior_u_local_dirs, allowed_prior_roots=allowed_prior_roots, host_unverified_hypotheses=host_unverified_hypotheses, t0_id=t0_id, t0_dev_score=t0_dev_score, direction=direction, protected_winner_ids=protected_winner_ids, load_prior_tech_memory=(mode != "agent"), prior_handoff_loader=_load_prior_handoff_items if mode != "agent" else None)
    if mode == "agent": return {"enabled": True, "mode_requested": mode, "mode_effective": mode, "fallback_used": False, "fallback_reason_code": None, "tech_memory_doc": None, "redacted_inputs": inputs, "context": ctx, "accepted_metric_certs": []}
    det = DeterministicNoteSynthesizer()
    active = backend or (LLMNoteSynthesizer(endpoint_url=llm_endpoint, model=llm_model, command_hook=llm_command_hook, timeout_sec=llm_timeout_sec, max_response_bytes=llm_max_response_bytes) if mode == "llm" else det)
    fb, fb_code, eff = False, None, active.mode_name
    try: raw = active.synthesize(inputs)
    except Exception: raw = SynthesizerRawResult(failed=True, failure_reason_code="synthesizer_exception_fallback_deterministic")
    if raw.failed and active is not det:
        fb, fb_code, eff, raw = True, raw.failure_reason_code or "llm_fallback_deterministic", "deterministic", det.synthesize(inputs)
    prot_ids, sa, sb = _protected_ids(inputs), _red.RuleStructuredScanner(deny_list=ctx.deny_list), _red.IndependentByteEntropyScanner()
    ok_t = lambda t, aids=(): bool(t) and not (_nb._contains_g5_strategy(t) or _nb._contains_marker_injection(t) or _nb._UNIT_NUM_RE.search(t) or g5_number_checker(t, aids) or sa.scan_record(t) or sb.scan_record(t))
    mechs, des, uhs, certs, pi, seen_de, seen_uh = [], [], [], [], 0, set(), set()
    for mc in raw.mechanism_changes[:24]:
        summ, hint, cref = str(mc.get("summary_objective") or "").strip(), str(mc.get("reproduction_hint") or "").strip(), str(mc.get("candidate_ref") or "unmapped_diff")
        if ok_t(summ, (cref, run_id)) and ok_t(hint, (cref, run_id)):
            vclaims = [c for prop in (mc.get("metric_claims") or []) if isinstance(prop, dict) and (c := proposal_verifier((pi := pi + 1), prop)[0]) is not None]
            certs.extend(vclaims)
            anc = str(mc.get("note_anchor") or "diff:unknown")
            mechs.append({"entry_id": str(mc.get("entry_id") or f"mc-{_nb._short_hash(f'{run_id}|{cref}|{summ}')}"), "candidate_ref": cref, "summary_objective": summ, "touched_modules": [m for m in (mc.get("touched_modules") or []) if isinstance(m, str) and _nb._SAFE_REL_MODULE_RE.match(m)][:8], "reproduction_hint": hint, "note_anchor": anc if _nb._SAFE_ANCHOR_RE.match(anc) else "diff:unknown", "provenance_run_id": run_id, "metric_claims": vclaims})
    for de in [*inputs.prior_dead_ends, *raw.falsified_dead_ends]:
        if len(des) < 32 and isinstance(de, dict):
            hyp, rsn, reop, evr = (str(de.get(k) or "").strip() for k in ("hypothesis_tried", "objective_failure_reason", "reopen_condition", "evidence_ref"))
            did = str(de.get("dead_end_id") or _nb._normalize_dead_end_id(hyp, rsn, evr))
            if did not in seen_de and _nb._SAFE_EV_REF_RE.match(evr) and not (evr.startswith("ev:eval/") and evr[8:] in prot_ids) and all(ok_t(x, (evr, run_id)) for x in (hyp, rsn, reop)):
                seen_de.add(did)
                des.append({"dead_end_id": did, "hypothesis_tried": hyp, "objective_failure_reason": rsn, "reopen_condition": reop, "evidence_ref": evr, "provenance_run_id": str(de.get("provenance_run_id") or run_id), "carried_forward": bool(de.get("carried_forward", False))})
    for uh in [*inputs.prior_unverified_hypotheses, *inputs.host_unverified_hypotheses, *raw.unverified_hypotheses]:
        if len(uhs) < 32 and isinstance(uh, dict):
            hyp, cond, rsn, evr = str(uh.get("hypothesis") or "").strip(), str(uh.get("applicable_conditions") or "unspecified").strip(), str(uh.get("unverified_reason") or "not_yet_evaluated").strip(), str(uh.get("evidence_ref") or "ev:notes/l1").strip()
            item = {"hypothesis_id": (hid := str(uh.get("hypothesis_id") or _nb._normalize_unverified_hypothesis_id(hyp, cond, evr))), "hypothesis": hyp, "applicable_conditions": cond, "unverified_reason": rsn, "status": str(uh.get("status") or "pending_test"), "evidence_ref": evr, "provenance_run_id": str(uh.get("provenance_run_id") or run_id), "carried_forward": bool(uh.get("carried_forward", False))}
            if hid not in seen_uh and _nb._SAFE_EV_REF_RE.match(evr) and all(ok_t(x, (evr, run_id)) for x in (hyp, cond, rsn)) and not _sch.validate_unverified_hypothesis(item):
                seen_uh.add(hid)
                uhs.append(item)
    doc: dict[str, Any] = {"schema_version": TECH_MEMORY_SCHEMA_VERSION, "run_id": run_id, "lane": lane, "task": task, "current_ruler_id": current_ruler_id, "mode_requested": mode, "mode_effective": eff, "fallback_used": fb, "fallback_reason_code": fb_code, "mechanism_changes": mechs, "falsified_dead_ends": des, "unverified_hypotheses": uhs, "mechanism_change_count": len(mechs), "falsified_dead_end_count": len(des), "carried_forward_dead_end_count": sum(1 for d in des if d.get("carried_forward")), "unverified_hypothesis_count": len(uhs), "carried_forward_unverified_count": sum(1 for u in uhs if u.get("carried_forward")), "diagnostics": sorted(set(inputs.diagnostics + list(raw.diagnostics)))}
    ah, bh = sa.scan_record(doc, root_location="tech_memory[0]"), sb.scan_record(doc, root_location="tech_memory[0]")
    if ah or bh:
        doc.update(mechanism_changes=[], falsified_dead_ends=[], unverified_hypotheses=[], mechanism_change_count=0, falsified_dead_end_count=0, carried_forward_dead_end_count=0, unverified_hypothesis_count=0, carried_forward_unverified_count=0, fallback_used=True, fallback_reason_code="tech_memory_doc_g2_quarantined", mode_effective="fallback_deterministic_or_host_only")
        certs, ah, bh = [], sa.scan_record(doc, root_location="tech_memory[0]"), sb.scan_record(doc, root_location="tech_memory[0]")
    doc["g2_dual_scan"] = {"scanner_a_hits": len(ah), "scanner_b_hits": len(bh), "passed": not ah and not bh}
    return {"enabled": True, "mode_requested": mode, "mode_effective": doc["mode_effective"], "fallback_used": doc["fallback_used"], "fallback_reason_code": doc["fallback_reason_code"], "tech_memory_doc": doc, "redacted_inputs": inputs, "context": ctx, "accepted_metric_certs": certs}

def render_tech_memory_markdown_sections(tech_memory_doc: dict[str, Any], *, uncalibrated_or_diverged: bool = False) -> list[str]:
    mcs = [f"- `{mc['entry_id']}` (candidate=`{mc['candidate_ref']}`, anchor=`{mc['note_anchor']}`, modules={', '.join(f'`{m}`' for m in (mc.get('touched_modules') or [])) or '`none`'})：{mc['summary_objective']} 复现：{mc['reproduction_hint']}" for mc in (tech_memory_doc.get("mechanism_changes") or [])] or ["- none"]
    des = [f"- `{de['dead_end_id']}` [`{'carried_forward' if de.get('carried_forward') else 'current_round'}`, provenance=`{de['provenance_run_id']}`, evidence=`{de['evidence_ref']}`]：假设：{de['hypothesis_tried']}；失败原因：{de['objective_failure_reason']}；重开条件：{de['reopen_condition']}" for de in (tech_memory_doc.get("falsified_dead_ends") or [])] or ["- none"]
    uhs = [f"- `{u['hypothesis_id']}` [`{'carried_forward' if u.get('carried_forward') else 'current_round'}`, status=`{u['status']}`, provenance=`{u['provenance_run_id']}`, evidence=`{u['evidence_ref']}`]：假设：{u['hypothesis']}；适用条件：{u['applicable_conditions']}；原因：{u['unverified_reason']}" for u in sorted((u for u in (tech_memory_doc.get("unverified_hypotheses") or []) if isinstance(u, dict)), key=lambda x: str(x.get("hypothesis_id") or ""))] or ["- none"]
    return ["", "## 客观技术改动", *mcs, "", "## 累计已证伪死路", *des, "", "## 待测 / 未验证假设（无序客观清单）", "- ordering_policy: `unordered_factual_list_sorted_by_opaque_id_no_ranking_no_directive`", *uhs]

def collect_tech_memory_allowed_identifiers(doc: dict[str, Any]) -> list[str]:
    out = [str(mc[k]) for mc in (doc.get("mechanism_changes") or []) for k in ("entry_id", "candidate_ref", "provenance_run_id") if isinstance(mc.get(k), str) and mc[k]]
    for sec, flds in (("falsified_dead_ends", ("dead_end_id", "evidence_ref", "provenance_run_id")), ("unverified_hypotheses", ("hypothesis_id", "evidence_ref", "provenance_run_id"))):
        for it in doc.get(sec) or []:
            out.extend(str(it[k]) for k in flds if isinstance(it.get(k), str) and it[k])
            if isinstance(evr := it.get("evidence_ref"), str) and evr.startswith("ev:eval/"): out.append(evr[8:])
    return out
