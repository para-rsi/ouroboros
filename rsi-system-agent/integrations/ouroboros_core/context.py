"""Live Director session generations and manual/auto context reset state machine."""
import json, time
from pathlib import Path
from uuid import uuid4
from ._host import identifier, locked, read_object, write_object

MEMORY_CONTRACT_VERSION = "memory-v2"
_MEM_PARTS = frozenset({"brief", "tree", "materials", "skills", "delivery"})
_VIEW_FIELDS = ("generation", "session_id", "request_id", "requested_at", "state", "tokens", "blocked_reason", "reasons", "run_id", "token_warning")
def normalize_context(raw: dict) -> dict:
    defaults = {"auto_compact": True, "reset_interval_sec": 0, "reset_context_tokens": 0}
    if not isinstance(raw, dict) or raw.keys() - defaults.keys() or any(type(v) is not type(defaults[k]) or v < 0 for k, v in raw.items()):
        raise ValueError("invalid context settings")
    return {**defaults, **raw}
def normalize_memory(profile: dict) -> dict | None:
    if "memory" not in profile or profile.get("memory") is None:
        if profile.get("memory_bindings") is not None or profile.get("memory_tree_path") is not None:
            raise ValueError("memory bindings without selection")
        return None
    raw = profile["memory"]
    if not isinstance(raw, dict) or raw.keys() - {"sources", "delivery_mode"} or not isinstance(sources := raw.get("sources"), list) or (mode := raw.get("delivery_mode", "manual")) not in ("manual", "best_selected"):
        raise ValueError("invalid memory")
    ids = set()
    for row in sources:
        if not isinstance(row, dict) or set(row) != {"source_id", "parts"} or not isinstance(sid := row["source_id"], str) or not sid.strip() or sid in ids or not isinstance(parts := row["parts"], list) or not parts or any(p not in _MEM_PARTS for p in parts) or len(set(parts)) != len(parts):
            raise ValueError("invalid memory source or parts")
        ids.add(sid)
    if (bindings := profile.get("memory_bindings")) is not None:
        if not isinstance(bindings, list) or len(bindings) != len(sources) or any(not isinstance(b, dict) for b in bindings):
            raise ValueError("invalid memory_bindings")
    return {"sources": sources, "delivery_mode": mode}
_view = lambda doc, active=True: {"ok": True, "history_count": len(doc["events"]), "can_context_reset": active, "stop": not active, "ready": active and doc["state"] in ("pending", "switching") and not doc.get("blocked_reason"), **{k: doc.get(k) for k in _VIEW_FIELDS}}
def _event(doc: dict, state: str, now: float) -> None:
    doc.update(state=state, **({"timer_start": now} if state == "failed" else {}))
    doc["events"].append({"time": now, "state": state, "generation": doc["generation"], "request_id": doc.get("request_id"), "reasons": list(doc["reasons"])})
def _request(doc: dict, reason: str, now: float, rid: str | None = None) -> None:
    if doc["state"] == "switching":
        return
    if doc["state"] != "pending":
        doc.update(request_id=rid or uuid4().hex, requested_at=now, reasons=[reason]), _event(doc, "pending", now)
    elif reason not in doc["reasons"]:
        doc["reasons"].append(reason), _event(doc, "pending", now)
def _file(name: str | None, sid: str) -> str:
    if not (p := Path(name or "")).is_relative_to("/work/.pi/sessions") or ".." in p.parts or not (p.name == f"{sid}.jsonl" or p.name.endswith(f"_{sid}.jsonl")):
        raise ValueError("invalid Director session path")
    return str(p)
_gen = lambda idx, sid, now, path=None: {"generation": idx, "session_id": identifier(sid), "started_at": now, "session_file": path, "flushed": False}
def context_command(action: str, run_dir, state_root, request_id=None) -> dict:
    run, private = Path(run_dir).resolve(strict=True), Path(state_root) / identifier(Path(run_dir).resolve(strict=True).name)
    if not (path := private / "CONTEXT.json").is_file():
        raise ValueError("context reset unavailable")
    def load():
        state, doc = read_object(private / "RUN.json", "run"), read_object(path, "context")
        if state.get("run_path") != str(run) or doc["run_id"] != run.name:
            raise ValueError("context run mismatch")
        return doc, (state.get("phase") not in ("sealed", "fault") and not state.get("box_stopped") and bool(state.get("container_id")) and state["research_end"] > time.time() and doc["state"] != "stopped")
    if action == "status":
        return _view(*load())
    rid = identifier(request_id)
    with locked(private / "context.lock"):
        doc, active = load()
        if not active:
            raise ValueError("context reset unavailable")
        now = time.time()
        if action == "request" and rid not in doc["manual_ids"]:
            _request(doc, "manual", now, rid), doc["manual_ids"].append(rid)
        elif action == "cancel":
            if rid != doc["request_id"] or doc["state"] not in ("pending", "cancelled"):
                raise ValueError("no matching pending reset")
            if doc["state"] == "pending":
                doc.update(timer_start=now, blocked_reason=None), _event(doc, "cancelled", now)
        elif action != "request":
            raise ValueError("invalid context action")
        write_object(path, doc)
        return _view(doc)
class Context:
    def __init__(self, runner, settings: dict):
        self.runner, self.host, self.settings = runner, runner.host, normalize_context(settings)
        self.path, self.lock, now = self.host.private / "CONTEXT.json", self.host.private / "context.lock", self.host.clock()
        with locked(self.lock):
            if self.path.exists():
                doc = self.read()
                if doc["run_id"] != self.host.run.name or doc["generation"] < runner.state.get("context_generation", 0):
                    raise ValueError("context run mismatch")
            else:
                if runner.state.get("context_generation") is not None:
                    raise ValueError("missing committed context")
                sid = runner.state["session_id"]
                doc = {"run_id": self.host.run.name, "generation": 0, "session_id": sid, "state": "idle", "generations": [_gen(0, sid, now)], "timer_start": now, "tokens": None, "reasons": [], "events": [], "request_id": None, "manual_ids": []}
            write_object(self.path, doc), self._mirror(doc)
    def _mirror(self, doc: dict) -> None:
        self.runner.persist(session_id=doc["session_id"], context_generation=doc["generation"])
        if (relay := getattr(self.host, "cost_relay", None)) is not None:
            relay.session = doc["session_id"]
    read = lambda self: read_object(self.path, "Director context")
    status = lambda self: _view(doc := self.read(), self.host.phase == "research" and doc["state"] != "stopped")
    def recover(self) -> None:
        with locked(self.lock):
            doc = self.read()
            if doc["state"] == "switching":
                _event(doc, "failed", self.host.clock()), write_object(self.path, doc)
            if self.runner.state["session_id"] != doc["session_id"]:
                self._mirror(doc)
    def current_file(self) -> str | None:
        gen = (doc := self.read())["generations"][-1]
        if gen["session_file"] and (self.host.run / _file(gen["session_file"], gen["session_id"])[1:]).is_file():
            return gen["session_file"]
        if gen["flushed"]:
            raise ValueError("committed Director session missing")
        sid = gen["session_id"]
        if len(hits := [f for f in (self.host.run / "work/.pi/sessions").rglob("*.jsonl") if not f.is_symlink() and (f.stem == sid or f.stem.endswith("_" + sid))]) > 1:
            raise ValueError("ambiguous Director session")
        return "/" + hits[0].relative_to(self.host.run).as_posix() if hits else None
    def handoff(self) -> str:
        st, t0 = self.host.status(), self.runner.state.get("t0") or {}
        facts = {**{k: st.get(k) for k in ("dev_champion", "public_lb_verified", "public_lb_pending", "finish_anchor", "budget", "research_end", "submission_end", "remaining_sec", "eval_queue")}, "t0": {k: t0.get(k) for k in ("id", "dev_score", "verified_lb", "artifact_role")}, "evals": [[r["id"], r["state"]] for r in self.host.evals.rows() if r["state"] != "scored"], "submissions": [{k: j.get(k) for k in ("id", "candidate_id", "ref", "phase", "stage")} for j in (st.get("submissions") or {}).get("jobs", [])]}
        for key in ("gpu_runner", "dr"):
            if (mgr := getattr(self.host, key, None)) and hasattr(mgr, "list_jobs"):
                facts[key] = [[r.get("job_id", r.get("id")), r.get("state", r.get("status"))] for r in mgr.list_jobs().get("jobs", [])]
        return "同轮换新对话，预算和截止不变。约束见 /inputs/gen2/OPENING.md，进展见 /work/NOTES.md、/work/FALSIFIED.md。先查 rsi status 与在途 ID，勿重放已执行操作。Host 回执摘要\n" + json.dumps(facts, ensure_ascii=False)
    def dispatch(self, op: str, data: dict) -> dict:
        with locked(self.lock):
            doc, now, sid, rid = self.read(), self.host.clock(), data.get("session_id"), data.get("request_id")
            if self.runner._check_stop_or_deadline() or self.host.finish_requested or self.runner._safe_budget_terminal():
                if doc["state"] != "stopped":
                    _event(doc, "stopped", now), write_object(self.path, doc)
                return _view(doc, False)
            if op == "context.commit" and doc["state"] == "completed" and rid == doc["request_id"] and doc["session_id"] == data.get("new_session_id"):
                return {**_view(doc), "prompt": self.handoff()}
            if sid != doc["session_id"]:
                raise ValueError("stale Director session")
            gen = doc["generations"][-1]
            if op == "context.poll":
                if gen["flushed"] and gen["session_file"] != (name := _file(data.get("session_file"), sid)):
                    raise ValueError("session file changed")
                name = _file(data.get("session_file"), sid)
                gen["session_file"], gen["flushed"] = name, gen["flushed"] | (self.host.run / name[1:]).is_file()
                doc["blocked_reason"] = "host_action" if (self.host.actions or self.host.phase != "research") else (data.get("blocked_reason") or None)
                if (iv := self.settings["reset_interval_sec"]) and now - doc["timer_start"] >= iv:
                    _request(doc, "interval", now)
                tokens, limit = data.get("tokens"), self.settings["reset_context_tokens"]
                if type(tokens) is int and tokens >= 0:
                    prev = doc["tokens"]
                    if limit and prev is None and tokens >= limit:
                        doc["token_warning"] = "initial_context_above_threshold"
                    elif limit and tokens < limit:
                        doc.pop("token_warning", None)
                    if limit and prev is not None and prev < limit <= tokens:
                        _request(doc, "tokens", now)
                    doc["tokens"] = tokens
            elif not rid or rid != doc["request_id"]:
                raise ValueError("stale context request")
            elif op == "context.prepare" and doc["state"] == "pending" and not doc.get("blocked_reason"):
                if self.host.actions or self.host.phase != "research":
                    doc["blocked_reason"] = "host_action"
                elif not gen["flushed"]:
                    doc["blocked_reason"] = "session_not_flushed"
                else:
                    _event(doc, "switching", now)
            elif op == "context.commit" and doc["state"] == "switching":
                new = identifier(data.get("new_session_id"))
                if any(g["session_id"] == new for g in doc["generations"]):
                    raise ValueError("session id already used")
                name = _file(data.get("new_session_file"), new)
                doc.update(generation=doc["generation"] + 1, session_id=new, tokens=None, timer_start=now)
                doc.pop("token_warning", None), doc["generations"].append(_gen(doc["generation"], new, now, name)), _event(doc, "completed", now)
            elif op == "context.fail" and doc["state"] == "switching":
                _event(doc, "failed", now)
            elif op != "context.prepare":
                raise ValueError("invalid context transition")
            write_object(self.path, doc)
            res = _view(doc)
            if op == "context.commit":
                self._mirror(doc), res.__setitem__("prompt", self.handoff())
            return res
