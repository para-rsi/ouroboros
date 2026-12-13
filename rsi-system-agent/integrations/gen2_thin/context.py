"""Live Director session generations. Only the owner CLI can issue manual requests."""
import json
import time
from pathlib import Path
from uuid import uuid4

from ._host import identifier, locked, read_object, write_object


def normalize_context(raw):
    defaults = dict(auto_compact=True, reset_interval_sec=0, reset_context_tokens=0)
    if not isinstance(raw, dict) or raw.keys() - defaults.keys():
        raise ValueError("invalid context fields")
    for key, value in raw.items():
        if type(value) is not type(defaults[key]) or value < 0:
            raise ValueError(f"invalid context.{key}")
    return {**defaults, **raw}


def normalize_memory(profile):
    if "memory" not in profile:
        if "memory_bindings" in profile or "memory_tree_path" in profile:
            raise ValueError("memory bindings without selection")
        return None
    raw = profile["memory"]
    if not isinstance(raw, dict) or raw.keys() - {"sources", "delivery_mode"}:
        raise ValueError("invalid memory")
    mode = raw.get("delivery_mode", "manual")
    sources = raw.get("sources")
    if not isinstance(sources, list) or mode not in ("manual", "best_selected"):
        raise ValueError("invalid memory sources or delivery_mode")
    ids = set()
    for row in sources:
        if not isinstance(row, dict) or set(row) != {"source_id", "parts"}:
            raise ValueError("invalid memory source")
        sid, parts = row["source_id"], row["parts"]
        if not isinstance(sid, str) or not sid.strip() or sid in ids:
            raise ValueError("invalid or duplicate source_id")
        ids.add(sid)
        if (not isinstance(parts, list) or not parts or
                any(p not in ("brief", "tree", "materials", "skills", "delivery") for p in parts)
                or len(set(parts)) != len(parts)):
            raise ValueError("invalid memory parts")
    return dict(sources=sources, delivery_mode=mode)


def _view(doc, active=True):
    fields = ("generation", "session_id", "request_id", "requested_at", "state",
              "tokens", "blocked_reason", "reasons", "run_id", "token_warning")
    return dict(ok=True, history_count=len(doc["events"]), can_context_reset=active, stop=not active,
                ready=active and doc["state"] in ("pending", "switching") and not doc.get("blocked_reason"),
                **{k: doc.get(k) for k in fields})


def _event(doc, state, now):
    if state == "failed":
        doc["timer_start"] = now
    doc["state"] = state
    doc["events"].append(dict(time=now, state=state, generation=doc["generation"],
                              request_id=doc.get("request_id"), reasons=list(doc["reasons"])))


def _request(doc, reason, now, rid=None):
    if doc["state"] == "switching":
        return
    if doc["state"] != "pending":
        doc.update(request_id=rid or uuid4().hex, requested_at=now, reasons=[reason])
        _event(doc, "pending", now)
    elif reason not in doc["reasons"]:
        doc["reasons"].append(reason)
        _event(doc, "pending", now)


def context_command(action, run_dir, state_root, request_id=None):
    run = Path(run_dir).resolve(strict=True)
    private = Path(state_root) / identifier(run.name)
    path = private / "CONTEXT.json"
    if not path.is_file():
        raise ValueError("context reset unavailable")
    def load():
        state = read_object(private / "RUN.json", "run")
        doc = read_object(path, "context")
        if state.get("run_path") != str(run) or doc["run_id"] != run.name:
            raise ValueError("context run mismatch")
        active = (state.get("phase") not in ("sealed", "fault") and not state.get("box_stopped")
                  and bool(state.get("container_id")) and state["research_end"] > time.time()
                  and doc["state"] != "stopped")
        return doc, active

    if action == "status":
        return _view(*load())
    rid = identifier(request_id)
    with locked(private / "context.lock"):
        doc, active = load()
        if not active:
            raise ValueError("context reset unavailable")
        now = time.time()
        if action == "request":
            if rid not in doc["manual_ids"]:
                _request(doc, "manual", now, rid)
                doc["manual_ids"].append(rid)
        elif action == "cancel":
            if rid != doc["request_id"] or doc["state"] not in ("pending", "cancelled"):
                raise ValueError("no matching pending reset")
            if doc["state"] == "pending":
                doc.update(timer_start=now, blocked_reason=None)
                _event(doc, "cancelled", now)
        else:
            raise ValueError("invalid context action")
        write_object(path, doc)
        return _view(doc)


def _file(name, sid):
    path = Path(name or "")
    if (not path.is_relative_to("/work/.pi/sessions") or ".." in path.parts
            or not (path.name == sid + ".jsonl" or path.name.endswith("_" + sid + ".jsonl"))):
        raise ValueError("invalid Director session path")
    return str(path)


def _generation(idx, sid, now, path=None):
    return dict(generation=idx, session_id=identifier(sid), started_at=now, session_file=path, flushed=False)


class Context:
    """CONTEXT.json is the commit record. RUN.json mirrors the active session."""
    def __init__(self, runner, settings):
        self.runner = runner
        self.host = runner.host
        self.settings = normalize_context(settings)
        self.path = self.host.private / "CONTEXT.json"
        self.lock = self.path.with_name("context.lock")
        now = self.host.clock()
        with locked(self.lock):
            if self.path.exists():
                doc = self.read()
                if (doc["run_id"] != self.host.run.name or
                        doc["generation"] < runner.state.get("context_generation", 0)):
                    raise ValueError("context run mismatch")
            else:
                if runner.state.get("context_generation") is not None:
                    raise ValueError("missing committed context")
                sid = runner.state["session_id"]
                doc = dict(run_id=self.host.run.name, generation=0, session_id=sid, state="idle",
                           generations=[_generation(0, sid, now)], timer_start=now, tokens=None,
                           reasons=[], events=[], request_id=None, manual_ids=[])
            write_object(self.path, doc)
            self._mirror(doc)

    def _mirror(self, doc):
        self.runner.persist(session_id=doc["session_id"], context_generation=doc["generation"])
        relay = getattr(self.host, "cost_relay", None)
        if relay is not None:
            relay.session = doc["session_id"]

    def read(self):
        return read_object(self.path, "Director context")

    def status(self):
        doc = self.read()
        return _view(doc, self.host.phase == "research" and doc["state"] != "stopped")

    def recover(self):
        # A Pi process may have exited after prepare, before the generation commit.
        with locked(self.lock):
            doc = self.read()
            if doc["state"] == "switching":
                _event(doc, "failed", self.host.clock())
                write_object(self.path, doc)
            if self.runner.state["session_id"] != doc["session_id"]:
                self._mirror(doc)

    def current_file(self):
        doc = self.read()
        gen = doc["generations"][-1]
        name = gen["session_file"]
        if name:
            file = self.host.run / _file(name, gen["session_id"])[1:]
            if file.is_file() and not file.is_symlink():
                return name
        # Pi creates its file lazily and may choose a new timestamp before first flush.
        if gen["flushed"]:
            raise ValueError("committed Director session missing")
        matches = [f for f in (self.host.run / "work/.pi/sessions").rglob("*.jsonl")
                   if not f.is_symlink() and (f.stem == gen["session_id"] or f.stem.endswith("_" + gen["session_id"]))]
        if len(matches) > 1:
            raise ValueError("ambiguous Director session")
        return "/" + matches[0].relative_to(self.host.run).as_posix() if matches else None

    def handoff(self):
        status = self.host.status()
        facts = {k: status.get(k) for k in ("dev_champion", "public_lb_verified", "public_lb_pending",
                 "finish_anchor", "budget", "research_end", "submission_end", "remaining_sec", "eval_queue")}
        t0 = self.runner.state.get("t0") or {}
        facts["t0"] = {k: t0.get(k) for k in ("id", "dev_score", "verified_lb", "artifact_role")}
        facts["evals"] = [[r["id"], r["state"]] for r in self.host.evals.rows() if r["state"] != "scored"]
        facts["submissions"] = [{k: j.get(k) for k in ("id", "candidate_id", "ref", "phase", "stage")}
                                for j in (status.get("submissions") or {}).get("jobs", [])]
        for key in ("gpu_runner", "dr"):
            manager = getattr(self.host, key, None)
            if manager and hasattr(manager, "list_jobs"):
                facts[key] = [[r.get("job_id", r.get("id")), r.get("state", r.get("status"))]
                              for r in manager.list_jobs().get("jobs", [])]
        return ("同轮换新对话，预算和截止不变。约束见 /inputs/gen2/OPENING.md，进展见 /work/NOTES.md、"
                "/work/FALSIFIED.md。先查 rsi status 与在途 ID，勿重放已执行操作。Host 回执摘要\n"
                + json.dumps(facts, ensure_ascii=False))

    def dispatch(self, op, data):
        with locked(self.lock):
            doc = self.read()
            now = self.host.clock()
            sid = data.get("session_id")
            rid = data.get("request_id")
            if (self.runner._check_stop_or_deadline() or self.host.finish_requested
                    or self.runner._safe_budget_terminal()):
                if doc["state"] != "stopped":
                    _event(doc, "stopped", now)
                    write_object(self.path, doc)
                return _view(doc, False)
            if (op == "context.commit" and doc["state"] == "completed" and rid == doc["request_id"]
                    and doc["session_id"] == data.get("new_session_id")):
                return dict(_view(doc), prompt=self.handoff())
            if sid != doc["session_id"]:
                raise ValueError("stale Director session")
            gen = doc["generations"][-1]
            if op == "context.poll":
                name = _file(data.get("session_file"), sid)
                if gen["flushed"] and gen["session_file"] != name:
                    raise ValueError("session file changed")
                gen["session_file"] = name
                gen["flushed"] |= (self.host.run / name[1:]).is_file()
                doc["blocked_reason"] = data.get("blocked_reason") or None
                if self.host.actions or self.host.phase != "research":
                    doc["blocked_reason"] = "host_action"
                interval = self.settings["reset_interval_sec"]
                if interval and now - doc["timer_start"] >= interval:
                    _request(doc, "interval", now)
                tokens = data.get("tokens")
                limit = self.settings["reset_context_tokens"]
                if type(tokens) is int and tokens >= 0:
                    prev = doc["tokens"]
                    if limit and prev is None and tokens >= limit:
                        doc["token_warning"] = "initial_context_above_threshold"
                    if limit and tokens < limit:
                        doc.pop("token_warning", None)
                    if limit and prev is not None and prev < limit <= tokens:
                        _request(doc, "tokens", now)
                    doc["tokens"] = tokens
            elif not rid or rid != doc["request_id"]:
                raise ValueError("stale context request")
            elif op == "context.prepare":
                if doc["state"] == "pending" and not doc.get("blocked_reason"):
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
                doc.pop("token_warning", None)
                doc["generations"].append(_generation(doc["generation"], new, now, name))
                _event(doc, "completed", now)
            elif op == "context.fail" and doc["state"] == "switching":
                _event(doc, "failed", now)
            else:
                raise ValueError("invalid context transition")
            write_object(self.path, doc)
            result = _view(doc)
            if op == "context.commit":
                self._mirror(doc)
                result["prompt"] = self.handoff()
            return result
