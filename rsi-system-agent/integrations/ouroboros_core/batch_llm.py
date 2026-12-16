"""Budgeted host-side Batch LLM helper exposed to the thin container."""
import json, time, urllib.request
from pathlib import Path
from threading import Lock
from ._contracts import local_path
from ._host import locked, read_json_safe, utc_iso, write_object

DEFAULT_BATCH_LLM = {"enabled": False, "endpoint_url": "http://172.28.4.3:4000/v1/chat/completions", "model": "qwen4-35b-a3b", "api_key_file": "", "max_requests_per_run": 500, "max_tokens_per_run": 2_000_000, "max_cost_usd": 5.0, "max_concurrency": 4, "timeout_sec": 120.0}
_ALIASES = {"endpoint": "endpoint_url", "key_file": "api_key_file", "max_requests": "max_requests_per_run", "max_tokens": "max_tokens_per_run"}
class BatchLLMError(ValueError):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.status = code, status
def resolve_batch_llm(raw: dict | None = None) -> dict:
    src = {_ALIASES.get(k, k): v for k, v in raw.items() if v is not None} if isinstance(raw, dict) else {}
    cfg = {**DEFAULT_BATCH_LLM, **{k: v for k, v in src.items() if k in DEFAULT_BATCH_LLM}}
    return {**cfg, "enabled": bool(cfg["enabled"]), "max_requests_per_run": max(1, int(cfg["max_requests_per_run"])), "max_tokens_per_run": max(1, int(cfg["max_tokens_per_run"])), "max_cost_usd": max(0.0, float(cfg["max_cost_usd"])), "max_concurrency": max(1, int(cfg["max_concurrency"])), "timeout_sec": max(1.0, float(cfg["timeout_sec"]))}
_workspace_parent = lambda run_dir: Path(run_dir).resolve() / "work"
class BatchLLM:
    def __init__(self, run_dir: Path, private_dir: Path, config: dict | None = None, *, deadline: float | None = None, caller=None):
        self.run_dir, self.private_dir, self.config, self.deadline, self.caller = Path(run_dir), Path(private_dir), resolve_batch_llm(config), (float(deadline) if deadline is not None else None), caller
        self.state_path, self.lock_path, self._lock = self.private_dir / "BATCH_LLM.json", self.private_dir / ".batch_llm.lock", Lock()
        self._state = read_json_safe(self.state_path) or {"requests": 0, "tokens": 0, "cost_usd": 0.0, "updated_at": None}
        self._reserved = {"requests": 0, "tokens": 0, "cost_usd": 0.0}
    def status(self) -> dict:
        with self._lock:
            st = dict(self._state)
        return {"ok": True, "enabled": self.config["enabled"], "model": self.config["model"], "limits": {k: self.config[k] for k in ("max_requests_per_run", "max_tokens_per_run", "max_cost_usd")}, "usage": st}
    def _call_http(self, prompt: str, *, system: str | None = None, max_tokens: int = 1024) -> dict:
        key = Path(self.config["api_key_file"]).read_text(encoding="utf-8").strip() if self.config.get("api_key_file") else ""
        body = json.dumps({"model": self.config["model"], "messages": [*([{"role": "system", "content": system}] if system else []), {"role": "user", "content": prompt}], "max_tokens": max_tokens}).encode("utf-8")
        req = urllib.request.Request(self.config["endpoint_url"], data=body, headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
        with urllib.request.urlopen(req, timeout=self.config["timeout_sec"]) as resp:
            return json.loads(resp.read().decode("utf-8"))
    def _load_prompts(self, data: dict) -> tuple[list, Path | None]:
        work = _workspace_parent(self.run_dir)
        out_p = local_path(work, str(data["output_jsonl"])) if data.get("output_jsonl") else None
        if data.get("input_jsonl"):
            if not (in_p := local_path(work, str(data["input_jsonl"]))).is_file():
                raise BatchLLMError("invalid_request", f"input_jsonl not found: {data['input_jsonl']}", status=400)
            return [(o["prompt"] if isinstance(o, dict) and "prompt" in o else o) for ln in in_p.read_text(encoding="utf-8").splitlines() if ln.strip() and (o := json.loads(ln)) is not None], out_p
        ps = data.get("prompts") or ([data["prompt"]] if data.get("prompt") else [])
        return (ps if isinstance(ps, list) else []), out_p
    def run(self, data: dict) -> dict:
        if not self.config["enabled"]:
            raise BatchLLMError("batch_llm_disabled", "batch LLM is disabled", status=403)
        if self.deadline is not None and time.time() >= self.deadline:
            raise BatchLLMError("deadline_reached", "batch LLM deadline passed", status=429)
        prompts, out_p = self._load_prompts(data)
        if not prompts:
            raise BatchLLMError("invalid_request", "prompts list or input_jsonl is required", status=400)
        max_tok, n, est_cost = max(1, int(data.get("max_tokens") or 1024)), len(prompts), max(0.0, float(data.get("estimated_cost_usd") or 0.0))
        est_tok = n * max_tok + sum(max(1, len(str(p)) // 3) for p in prompts)
        with self._lock, locked(self.lock_path):
            cur = read_json_safe(self.state_path) or self._state
            if cur["requests"] + self._reserved["requests"] + n > self.config["max_requests_per_run"] or cur["tokens"] + self._reserved["tokens"] + est_tok > self.config["max_tokens_per_run"] or cur["cost_usd"] + self._reserved["cost_usd"] + est_cost > self.config["max_cost_usd"]:
                raise BatchLLMError("budget_exceeded", "batch LLM budget exceeded", status=429)
            self._reserved["requests"], self._reserved["tokens"], self._reserved["cost_usd"] = self._reserved["requests"] + n, self._reserved["tokens"] + est_tok, self._reserved["cost_usd"] + est_cost
        results = None
        try:
            results = [self.caller(p, data) if self.caller else self._call_http(str(p), system=data.get("system"), max_tokens=max_tok) for p in prompts]
            add_tok = sum(int(((r.get("usage") if isinstance(r, dict) else None) or {}).get("total_tokens") or 0) for r in results)
            add_cost = sum(float(((r.get("usage") if isinstance(r, dict) else None) or {}).get("cost_usd") or 0.0) for r in results)
            if out_p is not None:
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8")
        finally:
            with self._lock, locked(self.lock_path):
                self._reserved = {"requests": max(0, self._reserved["requests"] - n), "tokens": max(0, self._reserved["tokens"] - est_tok), "cost_usd": max(0.0, self._reserved["cost_usd"] - est_cost)}
                if results is not None:
                    cur = read_json_safe(self.state_path) or self._state
                    self._state = {"requests": cur["requests"] + len(results), "tokens": cur["tokens"] + add_tok, "cost_usd": round(cur["cost_usd"] + add_cost, 6), "updated_at": utc_iso()}
                    self.state_path.parent.mkdir(parents=True, exist_ok=True)
                    write_object(self.state_path, self._state)
                st = dict(self._state)
        return {"ok": True, "results": results, "usage": st, **({"output_jsonl": str(data["output_jsonl"])} if out_p is not None else {})}
