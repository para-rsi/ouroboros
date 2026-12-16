#!/usr/bin/python3
"""Container-side `rsi` CLI talking to the host Unix socket."""
import argparse, json, os, socket
from pathlib import Path

BASE_SKIP_NAMES, _DEFAULT_SOCK = frozenset({".git", "__pycache__", ".venv", "pi-state"}), "/run/rsi/host.sock"
def call(operation: str, data: dict | None = None, *, socket_path: str | None = None, timeout: float = 60.0) -> dict:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(socket_path or os.environ.get("RSI_HOST_SOCKET") or _DEFAULT_SOCK)
        s.sendall(json.dumps({"operation": operation, "data": data or {}}, allow_nan=False).encode("utf-8") + b"\n")
        buf = bytearray()
        while chunk := s.recv(65536):
            buf.extend(chunk)
            if b"\n" in chunk:
                break
        return json.loads(buf.decode("utf-8"))
    finally:
        s.close()
def _split_csv(value: str | None) -> list[str] | None:
    return [v.strip() for v in str(value).split(",") if v.strip()] if value else None
def _local_env_freeze(out_path: Path) -> dict:
    import importlib.metadata as im
    pkgs = sorted(f"{d.metadata['Name']}=={d.version}" for d in im.distributions() if d.metadata.get("Name"))
    Path(out_path).write_text("\n".join(pkgs) + "\n", encoding="utf-8")
    return {"ok": True, "count": len(pkgs), "path": str(out_path)}
_GPU_F = [(("--need-gb",), {"type": float, "default": 0.0}), (("--reserve-gb",), {"type": float, "default": None}), (("--max-gb",), {"type": float, "default": None}), (("--hosts",), {"default": None}), (("--exclude-gpus",), {"default": None}), (("--allow-idle-serving",), {"action": "store_true", "default": None}), (("--allow-active-share",), {"action": "store_true", "default": False})]
_SPECS = {"status": [(("--compact",), {"action": "store_true"})], "finish": [(("--reason",), {"default": ""})], "submit": [(("candidate",), {"nargs": "?"}), (("--candidate",), {"dest": "candidate_opt", "default": None}), (("--kind",), {"choices": ("mid", "final"), "default": "mid"})], "inbox": [(("--all",), {"action": "store_true"}), (("--ack",), {"default": None}), (("--ack-all",), {"action": "store_true"})], "platform-wait": [(("--timeout-sec",), {"type": int, "default": 1800}), (("--reason",), {"default": ""})], "help": [(("reason",), {"nargs": "?"}), (("--reason",), {"dest": "reason_opt"}), (("--timeout-sec",), {"type": int, "default": 600}), (("--blocking",), {"action": "store_true"})], "search": [(("query",), {"nargs": "?"}), (("--query",), {"dest": "query_opt", "default": None}), (("--provider",), {"default": "tavily"}), (("--limit",), {"type": int, "default": None})], "fetch": [(("url",), {}), (("--max-chars",), {"type": int, "default": 12000})], "paper": [(("query",), {"nargs": "?", "default": ""}), (("--query",), {"dest": "query_opt", "default": None}), (("--limit",), {"type": int, "default": 8})]}
_GROUPS = {"eval": {"submit": [(("artifact",), {"nargs": "?"}), (("--artifact",), {"dest": "artifact_opt"}), (("--entry",), {"default": None}), (("--oof", "--oof-predictions"), {"dest": "oof", "default": None}), (("--test", "--test-predictions", "--test-pred"), {"dest": "test_pred", "default": None}), (("--label",), {"default": ""}), (("--note",), {"default": None})], "status": [(("id",), {})], "cancel": [(("id",), {})], "list": []}, "gpu": {"probe": _GPU_F, "run": [(("command",), {}), (("--timeout",), {"type": int, "default": 1800}), *_GPU_F], "status": [(("job_id",), {}), (("--log-offset",), {"type": int, "default": None}), (("--log-max-bytes",), {"type": int, "default": 65536})], "cancel": [(("job_id",), {})], "list": [], "switch": [(("switch",), {})]}, "dr": {"submit": [(("topic",), {}), (("--provider",), {"default": "auto"}), (("--conversation-url",), {"default": None}), (("--keep-open",), {"action": "store_true"}), (("--model",), {"default": None})], "finish": [(("job_id_or_url",), {}), (("--provider",), {"default": "auto"})], "status": [(("job_id",), {})], "list": []}, "asset": {"search": [(("query",), {"nargs": "?", "default": ""}), (("--remote",), {"choices": ("local", "hf"), "default": None}), (("--kind",), {"choices": ("model", "dataset"), "default": None}), (("--limit",), {"type": int, "default": 10})], "request": [(("asset_id",), {}), (("--source",), {"default": None}), (("--kind",), {"choices": ("model", "dataset"), "default": None}), (("--kaggle-ref",), {"default": None}), (("--apply",), {"choices": ("next", "now"), "default": "next"}), (("--reattach",), {"action": "store_true"})]}, "advisor": {"consult": [(("prompt",), {"nargs": "?"}), (("--prompt",), {"dest": "prompt_opt", "default": None}), (("--model",), {"default": None}), (("--workdir",), {"default": None}), (("--thinking",), {"choices": ("low", "medium", "high"), "default": "high"}), (("--timeout",), {"dest": "timeout_sec", "type": int, "default": None}), (("--caller",), {"default": "solver"})], "status": [(("--force",), {"action": "store_true"})]}}
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rsi", description="Gen2 thin-box host CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, flags in _SPECS.items():
        p = sub.add_parser(name)
        for a, kw in flags:
            p.add_argument(*a, **kw)
    for grp, cmds in _GROUPS.items():
        gs = sub.add_parser(grp).add_subparsers(dest="sub", required=True)
        for cname, flags in cmds.items():
            p = gs.add_parser(cname)
            for a, kw in flags:
                p.add_argument(*a, **kw)
    ns = ap.parse_args(argv)
    d = {k: (_split_csv(v) if k in ("hosts", "exclude_gpus") else v) for k, v in vars(ns).items() if k not in ("cmd", "sub", "candidate_opt", "query_opt", "artifact_opt", "reason_opt", "prompt_opt") and v is not None}
    for k, ok in (("artifact", "artifact_opt"), ("reason", "reason_opt"), ("candidate", "candidate_opt"), ("query", "query_opt"), ("prompt", "prompt_opt")):
        if getattr(ns, ok, None):
            d[k] = getattr(ns, ok)
    if ns.cmd == "inbox":
        op, d = ("inbox.ack", {"note_id": ns.ack, "ack_all": ns.ack_all}) if (ns.ack or ns.ack_all) else ("inbox.list", {"all": ns.all})
    else:
        op = "platform.wait" if ns.cmd == "platform-wait" else ("gpu" if (ns.cmd == "gpu" and ns.sub == "switch") else (f"{ns.cmd}.{ns.sub}" if ns.cmd in _GROUPS else ns.cmd))
    if op == "advisor.consult":
        _t = max(15.0, min(900.0, float(d.get("timeout_sec") or 240)))
        res = call(op, d, timeout=max(60.0, _t + 75.0))
    elif op == "asset.request":
        res = call(op, d, timeout=930.0)
    else:
        res = call(op, d)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") is not False else 1
if __name__ == "__main__":
    raise SystemExit(main())
