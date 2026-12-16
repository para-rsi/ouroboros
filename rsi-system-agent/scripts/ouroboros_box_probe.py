#!/usr/bin/env python3
"""Run bounded GPU16 Docker and subscription fixtures with no paid calls."""
import argparse, base64, ipaddress, json, os, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from http import client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]
from ouroboros_harness.cluster_probe import COCKPIT
from ouroboros_harness.host_handoff import SITES, cockpit_probe
from integrations.ouroboros_ops import _host, control_plane as _cp, subscription_auth as _sa
from integrations.ouroboros_core import _gpu, assets as _as, boundary as _bd, box as _bx, egress_gate as _eg, model_relay as _mr, service as _sv
from scripts.gen2_run import fixture_budget
CHECK_SCRIPT = 'import json, os, sys\nmode, cuda = sys.argv[1:3]\nassert not [k for k in os.environ if any(f in k.upper() for f in ("API_KEY", "SECRET", "TOKEN"))]\nprint(json.dumps({"name": f"probe_{mode}", "ok": True, "detail": f"uid={os.getuid()} cuda={cuda}"}), flush=True)\n'
VLLM_CHECK_SCRIPT = 'import json, vllm, torch\nprint(json.dumps({"ok": True, "vllm": getattr(vllm, "__version__", "ok"), "torch": torch.__version__}))\n'
def responses_events(model, number, step=None, text="local fixture response", input_tokens=3):
    item = {"id": f"fc_{number}", "type": "function_call", "call_id": f"call_{number}", "name": step[0], "arguments": json.dumps(step[1]), "status": "completed"} if step else {"id": f"msg_{number}", "type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": text, "annotations": []}]}
    r, u = {"id": f"resp_{number}", "object": "response", "model": model, "output": [], "status": "in_progress"}, {"input_tokens": input_tokens, "output_tokens": 2, "total_tokens": input_tokens + 2}
    return [{"type": t, **k} for t, k in (("response.created", {"response": r}), ("response.output_item.added", {"output_index": 0, "item": item}), ("response.output_item.done", {"output_index": 0, "item": item}), ("response.completed", {"response": {**r, "status": "completed", "output": [item], "usage": u}}))]
def _run_box(docker, name, cmd, work, wsock, *, lease=None, ledger=None, timeout=130):
    scratch = docker.stage_scratch(name)
    try:
        with tempfile.TemporaryFile() as log:
            cid = docker.create(name, cmd, work=work, scratch=scratch, sockets=wsock, public={}, assets={}, limits=_bx.Limits(4, 16, 2), lease=lease)
            try:
                lease and ledger and ledger.bind_container(lease, cid)
                rc = docker.attach(cid, log).wait(timeout=timeout)
                return rc, (log.seek(0), log.read().decode(errors="replace"))[1]
            finally:
                ins = docker.stop(cid)
                lease and ledger and ledger.release_container(lease, docker.inspect, reason="box_probe_finished")
                ins in {"not_running", "removed"} and docker.remove(cid)
    finally:
        docker.remove_scratch(scratch)
def box_probe(roots, image, use_cuda, *, worker="gpu16", image_profile="full"):
    docker = _bx.Docker(image, ssh=() if worker == "gpu16" else SITES[worker].ssh, cuda_source=_bd.SHARED_CUDA if image_profile == "full" else None, image_profile=image_profile)
    (wuid, wgid), sroot, hpriv, checks, cuda_st, ledger = docker.worker_user(), roots / f"sock-{image_profile}", roots / f"priv-{image_profile}", [], "CUDA not requested", _gpu.GpuLedger()
    [d.mkdir(mode=0o700, exist_ok=True) for d in (sroot, hpriv)]
    if image_profile == "vllm":
        with tempfile.TemporaryDirectory(prefix="gen2-vllm-", dir=_bd.DISK4) as wdir, _cp.thin_box_sockets(sroot, worker) as (ws, tu):
            assert tu() and (Path(wdir) / "vllm_probe.py").write_text(VLLM_CHECK_SCRIPT)
            rc, out = _run_box(docker, "gen2-vllm-" + uuid4().hex[:12], ["timeout", "60s", "python", "/work/vllm_probe.py", str(wuid), str(wgid)], Path(wdir), ws, timeout=70)
            return [{"name": f"vllm_overlay_smoke_{worker}", "ok": rc == 0 and '"ok": true' in out, "detail": out.strip()[-400:]}], cuda_st
    hip = min(str(ip) for ip in _eg.host_addresses() if isinstance(ip, ipaddress.IPv4Address) and str(ip).startswith("172.28.4."))
    wip = hip if worker == "gpu16" else SITES[worker].ip
    for mode in ("live", "replay"):
        with tempfile.TemporaryDirectory(prefix="gen2-probe-", dir=_bd.DISK4) as wdir:
            wp, name, lease, until = Path(wdir), "gen2-probe-" + uuid4().hex[:16], None, time.time() + 140
            (wp / "probe.py").write_text(CHECK_SCRIPT)
            if mode == "replay" and use_cuda:
                try:
                    free = {r["index"] for r in cockpit_probe(COCKPIT).get(worker, ()) if not r.get("reserved") and r["used_mib"] < _gpu.IDLE_MIB and r["free_mib"] >= 16384}
                    lease = ledger.claim(worker, name, os.getpid(), until, _gpu.GpuContract(16), lambda: {i: c for i, c in docker.gpu_inventory().items() if i in free}, container_name=name)
                    cuda_st = f"leased {worker.upper()} index {lease['gpu_index']}"
                except Exception as e:
                    cuda_st = f"CPU-only: {type(e).__name__}"
            ho = _sv.Host(wp.parent, hpriv, type("E", (), {"rows": lambda s: []})(), type("S", (), {"bridge": None, "status": lambda s: {"jobs": []}})(), _as.Assets(hpriv, worker, {}), until, 1, live=(mode == "live"))
            esvc = _mr.serve(_eg.EgressGate(sroot / "egress.sock", domains=None, blocked_domains=("blocked.example.com",), direct_domains=_eg.DEFAULT_DIRECT_DOMAINS, audit_log=hpriv / f"egress-audit-{worker}.jsonl")) if mode == "live" else nullcontext()
            with _mr.serve(_sv.HostSocket(sroot / "host.sock", ho)), esvc, _cp.thin_box_sockets(sroot, worker) as (ws, tu):
                assert tu()
                try:
                    checks.extend(json.loads(ln) for ln in _run_box(docker, name, ["timeout", "--kill-after=4s", "120s", "python", "/work/probe.py", mode, "yes" if lease else "no", hip, wip, str(wuid), str(wgid)], wp, ws, lease=lease, ledger=ledger)[1].splitlines() if ln.strip().startswith("{"))
                except Exception as e:
                    checks.append({"name": mode + "_box", "ok": False, "detail": str(e)})
    return checks, cuda_st
def vllm_probe(roots, vllm_image, *, worker="gpu16"):
    return box_probe(roots, vllm_image, False, worker=worker, image_profile="vllm")[0]
def subscription_probe(root):
    tok, events = "local." + base64.urlsafe_b64encode(json.dumps({"https://api.openai.com/auth": {"chatgpt_account_id": "mock-account"}}).encode()).decode().rstrip("=") + ".unsigned", []
    class Mock(BaseHTTPRequestHandler):
        def log_message(self, *_):
            return None
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            events.append(self.path)
            self.send_response(200)
            if self.path == "/oauth/token":
                return self.end_headers() or self.wfile.write(json.dumps({"access_token": tok, "refresh_token": "rot", "expires_in": 3600}).encode())
            [self.send_header(k, v) for k, v in (("Content-Type", "text/event-stream"), *( (("x-codex-primary-used-percent", "99"), ("x-codex-primary-reset-after-seconds", "120")) if self.path.startswith("/backend-api/") else () ))]
            self.end_headers()
            [self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode()) for ev in responses_events("gen2-fixture", len(events))]
    with _mr.serve(ThreadingHTTPServer(("127.0.0.1", 0), Mock)) as up:
        cf = lambda _h, t: client.HTTPConnection("127.0.0.1", up.server_port, timeout=t)
        (st := _sa.TokenStore(root / "token.json", connect=cf)).save_login({"access": tok, "refresh": "expired", "expires": 0})
        pol = {**fixture_budget(), "fallback_account": "fallback-fixture", "fallback_account_max_cost_usd": "4"}
        pol["pricing"]["max_output_tokens"] = 256
        body, fb = json.dumps({"model": "gen2-fixture", "input": "x" * 2500, "stream": True}).encode(), _mr.GatewayTransport(f"http://127.0.0.1:{up.server_port}", "fixture-local")
        for mode in ("pause", "fallback_gateway"):
            with _mr.serve(_mr.ModelRelay(addr := root / f"{mode}.sock", None, root / "relay.jsonl", budget=_mr.RequestBudget(root / "sim.sqlite", mode, time.time() + 30, **pol), subscription=_sa.Subscription(st, policy=mode, connect=cf), fallback=fb if mode == "fallback_gateway" else None)):
                for exp in (200, 429 if mode == "pause" else 200):
                    with closing(_mr.UnixHTTPConnection(addr)) as c:
                        c.request("POST", "/v1/responses", body)
                        with c.getresponse() as r:
                            assert r.status == exp and r.read()
    return [{"name": "local_oauth_refresh_sse_quota_and_dollar_reservation", "ok": True, "detail": {"requests": events}}]
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    [ap.add_argument(fl, **kw) for fl, kw in (("--worker", {"choices": tuple(SITES), "default": "gpu16"}), ("--image", {"default": _bx.DEFAULT_IMAGE}), ("--vllm-image", {"default": None}), ("--report", {"type": Path, "required": True}), ("--cpu", {"action": "store_true"}))]
    a, t0 = ap.parse_args(), time.monotonic()
    _cp.gpu16_only(), os.umask(0o077)
    (pers := a.report.with_name(a.report.stem + "-artifacts")).mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="g2p-", dir="/tmp") as td, ThreadPoolExecutor(4) as pool:
        root, froot = Path(td), Path(td) / "fixtures"
        froot.mkdir()
        boxes = pool.submit(box_probe, root, a.image, not a.cpu, worker=a.worker)
        extra = ([("vllm_overlay", pool.submit(vllm_probe, root, a.vllm_image, worker=a.worker))] if a.vllm_image else []) + ([("subscription_fixture", pool.submit(subscription_probe, froot))] if a.worker == "gpu16" else [])
        checks, cuda = boxes.result()
        for n, fut in extra:
            try:
                checks.extend(fut.result())
            except Exception as e:
                checks.append({"name": n, "ok": False, "detail": str(e)})
    rep = {"worker": a.worker, "image": a.image, "image_id": _bx.Docker(a.image, ssh=() if a.worker == "gpu16" else SITES[a.worker].ssh).verify_image(), "cuda": cuda, "seconds": round(time.monotonic() - t0, 3), "checks": checks, "artifacts": str(pers)}
    _host.write_object(a.report, rep)
    print(json.dumps(rep, indent=2))
    return int(not all(r["ok"] for r in checks))
if __name__ == "__main__":
    sys.exit(main())
