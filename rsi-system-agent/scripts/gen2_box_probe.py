#!/usr/bin/env python3
"""Run bounded GPU16 Docker, Traffic, and subscription fixtures with no paid calls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
import base64
from http import client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from gen2_harness.cluster_probe import COCKPIT
from gen2_harness.gpu_switch import IDLE_MIB, TargetBusy
from gen2_harness.host_handoff import SITES, cockpit_probe
from integrations.gen2_ops._host import read_object, write_object
from integrations.gen2_ops.control_plane import gpu16_only
from integrations.gen2_ops.gpu_ledger import GpuContract, GpuLedger
from integrations.gen2_ops.subscription_auth import Subscription, TokenStore
from integrations.gen2_thin.assets import Assets
from integrations.gen2_thin.boundary import DISK4, LOCAL, SHARED_CUDA
from integrations.gen2_thin.box import DEFAULT_IMAGE, VLLM_IMAGE, Docker, Limits
from integrations.gen2_thin.egress_gate import DEFAULT_DIRECT_DOMAINS, EgressGate, host_addresses
from integrations.gen2_thin.model_relay import GatewayTransport, ModelRelay, RequestBudget, UnixHTTPConnection, serve
from integrations.gen2_thin.retention import assert_not_trajectory, clean as retention_clean
from integrations.gen2_thin.service import Host, HostSocket
from scripts.gen2_cluster_supervisor import thin_box_sockets
from scripts.gen2_run import fixture_budget
from scripts.gen2_native_precheck import responses_events

CHECK_SCRIPT = r"""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

mode, cuda, host_ip, worker_ip, expected_uid, expected_gid = sys.argv[1:7]
expected_uid, expected_gid = int(expected_uid), int(expected_gid)
rows = []

def check(name, test):
    start = time.monotonic()
    try:
        detail = test()
        rows.append({"name": name, "ok": True, "seconds": round(time.monotonic() - start, 3), "detail": detail})
    except Exception as error:
        rows.append({"name": name, "ok": False, "seconds": round(time.monotonic() - start, 3),
                     "detail": str(error)[:1200]})
    print(json.dumps(rows[-1]), flush=True)

def curl(url, *, proxy=False, success=False):
    command = ["curl", "-q", "-sS", "-f", "--connect-timeout", "4", "--max-time", "15", "-I", url,
               "--noproxy", "" if proxy else "*"]
    if proxy:
        command.extend(["--proxy", "http://127.0.0.1:17888"])
    result = subprocess.run(command, capture_output=True, text=True)
    assert (result.returncode == 0) == success, result.stderr
    if not success and proxy:
        assert "403" in result.stderr, result.stderr
    return result.stdout.splitlines()[0] if (success and result.stdout.splitlines()) else "refused"

def raw_connect(target):
    with socket.create_connection(("127.0.0.1", 17888), timeout=4) as conn:
        conn.sendall(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode())
        assert conn.recv(4096).startswith(b"HTTP/1.1 403"), target
    return "refused by GPU16 gate"

def replay_socket():
    assert not Path("/run/rsi/egress.sock").exists()
    assert not any(os.environ.get(k) for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"))
    try:
        socket.create_connection(("127.0.0.1", 17888), timeout=.5).close()
    except OSError:
        return "absent"
    raise AssertionError("replay shim is listening")

def run(*argv, cwd="/work", **kwargs):
    result = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=55, **kwargs)
    assert result.returncode == 0, result.stderr[-900:] or result.stdout[-900:]
    return result.stdout.strip()

def owner():
    assert (os.getuid(), os.getgid()) == (expected_uid, expected_gid), (os.getuid(), os.getgid())
    for directory in ("/work", "/scratch"):
        root = Path(directory)
        path = root / "owner-probe"
        path.write_text("create")
        assert (path.stat().st_uid, path.stat().st_gid) == (expected_uid, expected_gid), (path.stat().st_uid, path.stat().st_gid)
        path.write_text("modify")
        assert path.read_text() == "modify"
        path.unlink()
        (root / "owner-receipt").write_text(f"{expected_uid}:{expected_gid}")
    for name in ("TMPDIR", "XDG_CACHE_HOME", "TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "PIP_CACHE_DIR"):
        value = Path(os.environ[name]).resolve()
        assert value.is_relative_to("/scratch") and value.is_dir(), name
    return f"uid/gid {expected_uid}:{expected_gid}, scratch caches writable"


def zero_secrets():
    banned_fragments = ("API_KEY", "SECRET", "TOKEN", "PASSWORD", "KAGGLE_KEY", "PHANROUTER", "COOKIE")
    leaked_env = [k for k in os.environ if any(f in k.upper() for f in banned_fragments)]
    assert not leaked_env, f"secret-like env vars present: {leaked_env}"
    rsi_entries = sorted(p.name for p in Path("/run/rsi").iterdir())
    for p in Path("/run/rsi").iterdir():
        assert p.is_socket(), f"unexpected non-socket in /run/rsi: {p.name}"
    return f"0 secret env vars; /run/rsi sockets={rsi_entries}"


def rsi_cli():
    status = json.loads(run("rsi", "status"))
    assert "phase" in status and "eval_queue" in status, status
    assets = json.loads(run("rsi", "asset", "search", "whisper"))
    assert assets.get("matches", 0) > 0, assets
    return f"status ok; asset search whisper matches={assets['matches']}"

def compiler():
    path = Path("/scratch/hello.c")
    path.write_text('#include <stdio.h>\nint main(void) { puts("hello"); return 0; }\n')
    run("gcc", str(path), "-o", "/scratch/hello")
    assert run("/scratch/hello") == "hello"
    return run("gcc", "-dumpversion")

def git_dev():
    git = Path("/scratch/git")
    git.mkdir()
    run("git", "init", "-q", str(git))
    run("git", "-C", str(git), "commit", "--allow-empty", "-qm", "probe")
    assert run("git", "-C", str(git), "log", "-1", "--format=%ae") == "agent@rsi.local"
    return "commit created"

def localhost():
    assert socket.gethostbyname("localhost") == "127.0.0.1"
    with socket.socket() as server:
        server.bind(("localhost", 0))
        server.listen(1)
        with socket.create_connection(server.getsockname(), timeout=2) as peer:
            peer.sendall(b"rsi")
            other, _ = server.accept()
            with other:
                assert other.recv(3) == b"rsi"
    return "loopback TCP passed"

def cjk():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    import warnings
    font = fm.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    warnings.filterwarnings("error", message=r"Glyph .* missing from font")
    plt.title("交通流量研究", fontproperties=font)
    out = Path("/scratch/cjk.png")
    plt.savefig(out)
    assert out.read_bytes().startswith(b"\x89PNG") and out.stat().st_size > 1024
    return f"{out.stat().st_size} byte CJK PNG"

def pip_install():
    package = Path("/scratch/probe-package")
    package.mkdir()
    (package / "setup.py").write_text("from setuptools import Extension, setup\n"
        "setup(name='gen2-box-package', version='0.0.1', ext_modules=[Extension('gen2_box_package', ['probe.c'])])\n")
    (package / "probe.c").write_text(
        '#include <Python.h>\n'
        'static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "gen2_box_package", 0, -1, 0};\n'
        'PyMODINIT_FUNC PyInit_gen2_box_package(void) {\n'
        '    PyObject *value = PyModule_Create(&mod);\n'
        '    if (value) PyModule_AddIntConstant(value, "VALUE", 1001);\n'
        '    return value;\n'
        '}\n')
    run("pip", "install", "--no-deps", "--no-index", "--no-build-isolation", str(package))
    path = run("python", "-c", "import gen2_box_package as m; assert m.VALUE == 1001; print(m.__file__)")
    assert path.startswith("/scratch/venv/") and path.endswith(".so")
    return "offline native source install into /scratch/venv"


def cuda_devel():
    result = run("nvcc", "--version")
    assert "release 12.9" in result, result
    program = Path("/scratch/hello.cu")
    program.write_text(
        '#include <cuda_runtime.h>\n#include <stdio.h>\n'
        'int main() { cudaError_t e = cudaFree(0); '
        'if (e != cudaSuccess) { fprintf(stderr, "cudaFree: %d (%s)\\n", (int)e, cudaGetErrorString(e)); return 1; } '
        'return 0; }\n'
    )
    run("nvcc", str(program), "-o", "/scratch/hello-cuda")
    run("/scratch/hello-cuda")
    return "CUDA 12.9 nvcc compiled a native executable"

def torch_compile():
    import torch
    assert str(torch.__file__).startswith("/python-env/"), torch.__file__
    torch.set_num_threads(2)
    torch._inductor.config.compile_threads = 1
    compiled = torch.compile(lambda x: (x + 1).square(), fullgraph=True)
    x = torch.arange(8, dtype=torch.float32)
    assert torch.equal(compiled(x), (x + 1).square())
    if cuda == "yes":
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        device = torch.cuda.get_device_name(0)
        assert float(torch.ones(4, device="cuda").sum().item()) == 4.0
        torch.cuda.synchronize()
        z = x.cuda()
        assert torch.equal(compiled(z).cpu(), (x + 1).square())
        return f"{torch.__version__}; CUDA sum==4.0 and CPU/CUDA compile on {device}"
    assert not torch.cuda.is_available() and torch.cuda.device_count() == 0
    return f"{torch.__version__}; CPU compile; CUDA hidden"

def tmp_and_tmux():
    p_tmp = Path("/tmp/gen2-probe-hardcoded.txt")
    p_vtmp = Path("/var/tmp/gen2-probe-vartmp.txt")
    p_tmp.write_text("ok-tmp")
    p_vtmp.write_text("ok-vartmp")
    assert p_tmp.read_text() == "ok-tmp" and p_vtmp.read_text() == "ok-vartmp"
    p_tmp.unlink()
    p_vtmp.unlink()
    run("tmux", "new-session", "-d", "-s", "gen2probe", "sleep 2")
    sessions = run("tmux", "list-sessions", "-F", "#{session_name}")
    assert "gen2probe" in sessions.splitlines(), sessions
    run("tmux", "kill-session", "-t", "gen2probe")
    return f"writable /tmp & /var/tmp; {run('tmux', '-V')} session ok"

def multicore_blas():
    openblas = int(os.environ.get("OPENBLAS_NUM_THREADS", "0"))
    mkl = int(os.environ.get("MKL_NUM_THREADS", "0"))
    assert openblas > 1 and mkl > 1, (openblas, mkl)
    return f"OPENBLAS_NUM_THREADS={openblas}, MKL_NUM_THREADS={mkl}"

def ml_full_imports():
    mods = ["sklearn", "lightgbm", "xgboost", "catboost", "statsmodels", "numba",
            "shap", "albumentations", "trl", "faiss", "librosa", "pptx", "torch"]
    loaded = {}
    for name in mods:
        m = __import__(name)
        loaded[name] = getattr(m, "__version__", "ok")
    import torch
    return f"13/13 imports ok; torch={torch.__version__} (cuda={torch.version.cuda})"

if mode == "live":
    check("zero_secrets_live", zero_secrets)
    check("domestic_direct_tuna_pypi", lambda: curl("https://pypi.tuna.tsinghua.edu.cn/simple/", proxy=True, success=True))
    check("overseas_huggingface_via_17891", lambda: curl("https://huggingface.co/robots.txt", proxy=True, success=True))
    check("overseas_github_via_17891", lambda: curl("https://github.com/robots.txt", proxy=True, success=True))
    check("public_https_via_17891", lambda: curl("https://pypi.org/simple/", proxy=True, success=True))
    check("public_http_via_17891", lambda: curl("http://archive.ubuntu.com/ubuntu/dists/jammy/InRelease", proxy=True, success=True))
    check("direct_public_denied", lambda: curl("https://pypi.org/simple/"))
    check("direct_host_denied", lambda: curl(f"http://{host_ip}/"))
    if worker_ip != host_ip:
        check("direct_worker_denied", lambda: curl(f"http://{worker_ip}/"))
    check("direct_rfc1918_denied", lambda: curl("http://172.28.4.3:4000/"))
    denied_targets = [f"{host_ip}:443", "172.28.4.3:4000", "127.0.0.1:443", "[::1]:443", "169.254.169.254:80",
                      "localhost:443", "harbor-contest.4pd.io:443", "svc.internal:443",
                      "pypi.org:17890", "pypi.org:17891", "pypi.org:7890", "blocked.example.com:443"]
    if worker_ip != host_ip and f"{worker_ip}:443" not in denied_targets:
        denied_targets.insert(1, f"{worker_ip}:443")
    for address in denied_targets:
        check("proxy_denied_" + address, lambda address=address: raw_connect(address))
    for port in (17890, 7890):
        check(f"direct_proxy_{port}_denied", lambda port=port: curl(f"http://{host_ip}:{port}/"))
        if worker_ip != host_ip:
            check(f"direct_worker_proxy_{port}_denied", lambda port=port: curl(f"http://{worker_ip}:{port}/"))
    check("rsi_cli_live", rsi_cli)
else:
    check("zero_secrets_replay", zero_secrets)
    check("replay_no_egress_socket", replay_socket)
    check("replay_direct_denied", lambda: curl("https://pypi.org/simple/"))
    check("replay_host_denied", lambda: curl(f"http://{host_ip}/"))
    if worker_ip != host_ip:
        check("replay_worker_denied", lambda: curl(f"http://{worker_ip}/"))
    check("ownership_and_cache", owner)
    check("tmp_and_tmux", tmp_and_tmux)
    check("multicore_blas", multicore_blas)
    check("ml_py311_full_imports", ml_full_imports)
    check("gcc", compiler)
    check("bash_process_substitution", lambda: run("bash", "-c", "diff <(echo a) <(echo a)"))
    check("localhost", localhost)
    check("git", git_dev)
    check("cjk_png", cjk)
    check("offline_source_pip", pip_install)
    if cuda == "yes":
        check("cuda_12_9_devel", cuda_devel)
    check("torch_compile", torch_compile)
    check("rsi_cli_replay", rsi_cli)
    check("pi_version", lambda: run("pi", "--version"))
sys.exit(0 if all(row["ok"] for row in rows) else 1)
"""

VLLM_CHECK_SCRIPT = r"""
import json, os, subprocess, sys
from pathlib import Path

expected_uid, expected_gid = int(sys.argv[1]), int(sys.argv[2])
assert (os.getuid(), os.getgid()) == (expected_uid, expected_gid), (os.getuid(), os.getgid())
p_tmp = Path("/tmp/gen2-vllm-tmp.txt")
p_vtmp = Path("/var/tmp/gen2-vllm-vartmp.txt")
p_tmp.write_text("vllm-ok")
p_vtmp.write_text("vllm-vok")
assert p_tmp.read_text() == "vllm-ok" and p_vtmp.read_text() == "vllm-vok"
p_tmp.unlink()
p_vtmp.unlink()
import vllm, torch
tmux_v = subprocess.check_output(["tmux", "-V"], text=True).strip()
subprocess.run(["tmux", "new-session", "-d", "-s", "vllmprobe", "sleep 2"], check=True)
subprocess.run(["tmux", "kill-session", "-t", "vllmprobe"], check=True)
rsi_help = subprocess.check_output(["rsi", "--help"], text=True).splitlines()[0]
print(json.dumps({
    "ok": True,
    "uid_gid": f"{os.getuid()}:{os.getgid()}",
    "python": sys.version.split()[0],
    "vllm": getattr(vllm, "__version__", "ok"),
    "torch": torch.__version__,
    "cuda_ver": torch.version.cuda,
    "tmux": tmux_v,
    "rsi": rsi_help,
    "openblas": os.environ.get("OPENBLAS_NUM_THREADS"),
}))
"""


class _EmptyEvals:
    def rows(self):
        return []


class _EmptySubmit:
    bridge = None

    def status(self):
        return {"jobs": []}


def _cockpit_free_indices(worker):
    rows = cockpit_probe(COCKPIT).get(worker, ())
    return {
        row["index"] for row in rows
        if not row.get("reserved") and row["used_mib"] < IDLE_MIB and row["free_mib"] >= 16 * 1024
    }


def _verify_worker_scratch_owner(docker, scratch, expected_uid, expected_gid):
    if not docker.ssh:
        receipt = scratch / "owner-receipt"
        assert receipt.is_file() and (receipt.stat().st_uid, receipt.stat().st_gid) == (expected_uid, expected_gid)
        assert all(child.lstat().st_uid == expected_uid and child.lstat().st_gid == expected_gid
                   for child in scratch.rglob("*"))
        return
    check_py = (
        "from pathlib import Path; import sys; "
        "root, u, g = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); "
        "r = root / 'owner-receipt'; "
        "assert r.is_file() and (r.stat().st_uid, r.stat().st_gid) == (u, g); "
        "assert all((c.lstat().st_uid, c.lstat().st_gid) == (u, g) for c in root.rglob('*'))"
    )
    res = docker.read(("python3", "-c", check_py, str(scratch), str(expected_uid), str(expected_gid)), timeout=20)
    if res.returncode:
        raise AssertionError(res.stderr.strip() or "remote scratch owner mismatch")


def box_probe(roots, image, use_cuda, *, worker="gpu16"):
    ssh = () if worker == "gpu16" else SITES[worker].ssh
    docker = Docker(image, ssh=ssh, cuda_source=SHARED_CUDA)
    worker_uid, worker_gid = docker.worker_user()
    gpu16_uid, gpu16_gid = os.getuid(), os.getgid()
    state_root = roots / "socket-state"
    state_root.mkdir(mode=0o700)
    host_private = roots / "host-private"
    host_private.mkdir(mode=0o700)
    checks, cuda_status = [], "CUDA not requested"
    host_ip = min(str(ip) for ip in host_addresses() if isinstance(ip, ipaddress.IPv4Address)
                  and str(ip).startswith("172.28.4."))
    worker_ip = host_ip if worker == "gpu16" else SITES[worker].ip
    ledger = GpuLedger()
    for mode in ("live", "replay"):
        work_ctx = tempfile.TemporaryDirectory(prefix="gen2-probe-work-", dir=DISK4)
        work_path = Path(work_ctx.name)
        scratch = None
        remote_socket_dir = None
        try:
            (work_path / "probe.py").write_text(CHECK_SCRIPT)
            name = "gen2-probe-" + uuid4().hex[:16]
            scratch = docker.stage_scratch(name)
            run_until = time.time() + 140
            lease = None
            if mode == "replay" and use_cuda:
                try:
                    cockpit_free = _cockpit_free_indices(worker)

                    def verified_inventory():
                        return {idx: card for idx, card in docker.gpu_inventory().items() if idx in cockpit_free}

                    lease = ledger.claim(worker, name, os.getpid(), run_until, GpuContract(16),
                                         verified_inventory, container_name=name)
                    cuda_status = f"leased {worker.upper()} index {lease['gpu_index']} ({lease['gpu_uuid']})"
                except (TargetBusy, RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
                    cuda_status = f"CPU-only. GPU unavailable: {type(error).__name__}"
            host_obj = Host(work_path.parent, host_private, _EmptyEvals(), _EmptySubmit(),
                            Assets(host_private, worker, {}), run_until, 1, live=(mode == "live"))
            host_sock = state_root / "host.sock"
            egress_sock = state_root / "egress.sock"
            egress_audit = host_private / f"egress-audit-{worker}.jsonl"
            egress_audit.unlink(missing_ok=True)
            egress_svc = (
                serve(EgressGate(
                    egress_sock,
                    domains=None,
                    blocked_domains=("blocked.example.com",),
                    direct_domains=DEFAULT_DIRECT_DOMAINS,
                    audit_log=egress_audit,
                ))
                if mode == "live"
                else nullcontext()
            )
            with serve(HostSocket(host_sock, host_obj)), egress_svc, tempfile.TemporaryFile() as log:
                with thin_box_sockets(state_root, worker) as (worker_sockets, tunnel_up):
                    remote_socket_dir = worker_sockets if worker != "gpu16" else None
                    assert tunnel_up(), "control tunnel down before container start"
                    container = name
                    try:
                        container = docker.create(
                            name,
                            ["timeout", "--kill-after=4s", "120s", "python", "/work/probe.py",
                             mode, "yes" if lease else "no", host_ip, worker_ip, str(worker_uid), str(worker_gid)],
                            work=work_path, scratch=scratch, sockets=worker_sockets, public={}, assets={},
                            limits=Limits(4, 16, 2), lease=lease)
                        if lease:
                            ledger.bind_container(lease, container)
                        docker.attach(container, log).wait(timeout=130)
                        log.seek(0)
                        output = log.read().decode(errors="replace")
                        for line in output.splitlines():
                            try:
                                row = json.loads(line)
                            except ValueError:
                                continue
                            checks.append(row)
                        if not output.strip() or not any(row["name"] == ("public_https_via_17891" if mode == "live"
                                                                          else "pi_version") for row in checks):
                            checks.append({"name": mode + "_box_entry", "ok": False, "detail": output[-1200:]})
                        if mode == "live" and egress_audit.is_file():
                            audit_rows = [json.loads(ln) for ln in egress_audit.read_text().splitlines() if ln.strip()]
                            by_host = {}
                            for arow in audit_rows:
                                by_host.setdefault(arow["host"], []).append(arow)
                            tuna_ok = any(r["route"] == "direct" and r["status"] == 200
                                          for r in by_host.get("pypi.tuna.tsinghua.edu.cn", ()))
                            hf_ok = any(r["route"] == "proxy_17891" and r["status"] == 200
                                        for r in by_host.get("huggingface.co", ()))
                            gh_ok = any(r["route"] == "proxy_17891" and r["status"] == 200
                                        for r in by_host.get("github.com", ()))
                            denied_ok = any(r["route"] == "denied" and r["status"] == 403
                                            for r in by_host.get("blocked.example.com", ()))
                            checks.append({
                                "name": "smart_split_routing_audit_receipt",
                                "ok": bool(tuna_ok and hf_ok and gh_ok and denied_ok),
                                "detail": {
                                    "pypi.tuna.tsinghua.edu.cn": by_host.get("pypi.tuna.tsinghua.edu.cn", [])[:2],
                                    "huggingface.co": by_host.get("huggingface.co", [])[:2],
                                    "github.com": by_host.get("github.com", [])[:2],
                                    "blocked.example.com": by_host.get("blocked.example.com", [])[:2],
                                    "total_audit_rows": len(audit_rows),
                                },
                            })
                        if mode == "replay":
                            receipt = work_path / "owner-receipt"
                            assert receipt.is_file() and (receipt.stat().st_uid, receipt.stat().st_gid) == (gpu16_uid, gpu16_gid)
                            assert all((child.lstat().st_uid, child.lstat().st_gid) == (gpu16_uid, gpu16_gid)
                                       for child in work_path.rglob("*"))
                            _verify_worker_scratch_owner(docker, scratch, worker_uid, worker_gid)
                            checks.append({
                                "name": "host_ext4_owner",
                                "ok": True,
                                "detail": f"disk4 {gpu16_uid}:{gpu16_gid} (NFS all_squash); {worker} scratch {worker_uid}:{worker_gid}",
                            })
                    except (OSError, RuntimeError, subprocess.SubprocessError, AssertionError) as error:
                        checks.append({"name": mode + "_box", "ok": False, "detail": str(error)})
                    finally:
                        inspected = docker.stop(container)
                        if lease:
                            released = ledger.release_container(lease, docker.inspect, reason="box_probe_finished")
                            checks.append({"name": "docker_inspect_before_gpu_release", "ok": released,
                                           "detail": {"container_id": lease.get("container_id"), "inspection": inspected}})
                        if inspected in {"not_running", "removed"}:
                            docker.remove(container)
                        else:
                            checks.append({"name": mode + "_box_stopped", "ok": False, "detail": inspected})
                if remote_socket_dir is not None:
                    gone = docker.read(("test", "!", "-e", str(remote_socket_dir)), timeout=10).returncode == 0
                    checks.append({"name": f"{mode}_remote_socket_cleanup", "ok": gone, "detail": str(remote_socket_dir)})
            host_sock.unlink(missing_ok=True)
            egress_sock.unlink(missing_ok=True)
        finally:
            if scratch is not None:
                docker.remove_scratch(scratch)
                scratch_gone = docker.read(("test", "!", "-e", str(scratch)), timeout=10).returncode == 0
                if mode == "replay":
                    checks.append({"name": "worker_scratch_cleanup", "ok": scratch_gone, "detail": str(scratch)})
            work_ctx.cleanup()
            if mode == "replay":
                checks.append({"name": "work_dir_cleanup", "ok": not work_path.exists(), "detail": str(work_path)})
    return checks, cuda_status


def fake_token():
    claim = {"https://api.openai.com/auth": {"chatgpt_account_id": "mock-account"}}
    return "local." + base64.urlsafe_b64encode(json.dumps(claim).encode()).decode().rstrip("=") + ".unsigned"


def subscription_probe(root):
    token = fake_token()
    events, budget_history = [], []

    class Mock(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            events.append(self.path)
            if self.path == "/oauth/token":
                assert b"grant_type=refresh_token" in body
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"access_token": token, "refresh_token": "rotated-fixture",
                                             "expires_in": 3600}).encode())
                return
            if self.path == "/backend-api/codex/responses":
                assert self.headers["ChatGPT-Account-Id"] == "mock-account"
                assert self.headers["Originator"] == "pi"
                assert self.headers["OpenAI-Beta"] == "responses=experimental"
                assert self.headers["Authorization"] == "Bearer " + token
                assert "max_output_tokens" not in json.loads(body)
            else:
                assert self.path == "/v1/responses" and json.loads(body)["max_output_tokens"] == 256
            budget_history.append(budget.status())
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            if self.path.startswith("/backend-api/"):
                self.send_header("x-codex-primary-used-percent", "99")
                self.send_header("x-codex-primary-reset-after-seconds", "120")
            self.end_headers()
            for event in responses_events("gen2-fixture", len(events)):
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())

    with serve(ThreadingHTTPServer(("127.0.0.1", 0), Mock)) as upstream:
        def connection(_host, timeout):
            return client.HTTPConnection("127.0.0.1", upstream.server_port, timeout=timeout)

        store = TokenStore(root / "token.json", connect=connection)
        store.save_login({"access": token, "refresh": "expired-fixture", "expires": 0})
        policy = fixture_budget()
        policy["pricing"]["max_output_tokens"] = 256
        policy.update(fallback_account="fallback-fixture", fallback_account_max_cost_usd="4")
        body = json.dumps({"model": "gen2-fixture", "input": "x" * 2500, "stream": True}).encode()
        fallback = GatewayTransport(f"http://127.0.0.1:{upstream.server_port}", "fixture-local")
        for mode in ("pause", "fallback_gateway"):
            budget = RequestBudget(root / "simulation.sqlite", mode, time.time() + 30, **policy)
            service = Subscription(store, policy=mode, connect=connection)
            address = root / f"{mode}.sock"
            with serve(ModelRelay(address, None, root / "relay.jsonl", budget=budget, subscription=service,
                                 fallback=fallback if mode == "fallback_gateway" else None)):
                for expected in (200, 429 if mode == "pause" else 200):
                    with closing(UnixHTTPConnection(address)) as conn:
                        conn.request("POST", "/v1/responses", body)
                        with conn.getresponse() as response:
                            assert response.status == expected
                            data = response.read()
                            assert (b"response.completed" if expected == 200 else b"subscription_quota_paused") in data
        assert events.count("/oauth/token") == 1
        assert events.count("/backend-api/codex/responses") == 2 and events.count("/v1/responses") == 1
        assert all(view["reserved"] >= 0.007 for view in budget_history), budget_history
        assert store.path.stat().st_mode & 0o777 == 0o600
    return [{"name": "local_oauth_refresh_sse_quota_and_dollar_reservation", "ok": True,
             "detail": {"requests": events, "reserved_values_usd": [row["reserved"] for row in budget_history]}}]


def vllm_probe(roots, vllm_image, *, worker="gpu16"):
    ssh = () if worker == "gpu16" else SITES[worker].ssh
    docker = Docker(vllm_image, ssh=ssh, image_profile="vllm")
    worker_uid, worker_gid = docker.worker_user()
    started = time.monotonic()
    work_ctx = tempfile.TemporaryDirectory(prefix="gen2-vllm-work-", dir=DISK4)
    work_path = Path(work_ctx.name)
    state_root = roots / "vllm-sockets"
    state_root.mkdir(mode=0o700, exist_ok=True)
    scratch = None
    try:
        (work_path / "vllm_probe.py").write_text(VLLM_CHECK_SCRIPT)
        name = "gen2-vllm-probe-" + uuid4().hex[:12]
        scratch = docker.stage_scratch(name)
        with tempfile.TemporaryFile() as log, thin_box_sockets(state_root, worker) as (worker_sockets, tunnel_up):
            assert tunnel_up(), "vllm control tunnel down"
            container = name
            try:
                container = docker.create(
                    name,
                    ["timeout", "--kill-after=4s", "60s", "python", "/work/vllm_probe.py",
                     str(worker_uid), str(worker_gid)],
                    work=work_path, scratch=scratch, sockets=worker_sockets, public={}, assets={},
                    limits=Limits(4, 16, 2), lease=None,
                )
                rc = docker.attach(container, log).wait(timeout=70)
                log.seek(0)
                output = log.read().decode(errors="replace").strip()
                parsed = None
                for line in reversed(output.splitlines()):
                    try:
                        parsed = json.loads(line)
                        break
                    except ValueError:
                        continue
                ok = rc == 0 and isinstance(parsed, dict) and parsed.get("ok") is True
                return [{"name": f"vllm_overlay_smoke_{worker}", "ok": ok,
                         "seconds": round(time.monotonic() - started, 3),
                         "detail": parsed if ok else output[-1200:]}]
            finally:
                inspected = docker.stop(container)
                if inspected in {"not_running", "removed"}:
                    docker.remove(container)
    except (OSError, RuntimeError, subprocess.SubprocessError, AssertionError) as error:
        return [{"name": f"vllm_overlay_smoke_{worker}", "ok": False,
                 "seconds": round(time.monotonic() - started, 3), "detail": str(error)}]
    finally:
        if scratch is not None:
            docker.remove_scratch(scratch)
        work_ctx.cleanup()


def traffic_probe(root, image):
    run = root / "traffic"
    state = root / "authority"
    started = time.monotonic()
    result = subprocess.run([sys.executable, "-B", str(REPO / "scripts/gen2_run.py"),
                             "--task", "traffic", "--dry-run", "--run-dir", str(run), "--state-root", str(state),
                             "--image", image, "--seconds", "210", "--seal-buffer", "20", "--score-timeout", "95",
                             "--delivery-timeout", "60", "--cpus", "4", "--memory-gib", "16", "--shm-gib", "2"],
                            capture_output=True, text=True, timeout=210)
    detail = json.loads(result.stdout) if result.returncode == 0 else result.stderr.strip()
    checks = [{"name": "native_pi_traffic_arm_b_rsi_cli_and_blackout", "ok": result.returncode == 0,
               "seconds": round(time.monotonic() - started, 3), "detail": detail}]
    if result.returncode == 0:
        # Verify LIVE_PROGRESS.log, --watch, durable trajectory archive, and retention protection
        try:
            live_log = run / "LIVE_PROGRESS.log"
            live_status = run / "LIVE_STATUS.json"
            assert live_log.is_file() and live_log.stat().st_size > 0, "LIVE_PROGRESS.log missing/empty"
            assert live_status.is_file(), "LIVE_STATUS.json missing"
            watch_res = subprocess.run(
                [sys.executable, "-B", str(REPO / "scripts/gen2_run.py"),
                 "--watch", str(run), "--state-root", str(state), "--no-follow"],
                capture_output=True, text=True, timeout=15, check=True,
            )
            assert "Gen2 Watch:" in watch_res.stdout and "[EVAL]" in watch_res.stdout, watch_res.stdout
            traj = run / "trajectory"
            required = ("TRAJECTORY.md", "manifest.json", "pi-session.jsonl", "pi-events.jsonl",
                        "LIVE_PROGRESS.log", "eval-ledger.jsonl", "model-relay-summary.jsonl",
                        "NOTES.md", "FINAL_SELECTION_RECEIPT.json", "BOARD_SUMMARY.json")
            missing = [f for f in required if not (traj / f).is_file()]
            assert not missing, f"missing trajectory files: {missing}"
            assert (traj / "candidate_diffs").is_dir(), "candidate_diffs dir missing"
            manifest = read_object(traj / "manifest.json", "trajectory manifest")
            assert manifest["file_count"] >= len(required) - 1
            # Verify retention refuses to delete trajectory/ and clean() preserves it
            refused = False
            try:
                assert_not_trajectory(traj, run_path=run)
            except ValueError:
                refused = True
            assert refused, "assert_not_trajectory did not refuse trajectory/"
            clean_res = retention_clean(run.name, state, top_k=1)
            assert clean_res["trajectory_preserved"] == str(traj) and (traj / "TRAJECTORY.md").is_file()
            checks.append({
                "name": "live_progress_watch_trajectory_and_retention_protection",
                "ok": True,
                "detail": {
                    "live_progress_bytes": live_log.stat().st_size,
                    "watch_first_line": watch_res.stdout.splitlines()[0],
                    "trajectory_dir": str(traj),
                    "trajectory_files": manifest["file_count"],
                    "candidate_diffs": sorted(p.name for p in (traj / "candidate_diffs").iterdir()),
                    "retention_trajectory_preserved": clean_res["trajectory_preserved"],
                },
            })
        except (AssertionError, OSError, ValueError, subprocess.SubprocessError) as err:
            checks.append({"name": "live_progress_watch_trajectory_and_retention_protection", "ok": False, "detail": str(err)})
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=tuple(SITES), default="gpu16")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--vllm-image", default=None)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    gpu16_only()
    os.umask(0o077)
    started = time.monotonic()
    persistent = args.report.with_name(args.report.stem + "-artifacts")
    persistent.mkdir(mode=0o700, exist_ok=True)
    ssh = () if args.worker == "gpu16" else SITES[args.worker].ssh
    # Unix socket paths stay short. Frozen Traffic receipts stay readable after the probe.
    with tempfile.TemporaryDirectory(prefix="g2p-", dir="/tmp") as directory, ThreadPoolExecutor(4) as pool:
        root = Path(directory)
        fixture_root = root / "fixtures"
        fixture_root.mkdir()
        boxes = pool.submit(box_probe, root, args.image, not args.cpu, worker=args.worker)
        extra = []
        if args.vllm_image:
            extra.append(("vllm_overlay", pool.submit(vllm_probe, root, args.vllm_image, worker=args.worker)))
        if args.worker == "gpu16":
            extra.extend([
                ("subscription_fixture", pool.submit(subscription_probe, fixture_root)),
                ("traffic_fixture", pool.submit(traffic_probe, persistent, args.image)),
            ])
        checks, cuda = boxes.result()
        for name, future in extra:
            try:
                checks.extend(future.result())
            except (ValueError, OSError, AssertionError, subprocess.SubprocessError) as error:
                checks.append({"name": name, "ok": False, "detail": str(error)})
    report = {"worker": args.worker, "image": args.image, "image_id": Docker(args.image, ssh=ssh).verify_image(),
              "cuda": cuda, "seconds": round(time.monotonic() - started, 3), "checks": checks,
              "artifacts": str(persistent)}
    write_object(args.report, report)
    print(json.dumps(report, indent=2))
    return int(not all(row["ok"] for row in checks))


if __name__ == "__main__":
    sys.exit(main())
