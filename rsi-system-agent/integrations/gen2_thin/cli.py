#!/usr/bin/python3
"""Submit work and read run status from the Gen 2 host."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import re
import signal
import socket
import sys
import sysconfig
import time

BASE_SKIP_NAMES = frozenset({"pip", "setuptools", "wheel", "distribute", "pkg-resources"})


def call(operation, data, path="/run/rsi/host.sock", *, raise_on_error=True):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(90)
        sock.connect(str(path))
        payload = json.dumps({"operation": operation, "data": data}).encode()
        sock.sendall(payload + b"\n")
        if operation in ("eval.submit", "asset.request"):
            # Host verification and copying can take up to 600 seconds.
            sock.settimeout(630)
        if operation == "batch_llm.run":
            # The Host bounds each request and the round deadline.
            sock.settimeout(None)
        with sock.makefile("rb") as stream:
            raw = stream.readline(4 * 1024 * 1024)
    if not raw:
        raise OSError("empty response from host socket")
    try:
        result = json.loads(raw)
    except ValueError as exc:
        raise OSError(f"invalid JSON from host socket: {exc}") from None
    if not isinstance(result, dict):
        raise OSError(f"invalid response from host socket: expected JSON object, got {type(result).__name__}")
    if raise_on_error and (result.get("error") or result.get("ok") is False):
        raise ValueError(result.get("error") or result.get("message") or result.get("error_code") or "host error")
    return result


def _local_env_freeze():
    def norm(name):
        return re.sub(r"[-_.]+", "-", str(name or "").strip()).lower()

    def is_local_editable(dist):
        try:
            raw = dist.read_text("direct_url.json")
        except OSError:
            return False
        if not raw:
            return False
        try:
            doc = json.loads(raw)
        except ValueError:
            return False
        if not isinstance(doc, dict):
            return False
        di = doc.get("dir_info")
        url = str(doc.get("url") or "")
        if isinstance(di, dict) and di.get("editable") is True:
            return True
        if url.startswith("file://") and ("/scratch/" in url or "/tmp/" in url):
            return True
        return False

    def scan(dirs):
        found = {}
        valid = [str(p) for p in dirs if Path(p).is_dir()]
        if not valid:
            return found
        for dist in importlib.metadata.distributions(path=valid):
            name = dist.metadata.get("Name") if dist.metadata else None
            ver = dist.version
            if name and ver:
                found[norm(name)] = (str(name).strip(), str(ver).strip(), is_local_editable(dist))
        return found

    venv_dirs = []
    venv_root = Path("/scratch/venv")
    if venv_root.is_dir():
        venv_dirs.extend(venv_root.glob("lib/python*/site-packages"))
    if not venv_dirs:
        for key in ("purelib", "platlib"):
            p = Path(sysconfig.get_path(key))
            if p.is_dir():
                venv_dirs.append(p)
    base_dirs = []
    for root in (Path("/python-env"), Path("/opt/ml-runtime")):
        if root.is_dir():
            base_dirs.extend(root.glob("lib/python*/site-packages"))
    base = scan(base_dirs)
    venv = scan(venv_dirs)
    lines = []
    for key, (name, ver, editable) in sorted(venv.items()):
        if key in BASE_SKIP_NAMES or editable:
            continue
        if key in base and base[key][1] == ver:
            continue
        lines.append(f"{name}=={ver}")
    dest = Path("/work/.gen2/extra-requirements.txt")
    dest.parent.mkdir(parents=True, exist_ok=True)
    header = "# Auto-frozen extra packages installed in /scratch/venv beyond base runtime\n"
    dest.write_text(header + "".join(f"{line}\n" for line in lines), encoding="utf-8")
    return {"ok": True, "path": str(dest), "count": len(lines), "packages": lines}


def _split_csv_list(items):
    out = []
    for raw in items or ():
        for part in str(raw).split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out


def _send_cancel_with_retry(job_id, sock_path, *, attempts=3, backoff=0.2):
    for i in range(attempts):
        try:
            resp = call("gpu.cancel", {"job_id": job_id}, path=sock_path, raise_on_error=False)
            if resp.get("ok") is True:
                return True
        except OSError:
            pass
        if i + 1 < attempts:
            time.sleep(backoff)
    return False


def _run_and_wait_gpu_job(args, sock_path, *, detach=False, poll_interval=0.4):
    cancel_requested = [False]
    cancel_acked = [False]
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(_signum, _frame):
        cancel_requested[0] = True

    installed = False
    try:
        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)
        installed = True
    except ValueError:
        pass

    job_id = None
    offset = 0
    last_char = "\n"
    result = None
    try:
        try:
            submitted = call("gpu.run", args, path=sock_path, raise_on_error=False)
        except KeyboardInterrupt:
            cancel_requested[0] = True
            print(json.dumps({"ok": False, "error_code": "cancelled", "message": "interrupted during submit"}, ensure_ascii=False))
            return 130
        except OSError as error:
            print(json.dumps({"ok": False, "error_code": "host_socket_error", "message": str(error)}, ensure_ascii=False))
            return 130 if cancel_requested[0] else 1

        if submitted.get("ok") is False or "error" in submitted:
            print(json.dumps(submitted, ensure_ascii=False))
            return 130 if cancel_requested[0] else 1

        job_id = submitted["job_id"]
        if cancel_requested[0]:
            cancel_acked[0] = _send_cancel_with_retry(job_id, sock_path)
            if detach:
                print(json.dumps({"ok": False, "job_id": job_id, "state": "cancelled", "error_code": "cancelled"}, ensure_ascii=False))
                return 130
        elif detach:
            print(json.dumps(submitted, ensure_ascii=False))
            return 0

        while True:
            if cancel_requested[0] and not cancel_acked[0]:
                cancel_acked[0] = _send_cancel_with_retry(job_id, sock_path)
            try:
                result = call(
                    "gpu.status",
                    {"job_id": job_id, "log_offset": offset, "log_max_bytes": 65536},
                    path=sock_path,
                    raise_on_error=False,
                )
            except KeyboardInterrupt:
                cancel_requested[0] = True
                continue
            except OSError as error:
                if last_char != "\n":
                    sys.stdout.write("\n")
                print(json.dumps({"ok": False, "error_code": "host_socket_error", "message": str(error)}, ensure_ascii=False))
                return 130 if cancel_requested[0] else 1
            if "state" not in result:
                if last_char != "\n":
                    sys.stdout.write("\n")
                print(json.dumps(result, ensure_ascii=False))
                return 130 if cancel_requested[0] else 1
            chunk = result.get("log_chunk") or ""
            next_off = int(result.get("next_log_offset", offset))
            if chunk:
                sys.stdout.write(chunk)
                sys.stdout.flush()
                last_char = chunk[-1]
                offset = next_off
            state = result.get("state")
            if state not in ("queued", "running"):
                # Drain any remaining log chunks via RPC until log_eof (works for >64 KiB outputs too).
                drain_iters = 0
                while not result.get("log_eof", True) and drain_iters < 256:
                    drain_iters += 1
                    try:
                        more = call(
                            "gpu.status",
                            {"job_id": job_id, "log_offset": offset, "log_max_bytes": 65536},
                            path=sock_path,
                            raise_on_error=False,
                        )
                    except OSError as error:
                        if last_char != "\n":
                            sys.stdout.write("\n")
                        print(
                            json.dumps(
                                {
                                    "ok": False,
                                    "job_id": job_id,
                                    "error_code": "host_socket_error",
                                    "message": str(error),
                                },
                                ensure_ascii=False,
                            )
                        )
                        return 130 if cancel_requested[0] else 1
                    if "state" not in more:
                        if last_char != "\n":
                            sys.stdout.write("\n")
                        print(json.dumps(more, ensure_ascii=False))
                        return 130 if cancel_requested[0] else 1
                    tail = more.get("log_chunk") or ""
                    if tail:
                        sys.stdout.write(tail)
                        sys.stdout.flush()
                        last_char = tail[-1]
                        offset = int(more.get("next_log_offset", offset + len(tail)))
                    result = more
                    if not tail:
                        break
                break
            time.sleep(poll_interval)
    finally:
        if installed:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)

    if last_char != "\n":
        sys.stdout.write("\n")
    cleanup_ok = result.get("cleanup_verified", True) is True
    state = result.get("state")
    summary = {
        "ok": (state == "succeeded") and cleanup_ok and (not cancel_requested[0]),
        "job_id": result.get("job_id"),
        "state": state,
        "exit_code": result.get("exit_code"),
        "error_code": result.get("error_code"),
        "message": result.get("message"),
        "cleanup_verified": cleanup_ok,
        "cleanup_warnings": result.get("cleanup_warnings") or [],
        "attempts": result.get("attempts") or [],
    }
    if result.get("latest_pool_snapshot") is not None:
        summary["latest_pool_snapshot"] = result["latest_pool_snapshot"]
    print(json.dumps(summary, ensure_ascii=False))
    if not cleanup_ok:
        return 1
    if cancel_requested[0] or state == "cancelled":
        return 130
    if state == "succeeded":
        return 0
    if state == "timeout":
        return 124
    ec = result.get("exit_code")
    if isinstance(ec, int) and ec > 0:
        return ec
    return 1


def main(argv=None, *, sock_path="/run/rsi/host.sock"):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("eval").add_subparsers(dest="action", required=True)
    submit = ev.add_parser("submit")
    for name in ("artifact", "entry", "oof", "test-pred", "note"):
        submit.add_argument("--" + name, required=name in ("artifact", "entry"))
    for name in ("status", "wait", "cancel"):
        ev.add_parser(name).add_argument("id")
    ev.add_parser("list")
    submission = sub.add_parser("submit")
    submission.add_argument("--candidate", required=True)
    submission.add_argument("--kind", required=True, choices=("mid", "final"))
    wait_plat = sub.add_parser(
        "wait-platform",
        help="Pause container with zero LLM calls until active platform submission(s) settle",
    )
    wait_plat.add_argument("--ref", action="append", dest="refs", default=None)
    wait_plat.add_argument("--job-id", action="append", dest="job_ids", default=None)
    wait_plat.add_argument("--mode", choices=("any", "all"), default="any")
    wait_plat.add_argument("--timeout-sec", "--timeout-seconds", dest="timeout_seconds", type=int, default=None)
    sub.add_parser("status").add_argument("--full", action="store_true", help="Include full submission history and diagnostics")
    inbox = sub.add_parser("inbox")
    inbox.add_argument("--all", action="store_true", dest="include_all")
    inbox.add_argument("--ack", dest="note_id", default=None)
    inbox.add_argument("--ack-all", action="store_true")
    dr = sub.add_parser("dr").add_subparsers(dest="action", required=True)
    dr_sub = dr.add_parser("submit")
    dr_sub.add_argument("topic")
    providers = "auto|chatgpt_dr|chatgpt_pro|gemini_dr|gemini_chat"
    dr_sub.add_argument("--provider", default="auto", metavar=providers)
    dr_sub.add_argument("--keep-open", action="store_true")
    dr_sub.add_argument("--model", help=argparse.SUPPRESS)
    dr_sub.add_argument("--conversation-url")
    dr_finish = dr.add_parser("finish")
    dr_finish.add_argument("job_id_or_url")
    dr_finish.add_argument("--model", help=argparse.SUPPRESS)
    dr_finish.add_argument("--provider", default="auto", metavar=providers)
    dr.add_parser("status").add_argument("job_id")
    dr.add_parser("list")
    env_cmd = sub.add_parser("env").add_subparsers(dest="action", required=True)
    env_cmd.add_parser("freeze")
    gpu = sub.add_parser("gpu")
    gpu.add_argument("--switch", metavar="UUID_OR_CPU")
    gpu.add_argument("--stage", choices=("cpu", "gpu"))
    gpu_sub = gpu.add_subparsers(dest="action", required=False)
    gpu_probe = gpu_sub.add_parser("probe")
    gpu_probe.add_argument("--need-gb", "--mem-gib", dest="need_gb", type=float, default=0.0)
    gpu_probe.add_argument("--reserve-gb", type=float, default=None)
    gpu_probe.add_argument("--max-gb", type=float, default=None)
    gpu_probe.add_argument("--allow-active-share", action="store_true")
    gpu_probe.add_argument("--allow-idle-serving", action="store_true", default=None)
    gpu_probe.add_argument("--no-allow-idle-serving", action="store_false", dest="allow_idle_serving")
    gpu_probe.add_argument("--allow-self-share", action="store_true", default=None)
    gpu_probe.add_argument("--no-allow-self-share", action="store_false", dest="allow_self_share")
    gpu_probe.add_argument("--allow-other-share", action="store_true", default=None)
    gpu_probe.add_argument("--no-allow-other-share", action="store_false", dest="allow_other_share")
    gpu_probe.add_argument("--hosts", action="append", default=None)
    gpu_probe.add_argument("--exclude-gpu", action="append", dest="exclude_gpus", default=None)
    gpu_probe.add_argument("--table", action="store_true")
    gpu_run = gpu_sub.add_parser("run")
    gpu_run.add_argument("--need-gb", "--mem-gib", dest="need_gb", type=float, required=True)
    gpu_run.add_argument("--reserve-gb", type=float, default=None)
    gpu_run.add_argument("--max-gb", type=float, default=None)
    gpu_run.add_argument("--timeout-sec", type=int, default=1800)
    gpu_run.add_argument("--max-retries", type=int, default=2)
    gpu_run.add_argument("--allow-active-share", action="store_true")
    gpu_run.add_argument("--allow-idle-serving", action="store_true", default=None)
    gpu_run.add_argument("--no-allow-idle-serving", action="store_false", dest="allow_idle_serving")
    gpu_run.add_argument("--allow-self-share", action="store_true", default=None)
    gpu_run.add_argument("--no-allow-self-share", action="store_false", dest="allow_self_share")
    gpu_run.add_argument("--allow-other-share", action="store_true", default=None)
    gpu_run.add_argument("--no-allow-other-share", action="store_false", dest="allow_other_share")
    gpu_run.add_argument("--hosts", action="append", default=None)
    gpu_run.add_argument("--exclude-gpu", action="append", dest="exclude_gpus", default=None)
    gpu_run.add_argument("--resume-cmd", default=None)
    gpu_run.add_argument("--detach", action="store_true")
    gpu_run.add_argument("cmd", nargs=argparse.REMAINDER)
    gpu_sub.add_parser("status").add_argument("job_id")
    gpu_sub.add_parser("cancel").add_argument("job_id")
    gpu_sub.add_parser("list")
    help_request = sub.add_parser("help")
    help_request.add_argument("--reason", required=True)
    help_request.add_argument("--blocking", action="store_true")
    help_request.add_argument("--timeout-sec", type=int, default=300)
    finish_cmd = sub.add_parser("finish")
    finish_cmd.add_argument("--reason", default="")
    search = sub.add_parser("search")
    search.add_argument("--query", required=True)
    search.add_argument("--provider", choices=("tavily", "serper"), required=True)
    fetch_cmd = sub.add_parser("fetch")
    fetch_cmd.add_argument("url")
    fetch_cmd.add_argument("--max-chars", type=int, default=12000)
    paper_cmd = sub.add_parser("paper")
    paper_cmd.add_argument("--query", default="")
    paper_cmd.add_argument("--citations-of", dest="citations_of", default=None)
    paper_cmd.add_argument("--limit", type=int, default=8)
    paper_cmd.add_argument("--sort", choices=("relevance", "date", "citations"), default="relevance")
    paper_cmd.add_argument("--year-from", dest="year_from", type=int, default=None)
    asset = sub.add_parser("asset").add_subparsers(dest="action", required=True)
    asset.add_parser("search").add_argument("query", nargs="?", default="")
    asset_req = asset.add_parser("request")
    asset_req.add_argument("asset_id")
    asset_req.add_argument("--source")
    asset_req.add_argument("--kind", choices=("model", "dataset"))
    asset_req.add_argument("--kaggle-ref")
    asset_req.add_argument("--apply", choices=("next", "now"), default="next")
    asset_req.add_argument("--reattach", action="store_true")
    batch = sub.add_parser("batch-llm").add_subparsers(dest="action", required=True)
    batch.add_parser("status")
    batch_run = batch.add_parser("run")
    batch_run.add_argument("--input", required=True)
    batch_run.add_argument("--output", required=True)
    batch_run.add_argument("--system", default="")
    batch_run.add_argument("--temperature", type=float, default=0.0)
    batch_run.add_argument("--max-tokens", type=int, default=512)
    batch_run.add_argument("--json-mode", action="store_true")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    action = args.pop("action", None)
    if command == "env" and action == "freeze":
        result = _local_env_freeze()
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if command == "gpu" and action in ("probe", "run", "status", "cancel", "list"):
        args.pop("switch", None)
        args.pop("stage", None)
        if action in ("probe", "run"):
            if args.get("hosts") is not None:
                args["hosts"] = _split_csv_list(args["hosts"])
            if args.get("exclude_gpus") is not None:
                args["exclude_gpus"] = _split_csv_list(args["exclude_gpus"])
        if action == "run":
            cmd = list(args.get("cmd") or ())
            if cmd and cmd[0] == "--":
                cmd = cmd[1:]
            if not cmd:
                err_doc = {"ok": False, "error_code": "missing_command", "message": "rsi gpu run requires a command after --"}
                print(json.dumps(err_doc, ensure_ascii=False))
                return 2
            args["cmd"] = cmd
            detach = bool(args.pop("detach", False))
            return _run_and_wait_gpu_job(args, sock_path, detach=detach)
        table_only = bool(args.pop("table", False)) if action == "probe" else False
        try:
            result = call(f"gpu.{action}", args, path=sock_path, raise_on_error=False)
        except OSError as error:
            print(json.dumps({"ok": False, "error_code": "host_socket_error", "message": str(error)}, ensure_ascii=False))
            return 1
        if table_only and result.get("ok") is not False and "table" in result:
            print(result["table"])
            return 0
        print(json.dumps(result, ensure_ascii=False))
        if result.get("ok") is False or "error" in result:
            return 1
        return int(result.get("state") in ("error", "failed", "timeout", "cancelled"))
    if command == "inbox":
        if args.get("note_id") or args.get("ack_all"):
            operation = "inbox.ack"
        else:
            operation = "inbox.list"
    elif command == "wait-platform":
        operation = "platform.wait"
        if args.get("refs") is not None:
            args["refs"] = _split_csv_list(args["refs"])
        if args.get("job_ids") is not None:
            args["job_ids"] = _split_csv_list(args["job_ids"])
    elif command == "dr" and action in {"submit", "finish"}:
        operation = f"dr.{action}"
        if args["model"] is None:
            args.pop("model")
    elif command == "batch-llm":
        operation = f"batch_llm.{action}"
    else:
        operation = f"{command}.{action}" if action else command
    try:
        if operation == "status":
            result = call("status", {"compact": not args["full"]}, path=sock_path, raise_on_error=False)
        elif operation == "eval.wait":
            while True:
                result = call("eval.status", args, path=sock_path, raise_on_error=False)
                if result.get("ok") is False or "error" in result:
                    break
                if result["state"] not in ("queued", "running"):
                    break
                time.sleep(0.5)
        else:
            result = call(operation, args, path=sock_path, raise_on_error=False)
    except OSError as error:
        err_doc = {"ok": False, "error_code": "host_socket_error", "message": str(error)}
        print(json.dumps(err_doc, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False))
    if result.get("ok") is False or result.get("error"):
        return 1
    return int(result.get("state") in ("error", "timeout", "cancelled"))


if __name__ == "__main__":
    raise SystemExit(main())
