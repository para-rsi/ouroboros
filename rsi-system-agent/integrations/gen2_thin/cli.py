#!/usr/bin/python3
"""Submit work and read run status from the Gen 2 host."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import re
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
        with sock.makefile("rb") as stream:
            result = json.loads(stream.readline(4 * 1024 * 1024))
    if raise_on_error and ("error" in result or result.get("ok") is False):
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


def main():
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
    sub.add_parser("status")
    inbox = sub.add_parser("inbox")
    inbox.add_argument("--all", action="store_true", dest="include_all")
    inbox.add_argument("--ack", dest="note_id", default=None)
    inbox.add_argument("--ack-all", action="store_true")
    dr = sub.add_parser("dr").add_subparsers(dest="action", required=True)
    dr_sub = dr.add_parser("submit")
    dr_sub.add_argument("topic")
    dr_sub.add_argument("--provider", default="auto", choices=("auto", "both", "gemini", "chatgpt", "gemini_dr", "chatgpt_dr", "chatgpt_pro"))
    dr.add_parser("status").add_argument("job_id")
    dr.add_parser("list")
    env_cmd = sub.add_parser("env").add_subparsers(dest="action", required=True)
    env_cmd.add_parser("freeze")
    gpu = sub.add_parser("gpu")
    gpu.add_argument("--switch", metavar="UUID_OR_CPU")
    gpu.add_argument("--stage", choices=("cpu", "gpu"))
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
    asset_req.add_argument("--apply", choices=("next", "now"), default="next")
    asset_req.add_argument("--reattach", action="store_true")
    args = vars(parser.parse_args())
    command = args.pop("command")
    action = args.pop("action", None)
    if command == "env" and action == "freeze":
        result = _local_env_freeze()
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if command == "inbox":
        if args.get("note_id") or args.get("ack_all"):
            operation = "inbox.ack"
        else:
            operation = "inbox.list"
    else:
        operation = f"{command}.{action}" if action else command
    try:
        if operation == "eval.wait":
            while True:
                result = call("eval.status", args, raise_on_error=False)
                if result.get("ok") is False or "error" in result:
                    break
                if result["state"] not in ("queued", "running"):
                    break
                time.sleep(0.5)
        else:
            result = call(operation, args, raise_on_error=False)
    except OSError as error:
        err_doc = {"ok": False, "error_code": "host_socket_error", "message": str(error)}
        print(json.dumps(err_doc, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False))
    if result.get("ok") is False or "error" in result:
        return 1
    return int(result.get("state") in ("error", "timeout", "cancelled"))


if __name__ == "__main__":
    raise SystemExit(main())
