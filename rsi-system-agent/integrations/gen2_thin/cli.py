#!/usr/bin/python3
"""Submit work and read run status from the Gen 2 host."""
import argparse
import json
from pathlib import Path
import socket
import time


def call(operation, data, path="/run/rsi/host.sock"):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(60)
        sock.connect(str(path))
        payload = json.dumps({"operation": operation, "data": data}).encode()
        sock.sendall(payload + b"\n")
        with sock.makefile("rb") as stream:
            result = json.loads(stream.readline(4 * 1024 * 1024))
    if "error" in result:
        raise ValueError(result["error"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("eval").add_subparsers(dest="action", required=True)
    submit = ev.add_parser("submit")
    for name in ("artifact", "entry", "oof", "test-pred", "note"):
        submit.add_argument("--" + name, required=name in ("artifact", "entry"))
    for name in ("status", "wait", "cancel"):
        ev.add_parser(name).add_argument("id")
    submission = sub.add_parser("submit")
    submission.add_argument("--candidate", required=True)
    submission.add_argument("--kind", required=True, choices=("mid", "final"))
    sub.add_parser("status")
    gpu = sub.add_parser("gpu")
    gpu.add_argument("--switch", metavar="UUID_OR_CPU")
    gpu.add_argument("--stage", choices=("cpu", "gpu"))
    help_request = sub.add_parser("help")
    help_request.add_argument("--reason", required=True)
    help_request.add_argument("--blocking", action="store_true")
    help_request.add_argument("--timeout-sec", type=int, default=300)
    if Path("/run/rsi/egress.sock").is_socket():
        search = sub.add_parser("search")
        search.add_argument("--query", required=True)
        search.add_argument("--provider", choices=("tavily", "serper"), required=True)
    asset = sub.add_parser("asset").add_subparsers(dest="action", required=True)
    asset.add_parser("search").add_argument("query", nargs="?", default="")
    asset_req = asset.add_parser("request")
    asset_req.add_argument("asset_id")
    asset_req.add_argument("--apply", choices=("next", "now"), default="next")
    asset_req.add_argument("--reattach", action="store_true")
    args = vars(parser.parse_args())
    command = args.pop("command")
    action = args.pop("action", None)
    operation = f"{command}.{action}" if action else command
    try:
        if operation == "eval.wait":
            while True:
                result = call("eval.status", args)
                if result["state"] not in ("queued", "running"):
                    break
                time.sleep(0.5)
        else:
            result = call(operation, args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"rsi: {error}\n")
    print(json.dumps(result, ensure_ascii=False))
    return int(result.get("state") in ("error", "timeout", "cancelled"))


if __name__ == "__main__":
    raise SystemExit(main())
