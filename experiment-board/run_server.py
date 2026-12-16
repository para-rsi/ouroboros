#!/usr/bin/env python3
"""CLI and systemd entry point for RSI Experiment Board."""

from __future__ import annotations

import argparse
import dataclasses
import signal
import sys
import threading

from board.config import BoardConfig
from board.server import create_server


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RSI Experiment Board web server")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--roots")
    p.add_argument("--cockpit-url")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = BoardConfig.from_env()
    upd = {
        **({"host": args.host} if args.host else {}),
        **({"port": args.port} if args.port is not None else {}),
        **({"roots": [r.strip() for r in args.roots.split(",") if r.strip()]} if args.roots else {}),
        **({"cockpit_url": args.cockpit_url.rstrip("/")} if args.cockpit_url else {}),
    }
    cfg = dataclasses.replace(cfg, **upd) if upd else cfg
    server = create_server(cfg)
    stop = lambda sig, _f: (sys.stderr.write(f"Received signal {sig}, shutting down...\n"), threading.Thread(target=server.shutdown, daemon=True).start())
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    host, port = server.server_address[:2]
    print(f"RSI Experiment Board listening on http://{host}:{port} (roots={','.join(cfg.roots)})", flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
