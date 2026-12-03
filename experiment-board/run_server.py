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
    parser = argparse.ArgumentParser(description="RSI Experiment Board read-only web server")
    parser.add_argument("--host", help="Bind host (overrides RSI_BOARD_HOST)")
    parser.add_argument("--port", type=int, help="Bind port (overrides RSI_BOARD_PORT)")
    parser.add_argument("--roots", help="Comma-separated scan roots (overrides RSI_BOARD_ROOTS)")
    parser.add_argument("--cockpit-url", help="Cockpit API base URL (overrides RSI_BOARD_COCKPIT_URL)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = BoardConfig.from_env()
    updates = {}
    if args.host:
        updates["host"] = args.host
    if args.port is not None:
        updates["port"] = args.port
    if args.roots:
        updates["roots"] = [r.strip() for r in args.roots.split(",") if r.strip()]
    if args.cockpit_url:
        updates["cockpit_url"] = args.cockpit_url.rstrip("/")
    if updates:
        cfg = dataclasses.replace(cfg, **updates)

    server = create_server(cfg)

    def _shutdown_handler(signum: int, _frame: object) -> None:
        sys.stderr.write(f"Received signal {signum}, shutting down...\n")
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown_handler)
    signal.signal(signal.SIGINT, _shutdown_handler)

    bind_host, bind_port = server.server_address[:2]
    print(
        f"RSI Experiment Board listening on http://{bind_host}:{bind_port} "
        f"(roots={','.join(cfg.roots)}, cockpit={cfg.cockpit_url})",
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
