#!/usr/bin/python3
"""Forward in-container loopback connections to one of two fixed host sockets."""

import argparse
import selectors
import socket
import socketserver


STREAM_TIMEOUT = 600


def relay(left, right, *, timeout=STREAM_TIMEOUT):
    with selectors.DefaultSelector() as selector:
        selector.register(left, selectors.EVENT_READ, right)
        selector.register(right, selectors.EVENT_READ, left)
        while selector.get_map():
            events = selector.select(timeout=timeout)
            if not events:
                return
            for key, _ in events:
                source, target = key.fileobj, key.data
                data = source.recv(65536)
                if not data:
                    selector.unregister(source)
                    target.shutdown(socket.SHUT_WR)
                else:
                    target.sendall(data)


class Forward(socketserver.BaseRequestHandler):
    def handle(self):
        with socket.socket(socket.AF_UNIX) as upstream:
            upstream.settimeout(STREAM_TIMEOUT)
            self.request.settimeout(STREAM_TIMEOUT)
            try:
                upstream.connect(self.server.socket_path)
                relay(self.request, upstream, timeout=STREAM_TIMEOUT)
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", choices=("model", "egress"))
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    with socketserver.ThreadingTCPServer(("127.0.0.1", args.port), Forward) as server:
        server.daemon_threads = True
        server.socket_path = f"/run/rsi/{args.service}.sock"
        server.serve_forever()


if __name__ == "__main__":
    main()
