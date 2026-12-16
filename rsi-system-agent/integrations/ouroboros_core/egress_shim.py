"""Local loopback TCP -> Unix socket egress proxy shim inside the thin box."""
from contextlib import suppress
import socket, sys, threading
from socketserver import StreamRequestHandler, ThreadingTCPServer

STREAM_TIMEOUT = 120.0
def relay(src: socket.socket, dst: socket.socket) -> None:
    with suppress(OSError):
        while chunk := src.recv(65536):
            dst.sendall(chunk)
    with suppress(OSError):
        dst.shutdown(socket.SHUT_WR)
class Forward(StreamRequestHandler):
    def handle(self) -> None:
        self.connection.settimeout(STREAM_TIMEOUT)
        up = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        up.settimeout(STREAM_TIMEOUT)
        try:
            up.connect(self.server.socket_path)
            t = threading.Thread(target=relay, args=(up, self.connection), daemon=True)
            t.start()
            relay(self.connection, up)
            t.join(timeout=5.0)
        finally:
            with suppress(OSError):
                up.close()
def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    srv = ThreadingTCPServer(("127.0.0.1", int(args[1]) if len(args) > 1 else 18080), Forward)
    srv.socket_path, srv.daemon_threads = (args[0] if args else "/run/gen2/egress.sock"), True
    with suppress(KeyboardInterrupt):
        srv.serve_forever()
    srv.server_close()
    return 0
