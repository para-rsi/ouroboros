"""Minimal chroot runner with optional UNIX-socket model relay."""
from contextlib import suppress
import os, select, socket, socketserver, subprocess, sys, threading
from pathlib import Path
PORT = 18735
class ModelRelay(socketserver.BaseRequestHandler):
    def handle(self):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as up, suppress(OSError):
            up.connect('/model.sock')
            peers = {self.request: up, up: self.request}
            while peers:
                for src in select.select(list(peers), [], [])[0]:
                    if data := src.recv(65536):
                        peers[src].sendall(data)
                    else:
                        peers.pop(src).shutdown(socket.SHUT_WR)
def run(command):
    os.chdir('/work')
    if not Path('/model.sock').is_socket():
        return subprocess.call(command)
    with socketserver.ThreadingTCPServer(('127.0.0.1', PORT), ModelRelay) as relay:
        relay.daemon_threads = True
        threading.Thread(target=relay.serve_forever, daemon=True).start()
        return subprocess.call(command)
if __name__ == '__main__':
    raise SystemExit(run(sys.argv[2:]))
