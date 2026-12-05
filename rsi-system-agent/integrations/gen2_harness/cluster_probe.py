"""Run cross-host telemetry through the supervisor's existing SSH access."""
from contextlib import contextmanager
from threading import Event, Thread
import time
from uuid import uuid4

from integrations.gen2_ops._host import read_object, write_object

COCKPIT = 'http://172.28.4.16:4016/api/simple/machines'


def _paths(run_dir):
    control = run_dir / 'host'
    return control / 'CLUSTER_PROBE_REQUEST.json', control / 'CLUSTER_PROBE_RESULT.json'


def query_supervisor(run_dir, source, *, timeout=20):
    ask, answer = _paths(run_dir)
    ticket = uuid4().hex
    write_object(ask, {'ticket': ticket, 'source': source})
    end = time.monotonic() + timeout
    while (remaining := end - time.monotonic()) > 0:
        if answer.is_file():
            response = read_object(answer, 'cluster GPU probe')
            if response.get('ticket') == ticket:
                return response['machines']
        time.sleep(min(remaining, .25))
    return {}


@contextmanager
def serve_cluster_probes(run_dir, source, probe):
    ask, answer = _paths(run_dir)
    stop = Event()

    def serve():
        last = None
        while not stop.wait(.25):
            if not ask.is_file():
                continue
            request = read_object(ask, 'cluster GPU probe request')
            ticket = request.get('ticket')
            if request.get('source') != source or not ticket or ticket == last:
                continue
            last = ticket
            write_object(answer, {'ticket': ticket, 'machines': probe(source)})

    worker = Thread(target=serve, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()
