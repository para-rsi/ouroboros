"""Bounded authentication reads and paired closure before publication."""
import time
from pathlib import Path
from rsi_ml.io import load, save


def authenticate(factory, folder, clock, status):
    for attempt in range(1, 4):
        if time.time() >= clock['score_deadline_epoch']:
            raise TimeoutError('Original score window exhausted before authentication')
        try:
            return factory()
        except Exception as error:
            response = getattr(error, 'response', None)
            code = getattr(response, 'status_code', getattr(error, 'code', None))
            transient = type(error).__name__ in {
                'ConnectionError', 'ConnectionResetError', 'Timeout', 'TimeoutError',
                'ReadTimeout', 'ConnectTimeout', 'SSLError', 'ProtocolError'} or code in (408, 429, 500, 502, 503, 504)
            save(Path(folder)/('AUTH_READ_%d_%d.json' % (time.time_ns(), attempt)),
                 {'attempt': attempt, 'error_type': type(error).__name__, 'http_status': code,
                  'transient': transient, 'at': time.time()})
            if not transient or attempt == 3:
                raise
            status('retrying_authentication_read', attempt=attempt, error_type=type(error).__name__)
            time.sleep(min(30 * attempt, max(0, clock['score_deadline_epoch'] - time.time())))


def _alive(pid):
    if not pid: return False
    try:
        stat = Path('/proc/%s/stat' % pid).read_text()
        return stat.rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def pair_states(spec, jobs_root):
    peers = spec.get('paired_tasks')
    if not peers: return {}
    if len(peers) != 2 or len(set(peers)) != 2 or spec['task'] not in peers:
        raise ValueError('A paired study needs two distinct tasks including itself')
    states = {}
    for task in peers:
        folder = Path(jobs_root)/task
        closed = folder/'RESEARCH_CLOSED.json'
        if closed.is_file():
            row = load(closed)
            if row.get('state') == 'failed' or (row.get('state') == 'frozen' and (folder/'FROZEN_FINAL.json').is_file()):
                states[task] = row['state']
                continue
        cf, sf = folder/'CLOCK.json', folder/'STATUS.json'
        clock = load(cf) if cf.exists() else {}
        status = load(sf) if sf.exists() else {}
        if clock and time.time() >= clock['research_deadline_epoch'] and not _alive(status.get('pid')):
            states[task] = 'research_expired_inactive'
        else:
            states[task] = 'awaiting_research_closure'
    return states


def wait_for_pair(spec, folder, clock, status):
    if not spec.get('paired_tasks'): return
    while time.time() < clock['score_deadline_epoch']:
        states = pair_states(spec, Path(folder).parent)
        if all(v != 'awaiting_research_closure' for v in states.values()):
            save(Path(folder)/'PAIR_PUBLICATION_RELEASE.json', {'states': states, 'released_epoch': time.time()})
            return
        status('waiting_pair_freeze', pair_states=states)
        time.sleep(min(15, max(0, clock['score_deadline_epoch'] - time.time())))
    raise TimeoutError('Pair did not close within the original score window')


from contextlib import contextmanager
import fcntl

@contextmanager
def submission_lock(spec):
    path = spec.get('publication_lock')
    if not path:
        yield
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield
