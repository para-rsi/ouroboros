"""Wall-clock limits for native turns and judge-owned work on Linux."""
from contextlib import contextmanager
import multiprocessing
import os
import signal
import time


class BudgetExpired(TimeoutError):
    pass


@contextmanager
def native_limit(seconds):
    def expire(signum, frame):
        raise BudgetExpired('native turn exceeded Host budget')

    if seconds <= 0:
        expire(None, None)
    previous = signal.signal(signal.SIGALRM, expire)
    started = time.monotonic()
    delay, interval = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if delay:
            signal.setitimer(signal.ITIMER_REAL, max(1e-6, delay - (time.monotonic() - started)), interval)


def _judge_worker(connection, call):
    os.setsid()
    try:
        result = call()
    except Exception as exc:
        connection.send((None, exc))
    else:
        connection.send((result, None))
    finally:
        connection.close()


def judge_call(call, seconds):
    if seconds <= 0:
        raise BudgetExpired('judge exceeded Host budget')
    end = time.monotonic() + seconds
    context = multiprocessing.get_context('fork')
    reader, writer = context.Pipe(duplex=False)
    with reader, writer:
        process = context.Process(target=_judge_worker, args=(writer, call))
        process.start()
        writer.close()
        try:
            if not reader.poll(max(0, end - time.monotonic())):
                raise BudgetExpired('judge exceeded Host budget')
            try:
                result, error = reader.recv()
            except EOFError as exc:
                raise RuntimeError('judge exited without a receipt') from exc
            process.join(max(0, end - time.monotonic()))
            if process.is_alive() or time.monotonic() >= end:
                raise BudgetExpired('judge exceeded Host budget')
            if error is not None:
                raise error
            return result
        finally:
            if process.is_alive():
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    process.kill()
                process.join()
            process.close()
