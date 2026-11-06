#!/usr/bin/env python3
"""Fetch the three new competitions' data with correct retry handling.

Fixes the previous downloader's bug: the sleep blew past its own deadline and the
process exited without trying. Respects Retry-After (capped), stops as soon as every
target file exists, and distinguishes persistent 403 (rules/participation) from 429.
"""
import io
import json
import os
import sys
import time
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

sys.path.insert(0, os.environ.get('RSI_KAGGLE_SITE', ''))
os.environ['https_proxy'] = 'http://127.0.0.1:17891'
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:17891'

BASE = Path(os.environ.get('RSI_WORKSPACE_STORE', str(ROOT / 'var'))) / 'workspaces'
TARGETS = [
    ('one-dollar', 'onedollar'),
    ('the-atf-effects', 'atfeffects'),
    ('google-verifiable-quantum-circuit-compilation', 'quantum'),
]
STATE = Path('/tmp/new3_download_v2.json')
DEADLINE = time.time() + 2 * 3600
MAX_SLEEP = 300


def dest(task):
    return BASE / ('m0p002-' + task) / 'data'


def ready():
    out = {}
    for slug, task in TARGETS:
        d = dest(task)
        files = [p.name for p in d.iterdir() if p.is_file()] if d.is_dir() else []
        out[task] = files
    return out


def main():
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate()
    log = []
    while time.time() < DEADLINE:
        done = 0
        for slug, task in TARGETS:
            d = dest(task)
            d.mkdir(parents=True, exist_ok=True)
            have = [p for p in d.iterdir() if p.is_file()]
            if have:
                done += 1
                log.append('%s already has %d files' % (slug, len(have)))
                continue
            try:
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    api.competition_download_files(slug, path=str(d), quiet=True)
                log.append('%s downloaded' % slug)
                done += 1
            except Exception as e:
                resp = getattr(e, 'response', None)
                status = getattr(resp, 'status_code', None)
                ra = 0
                if resp is not None:
                    try:
                        ra = int(resp.headers.get('Retry-After', 0) or 0)
                    except ValueError:
                        ra = 0
                log.append('%s failed status=%s retry_after=%s %s' % (slug, status, ra, type(e).__name__))
                if status == 403:
                    log.append('%s: 403 likely needs participation/rules acceptance by the account owner' % slug)
                if status == 429:
                    wait = min(max(ra, 30), MAX_SLEEP)
                    log.append('sleeping %ds for 429' % wait)
                    time.sleep(wait)
        snap = ready()
        print(json.dumps({'at': time.strftime('%H:%M:%S'), 'files': snap, 'log_tail': log[-4:]}, ensure_ascii=False), flush=True)
        if all(v for v in snap.values()):
            STATE.write_text(json.dumps({'status': 'ok', 'files': snap, 'log': log}, indent=1))
            log.append('ALL READY')
            break
        time.sleep(45)
    else:
        STATE.write_text(json.dumps({'status': 'window_expired', 'files': ready(), 'log': log}, indent=1))
        log.append('DEADLINE REACHED')
    print('\n'.join(log[-12:]))


if __name__ == '__main__':
    main()
