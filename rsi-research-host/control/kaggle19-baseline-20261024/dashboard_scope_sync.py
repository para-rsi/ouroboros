#!/usr/bin/env python3
"""Dashboard-authoritative scope sync (BASELINE_SCOPE.md v2).

Pull https://kaggle.egguo.com/api/dashboard?board=public, merge into
BASELINE_REGISTRY.json, and screen any NEW slug (metadata + LB + public kernels)
into NEW_COMPETITIONS.json for queueing. Read-only against dashboard and Kaggle;
never submits, never spends research budget."""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REGISTRY = HERE / 'BASELINE_REGISTRY.json'
NEW_OUT = HERE / 'NEW_COMPETITIONS.json'
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('https_proxy', 'http://127.0.0.1:17891')
os.environ.setdefault('HTTPS_PROXY', 'http://127.0.0.1:17891')

UA = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
      '(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36')


def dashboard():
    def req(method, path, body=None, cookies=None, csrf=None):
        r = urllib.request.Request('https://kaggle.egguo.com' + path,
                                   data=json.dumps(body).encode() if body is not None else None,
                                   method=method)
        r.add_header('Content-Type', 'application/json')
        r.add_header('User-Agent', UA)
        if cookies:
            r.add_header('Cookie', cookies)
        if csrf:
            r.add_header('X-CSRF-Token', csrf)
        try:
            with urllib.request.urlopen(r, timeout=60) as resp:
                return resp.status, resp.headers, resp.read().decode('utf-8', 'replace')
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read().decode('utf-8', 'replace')

    password = os.environ.get('EGGUO_PASS')
    if not password:
        raise SystemExit('EGGUO_PASS not set')
    for attempt in range(4):
        code, hdrs, body = req('POST', '/api/auth/login',
                               {'username': os.environ.get('EGGUO_USER', 'zengzhitao'),
                                'password': password})
        if code == 200:
            break
        print('login attempt %d status %s' % (attempt + 1, code), flush=True)
        time.sleep(15)
    else:
        raise SystemExit('dashboard login failed')
    d = json.loads(body)
    csrf = d.get('csrf_token', '')
    sc = hdrs.get('Set-Cookie', '')
    sess = sc.split('kaggle_session=')[1].split(';')[0] if 'kaggle_session=' in sc else ''
    code, hdrs, body = req('GET', '/api/dashboard?board=public',
                           cookies='kaggle_session=' + sess, csrf=csrf)
    if code != 200:
        raise SystemExit('dashboard read failed: %s' % code)
    data = json.loads(body)
    rows = {}
    for c in data.get('competitions', []):
        accs = c.get('accounts', {}) or {}
        best = next((a.get('best_score') for a in accs.values()), None)
        leader = (c.get('leader') or {}).get('score')
        is_max = (c.get('direction') == 'higher')
        cand_scores = [ (x.get('report') or {}).get('score') for x in (c.get('candidates') or []) ]
        cand_scores = [s for s in cand_scores if isinstance(s, (int, float))]
        # direction-aware best public candidate (H2: previous max() was wrong for lower-is-better)
        top_cand = (max(cand_scores) if is_max else min(cand_scores)) if cand_scores else None
        rows[c.get('slug')] = {'site_status': c.get('status'), 'deadline': c.get('deadline'),
                               'site_best': best, 'site_leader': leader,
                               'site_direction': c.get('direction'),
                               'top_public_candidate': top_cand}
    return rows


def screen(slug):
    from rsi_ml.baseline_sources import PublicCodeClient
    out = {}
    client = PublicCodeClient()
    try:
        meta = client.query('competitions.CompetitionService/GetCompetition',
                            {'competitionName': slug}, slug)
        ea = meta.get('evaluationAlgorithm') or {}
        out['metric'] = ea.get('name')
        out['direction'] = 'higher' if ea.get('isMax') else 'lower' if isinstance(ea.get('isMax'), bool) else None
        out['maxDaily'] = meta.get('maxDailySubmissions')
    except Exception as e:
        out['meta_error'] = type(e).__name__
        return out
    try:
        res = client.discover(slug)
        out['kernel_direction_source'] = res.get('direction_source')
        out['top_kernels'] = [{'ref': c['ref'], 'score': c['public_score']} for c in res['candidates'][:3]]
    except Exception as e:
        out['kernel_error'] = str(e)[:80]
    return out


def main():
    rows = dashboard()
    registry = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {
        'authority': 'dashboard kaggle.egguo.com board=public', 'competitions': {}}
    comps = registry['competitions']
    new_slugs = [s for s in rows if s not in comps]
    for slug in new_slugs:
        entry = {'slug': slug, 'origin': 'auto-discovered', 'pipeline_state': 'new',
                 **rows[slug], 'screened': screen(slug), 'discovered_epoch': time.time()}
        comps[slug] = entry
        print('NEW:', slug, '->', json.dumps(entry.get('screened'), ensure_ascii=False)[:200], flush=True)
    for slug, row in rows.items():
        if slug in comps:
            comps[slug].update(row)
    registry['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    registry['count'] = len(comps)
    REGISTRY.write_text(json.dumps(registry, indent=1, ensure_ascii=False))
    report = {'at': registry['updated_at'], 'dashboard_count': len(rows),
              'new_slugs': new_slugs,
              'new_entries': {s: comps[s] for s in new_slugs},
              'pending_decisions': [s for s, v in comps.items() if v.get('pipeline_state') == 'pending_decision']}
    NEW_OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print('dashboard=%d registry=%d new=%d' % (len(rows), len(comps), len(new_slugs)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
