#!/usr/bin/env python3
"""Pre-run pipeline for a Kaggle competition baseline (everything before research starts).

Stages (each idempotent, each writes a receipt under control/pipeline-runs/<date>-<task>/):
  preflight   environment self-check (credentials, proxies, systemd, venv, GPU52 ssh)
  sync        dashboard-authoritative scope sync (wraps dashboard_scope_sync.py)
  discover    PublicCodeClient.discover -> DISCOVERY.json (strongest public baseline)
  prepare     workspace skeleton + M0/P binding + data hardlinks + deps launcher + contracts
  admit       evidence checks (data counts, deps import) -> admission record
  launch      WORKSPACES.json spec + admission passed -> systemd research unit

Existing proven scripts stay at their paths; this file wraps them, never duplicates.
Usage examples:
  pipeline.py preflight
  pipeline.py sync
  pipeline.py discover one-dollar --direction lower
  pipeline.py prepare --slug one-dollar --task onedollar --direction lower --hours 8 --gpu-mib 16384
  pipeline.py admit --task onedollar
  pipeline.py launch --task onedollar
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
SKILL = HERE.parent
TEMPLATES = SKILL / 'templates'
RUNS = ROOT / 'control/pipeline-runs'
COHORT = ROOT / 'control/baseline-completion-20261026'
DASHBOARD_SYNC = ROOT / 'control/kaggle19-baseline-20261024/dashboard_scope_sync.py'
REGISTRY = ROOT / 'control/kaggle19-baseline-20261024/BASELINE_REGISTRY.json'
DEPS_SOURCE = Path(os.environ.get('RSI_DEPS_SOURCE', str(ROOT / 'var/dependencies')))
STORE = Path(os.environ.get('RSI_WORKSPACE_STORE', str(ROOT / 'var')))
PY = sys.executable
PY312 = os.environ.get('RSI_KAGGLE_SITE', '')

sys.path.insert(0, str(ROOT / 'src'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1) + '\n')
    tmp.replace(path)


def load(path):
    return json.loads(Path(path).read_text())


def run_dir(task):
    d = RUNS / ('%s-%s' % (time.strftime('%Y%m%d'), task))
    d.mkdir(parents=True, exist_ok=True)
    return d


def registry_entry(slug):
    if not REGISTRY.exists():
        return None
    return load(REGISTRY)['competitions'].get(slug)


# ---------- preflight ----------

def preflight(args):
    ok = True
    rows = []

    def check(name, fn, hint=''):
        nonlocal ok
        try:
            passed, detail = fn()
        except Exception as e:
            passed, detail = False, '%s: %s' % (type(e).__name__, str(e)[:80])
        rows.append((name, passed, detail, hint))
        ok = ok and passed

    check('dashboard credential', lambda: (bool(os.environ.get('EGGUO_PASS')), 'EGGUO_PASS ' + ('set' if os.environ.get('EGGUO_PASS') else 'MISSING')), 'export EGGUO_PASS=...')
    check('kaggle access token', lambda: ((Path.home() / '.kaggle/access_token').exists() or (Path.home() / '.kaggle/kaggle.json').exists(), str(Path.home() / '.kaggle')), 'place access_token or kaggle.json')
    check('hf token', lambda: ((Path.home() / '.cache/huggingface/token').exists(), 'token file' ), 'grant/accept dataset gates')
    check('project venv', lambda: (Path(PY).exists(), PY))
    check('systemd user bus', lambda: (subprocess.run(['systemctl', '--user', 'list-units', '--no-pager', '--no-legend'], capture_output=True).returncode == 0, 'systemctl --user'))
    remote_host = os.environ.get('RSI_GPU_REMOTE_HOST')
    if remote_host:
        check('remote GPU ssh', lambda: (subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', remote_host, 'true'], capture_output=True).returncode == 0, remote_host))
    else:
        rows.append(('remote GPU ssh', True, 'not configured; remote GPU unavailable', ''))
    check('deps source', lambda: ((DEPS_SOURCE / 'deps').is_dir() and (DEPS_SOURCE / 'python').is_file(), str(DEPS_SOURCE)))
    check('store', lambda: (STORE.is_dir(), str(STORE)))
    width = max(len(r[0]) for r in rows)
    for name, passed, detail, hint in rows:
        print('%-3s %-*s %s' % ('OK' if passed else 'FAIL', width, name, detail if passed else ('%s   [hint: %s]' % (detail, hint))))
    print('preflight:', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


# ---------- sync ----------

def sync(args):
    env = dict(os.environ)
    r = subprocess.run([PY, str(DASHBOARD_SYNC)], capture_output=True, text=True, env=env, timeout=300)
    print(r.stdout.strip()[-2000:])
    if r.returncode != 0:
        print(r.stderr.strip()[-1000:], file=sys.stderr)
    return r.returncode


# ---------- dashboard leaderboard / candidates ----------

DASH = 'https://kaggle.egguo.com'


def dashboard_entry(slug):
    """Return the dashboard competition entry (leader, candidates, snapshot) or None."""
    import urllib.request

    def req(method, path, body=None, cookies=None, csrf=None):
        r = urllib.request.Request(DASH + path,
                                   data=json.dumps(body).encode() if body is not None else None,
                                   method=method)
        r.add_header('Content-Type', 'application/json')
        r.add_header('User-Agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36')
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
        return None
    code, hdrs, body = req('POST', '/api/auth/login',
                           {'username': os.environ.get('EGGUO_USER', 'zengzhitao'), 'password': password})
    if code != 200:
        return None
    csrf = json.loads(body).get('csrf_token', '')
    sc = hdrs.get('Set-Cookie', '')
    sess = sc.split('kaggle_session=')[1].split(';')[0] if 'kaggle_session=' in sc else ''
    code, hdrs, body = req('GET', '/api/dashboard?board=public',
                           cookies='kaggle_session=' + sess, csrf=csrf)
    if code != 200:
        return None
    for c in json.loads(body).get('competitions', []):
        if c.get('slug') == slug:
            return c
    return None


# ---------- discover ----------

def discover(args):
    os.environ.setdefault('https_proxy', 'http://127.0.0.1:17891')
    os.environ.setdefault('HTTPS_PROXY', 'http://127.0.0.1:17891')
    task = args.task or args.slug.split('-')[0][:16]
    merged = []
    res = {'slug': args.slug, 'direction': args.direction}
    if not args.dashboard_only:
        from rsi_ml.baseline_sources import PublicCodeClient
        res = PublicCodeClient().discover(args.slug, direction=args.direction)
        for c in res.get('candidates', []):
            merged.append({'ref': c['ref'], 'score': c['public_score'], 'votes': c['votes'],
                           'url': c.get('code_url'), 'source': 'kaggle-code'})
    dash = None if args.no_dashboard else dashboard_entry(args.slug)
    leader = None
    unscored = []
    if dash:
        leader = dash.get('leader')
        for c in dash.get('candidates', []) or []:
            rep = c.get('report') or {}
            score = rep.get('score')
            ref = c.get('url', '').replace('https://www.kaggle.com/code/', '')
            if not isinstance(score, (int, float)):
                unscored.append({'ref': ref, 'title': c.get('title'), 'author': c.get('author'),
                                 'url': c.get('url'), 'report': rep or None})
                continue
            merged.append({'ref': ref, 'score': score, 'votes': c.get('votes'),
                           'title': c.get('title'), 'author': c.get('author'),
                           'url': c.get('url'), 'source': 'dashboard'})
    # dedup by ref, prefer vendor order kaggle-code then dashboard; sort by direction
    seen, uniq = set(), []
    for row in merged:
        if row['ref'] in seen:
            continue
        seen.add(row['ref'])
        uniq.append(row)
    direction = (res.get('direction') or args.direction or 'higher')
    uniq.sort(key=lambda r: -r['score'] if direction == 'higher' else r['score'])
    payload = {'slug': args.slug, 'fetched_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
               'direction': direction,
               'kaggle_metric': res.get('metric'),
               'dashboard_leader': leader,
               'dashboard_board': (dash or {}).get('leaderboard'),
               'dashboard_snapshot': (dash or {}).get('snapshot'),
               'candidates': uniq,
               'unscored_method_refs': unscored}
    out = run_dir(task) / 'DISCOVERY.json'
    save(out, payload)
    print('direction=%s leader=%s candidates=%d (kaggle=%d dashboard=%d) unscored_refs=%d -> %s' % (
        direction, (leader or {}).get('score'), len(uniq),
        sum(1 for r in uniq if r['source'] == 'kaggle-code'),
        sum(1 for r in uniq if r['source'] == 'dashboard'), len(unscored), out))
    for r in uniq[:6]:
        print('  %-52s %s  votes=%s  [%s]' % (r['ref'][:52], r['score'], r['votes'], r['source']))
    return 0


# ---------- discussions digest ----------

DIGEST_KEYWORDS = ('metric', 'submission', 'format', 'rule', 'leak', 'look-?ahead', 'baseline',
                   'data', 'download', 'error', 'deadline', 'private', 'public', 'score',
                   'sample', 'benchmark', 'evaluat', 'unlabel', 'external', 'pretrain')


def digest(args):
    """Fetch ALL discussion topics + messages, keep organizer/high-signal items as a digest."""
    import re
    import io
    from contextlib import redirect_stdout, redirect_stderr
    env = dict(os.environ)
    env['PYTHONPATH'] = PY312 + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env.setdefault('https_proxy', 'http://127.0.0.1:17891')
    code = r'''
import io, json, re, sys
from contextlib import redirect_stdout, redirect_stderr
with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi(); api.authenticate()
slug = sys.argv[1]
resp = api.competition_list_topics(slug)
topics = getattr(resp, "topics", []) or []
out = []
for t in topics:
    row = {"id": str(getattr(t, "id", "")), "title": str(getattr(t, "title", "")),
           "comments": str(getattr(t, "comment_count", "")), "date": str(getattr(t, "post_date", ""))[:10],
           "pinned": bool(getattr(t, "is_sticky", False)), "messages": []}
    try:
        m = api.competition_list_topic_messages(slug, int(row["id"]))
        for x in (getattr(m, "messages", None) or []):
            row["messages"].append({"author": str(getattr(x, "author_name", "")),
                                    "text": str(getattr(x, "raw_markdown", "") or getattr(x, "message", ""))[:1500]})
    except Exception as e:
        row["msg_error"] = type(e).__name__
    out.append(row)
print(json.dumps(out))
'''
    r = subprocess.run([PY, '-c', code, args.slug], capture_output=True, text=True, env=env, timeout=300)
    if r.returncode != 0:
        print('digest fetch failed:', r.stderr[-300:], file=sys.stderr)
        return 1
    topics = json.loads(r.stdout)
    pat = re.compile('|'.join(DIGEST_KEYWORDS), re.I)
    digest_topics = []
    for t in topics:
        hits = []
        for m in t['messages']:
            if pat.search(m['text']):
                hits.append({'author': m['author'], 'text': m['text'][:800]})
        if t['pinned'] or hits or int(t['comments'] or 0) >= 3:
            digest_topics.append({'id': t['id'], 'title': t['title'], 'comments': t['comments'],
                                  'date': t['date'], 'pinned': t['pinned'], 'hits': hits[:4]})
    task = args.task or args.slug.split('-')[0][:16]
    payload = {'slug': args.slug, 'fetched_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
               'topics_total': len(topics),
               'topics_digest': digest_topics}
    save(run_dir(task) / 'DISCUSSIONS_DIGEST.json', payload)
    md = ['# 讨论区摘要: ' + args.slug, '', 'topics=%d, 摘要条目=%d' % (len(topics), len(digest_topics)), '']
    for t in digest_topics:
        md.append('## [%s] %s (comments=%s%s)' % (t['date'], t['title'], t['comments'], ', pinned' if t['pinned'] else ''))
        for h in t['hits']:
            md.append('- (%s) %s' % (h['author'][:20], h['text'].replace('\n', ' ')[:400]))
        md.append('')
    (run_dir(task) / 'DISCUSSIONS_DIGEST.md').write_text('\n'.join(md))
    print('topics=%d digest=%d -> %s' % (len(topics), len(digest_topics), run_dir(task) / 'DISCUSSIONS_DIGEST.md'))
    for t in digest_topics[:8]:
        print('  [%s] %s (c=%s)' % (t['date'], t['title'][:70], t['comments']))
    return 0


# ---------- scout brief ----------

SCOUT_QUERIES = (
    ('官方讨论/澄清', 'site:kaggle.com/{slug} discussion'),
    ('规则与口径', '{slug} kaggle competition rules evaluation metric'),
    ('公开方案/后记', '{slug} kaggle solution writeup'),
    ('公开代码', 'site:kaggle.com/{slug} code'),
    ('泄漏/回溯检查', '{slug} kaggle leak lookahead "test set"'),
    ('外部方法', '{slug} baseline method paper'),
)


def scout(args):
    """Fixed-checklist web scout via DeepSeek Search API -> SOURCES_BRIEF.md."""
    from rsi_ml.baseline_search import search, facts_block
    task = args.task or args.slug.split('-')[0][:16]
    sections, total = [], 0
    for title, template in SCOUT_QUERIES:
        query = template.format(slug=args.slug)
        try:
            results = search(query, count=5)
        except Exception as e:
            sections.append('## %s\nquery: %s\n(failed: %s)\n' % (title, query, type(e).__name__))
            continue
        total += len(results)
        sections.append('## %s\nquery: `%s`\n\n%s\n' % (title, query, facts_block(results, max_items=5)))
    md = ['# 公开来源侦察简报: %s' % args.slug,
          '', '生成: %s | 查询: %d | 结果条目: %d | 后端: DeepSeek Search API' % (
              time.strftime('%Y-%m-%dT%H:%M:%S%z'), len(SCOUT_QUERIES), total),
          '', '> 事实与来源清单，非方法建议。核验后再使用；泄漏/回溯类按 P 规则降级。', ''] + sections
    text = '\n'.join(md)
    out = run_dir(task) / 'SOURCES_BRIEF.md'
    out.write_text(text)
    print('scout: %d queries, %d items -> %s' % (len(SCOUT_QUERIES), total, out))
    return 0


# ---------- prepare ----------

def install_research_tools(workspace):
    ws=Path(workspace)
    mcp_dir=ws/'artifacts/mcp-search';mcp_dir.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(TEMPLATES/'mcp_search_server.py',mcp_dir/'server.py')
    shutil.copyfile(TEMPLATES/'host_tool.py',ws/'artifacts/host_tool.py')
    save(ws/'control/MCP_SEARCH.json',{'enabled':True,
        'tools':['mcp__search__web_search','mcp__search__web_fetch','mcp__search__kaggle_read'],
        'backend':'host search_worker; MCP and command-line frontends share the same requests'})

def prepare(args):
    task = args.task
    slug = args.slug
    entry = registry_entry(slug)
    if entry is None and not args.allow_unregistered:
        print('slug not in dashboard registry; run `sync` first or pass --allow-unregistered', file=sys.stderr)
        return 2
    if entry and entry.get('site_status') not in (None, 'active') and not args.allow_unregistered:
        print('site status is %r; refusing to prepare a non-active competition' % entry.get('site_status'), file=sys.stderr)
        return 2
    from rsi_ml.baseline_m0 import PACKAGES, install, p_label
    mode = args.mode
    if mode not in PACKAGES:
        print('unknown mode %r' % mode, file=sys.stderr)
        return 2
    p = p_label(mode)
    prefix = 'm0p0071-' if p == 'p007.1' else 'm0p002-'
    ws = STORE / 'workspaces' / (prefix + task)
    plan = {'slice': 'prepare', 'task': task, 'slug': slug, 'workspace': str(ws),
            'direction': args.direction, 'hours': args.hours, 'gpu_mib': args.gpu_mib,
            'at': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'actions': []}
    if args.dry_run:
        plan['dry_run'] = True
        print(json.dumps(plan, indent=1, ensure_ascii=False))
        return 0
    # workspace skeleton + M0 binding (P from mode / empty M / U off)
    for sub in ('data', 'artifacts', 'control'):
        (ws / sub).mkdir(parents=True, exist_ok=True)
    binding = install(ws, mode=mode)
    plan['actions'].append('m0-binding:' + binding['native_session_id'])
    # AGENTS + HOST_SUPPORT
    agents = (TEMPLATES / 'AGENTS.md').read_text().replace('{{P_LABEL}}', binding['P'])
    (ws / 'AGENTS.md').write_text(agents)
    (ws / 'control/HOST_SUPPORT.md').write_text((ROOT / 'control/kaggle19-baseline-20261024/HOST_SUPPORT.md').read_text())
    # deps launcher (shared read-only tree, hardlinked)
    for name in ('deps', 'extra-deps'):
        if not (ws / 'artifacts' / name).exists():
            subprocess.run(['cp', '-al', str(DEPS_SOURCE / name), str(ws / 'artifacts' / name)], check=True)
    if not (ws / 'artifacts/python').exists():
        subprocess.run(['cp', '-a', str(DEPS_SOURCE / 'python'), str(ws / 'artifacts/python')], check=True)
    plan['actions'].append('deps+launcher')
    # data: hardlink from an existing prepared dir if provided
    if args.data_dir:
        sys.path.insert(0, str(COHORT))
        from stage_files import linktree
        linktree(Path(args.data_dir), ws / 'data')
        plan['actions'].append('data:' + args.data_dir)
    else:
        plan['actions'].append('data:PENDING (pass --data-dir when download lands)')
    # task contract: user authoring is required for accuracy; template fills the rest
    task_md = Path(args.task_md).read_text() if args.task_md else (TEMPLATES / 'TASK.md').read_text()
    task_md = (task_md.replace('{{SLUG}}', slug).replace('{{HOURS}}', str(args.hours))
               .replace('{{START_LIMIT}}', str(args.hours * 2))
               .replace('{{GPU_MIB}}', str(args.gpu_mib)))
    (ws / 'control/TASK.md').write_text(task_md)
    plan['actions'].append('TASK.md')
    # discussions digest -> workspace public sources (host must supply: agents have no WebSearch
    # and m0 staging excludes data/discussions; Kaggle discussion pages need host credentials)
    (ws / 'control/public-sources').mkdir(parents=True, exist_ok=True)
    try:
        ns = argparse.Namespace(slug=slug, task=task)
        digest(ns)
        src = run_dir(task) / 'DISCUSSIONS_DIGEST.md'
        if src.exists():
            (ws / 'control/public-sources/DISCUSSIONS_DIGEST.md').write_text(src.read_text())
            plan['actions'].append('discussions-digest')
    except Exception as e:
        plan['warnings'] = plan.get('warnings', []) + ['digest skipped: %s' % type(e).__name__]
    # MCP web_search tool (host-mediated; sandbox holds no key)
    install_research_tools(ws)
    plan['actions'].append('mcp-search-tool')
    # Deliberate design: source-coverage questions live in P (research.md §0.5) and the
    # agent executes them itself. The host only provides capability and gated raw data
    # (DISCUSSIONS_DIGEST), never a pre-solved question list. `scout` stays as a manual
    # operator diagnostic only, not part of prepare.
    # JOB.json spec (runner reads WORKSPACES.json; this is the human-readable mirror)
    job = {'task': task, 'competition': slug, 'workspace': str(ws),
           'baseline_mode': mode, 'direction': args.direction,
           'publication': args.publication,
           'prior_score': args.prior_score, 'prior_ref': args.prior_ref,
           'research_seconds': args.hours * 3600, 'delivery_seconds': 3600,
           'total_seconds': args.hours * 3600 + 3600, 'max_cli_starts': args.starts or args.hours * 2,
           'cpu_threads': args.cpu_threads, 'cpu_slot': args.cpu_slot, 'memory_gib': args.memory_gib,
           'gpu_mib': args.gpu_mib, 'seed': args.seed, 'score_wait_seconds': 86400,
           'official_submission_max': 1, 'output_filename': args.output}
    (ws / 'control/JOB.json').write_text(json.dumps(job, indent=1) + '\n')
    scoring_env = ws / 'control/SCORING_ENV.json'
    if not scoring_env.exists():
        scoring_env.write_text(json.dumps({
            'status': 'unset',
            'competition': slug,
            'publication': job.get('publication'),
            'kernel_metadata_value': '',
            'observed_runtime': {'gpu_model': '', 'gpu_count': 0,
                                 'vram_mib_per_gpu': 0, 'runtime_hours': 0},
            'internet': False,
            'model_sources': [],
            'require_smoke': True,
            'notes': 'Host must fill the observed scoring runtime before launch; '
                     'notebook delivery requires SMOKE.json passed.',
        }, indent=1) + '\n')
        plan['actions'].append('SCORING_ENV-template')
    plan['job'] = job
    plan['actions'].append('JOB.json')
    save(run_dir(task) / 'PREPARE.json', plan)
    print(json.dumps(plan, indent=1, ensure_ascii=False))
    return 0


# ---------- admit ----------

def admit(args):
    task = args.task
    plan = load(run_dir(task) / 'PREPARE.json')
    ws = Path(plan['workspace'])
    checks = {}
    checks['binding'] = (ws / 'control/SKILL_BINDING.json').exists()
    checks['task_md'] = (ws / 'control/TASK.md').exists()
    checks['data_files'] = sum(1 for _ in (ws / 'data').rglob('*') if _.is_file()) if (ws / 'data').exists() else 0
    checks['data_ok'] = checks['data_files'] >= (args.min_data_files or 1)
    imp = subprocess.run(['bash', str(ws / 'artifacts/python'), '-c', 'import pandas, numpy, sklearn'], cwd=str(ws), capture_output=True)
    checks['deps_import'] = imp.returncode == 0
    passed = all(v for k, v in checks.items() if isinstance(v, bool))
    record = {'task': task, 'workspace': str(ws), 'status': 'passed' if passed else 'incomplete',
              'checks': checks, 'checked_epoch': time.time(),
              'data_minimum': args.min_data_files, 'quality_claim': False}
    save(run_dir(task) / 'ADMISSION.json', record)
    if passed:
        (COHORT / 'admission').mkdir(exist_ok=True)
        save(COHORT / 'admission' / ('%s.json' % task), record)
    print(json.dumps(record, indent=1, ensure_ascii=False))
    return 0 if passed else 1


# ---------- launch ----------

def launch(args):
    task = args.task
    plan = load(run_dir(task) / 'PREPARE.json')
    adm = load(run_dir(task) / 'ADMISSION.json')
    if adm.get('status') != 'passed':
        print('admission not passed; refusing launch', file=sys.stderr)
        return 2
    binding_path = Path(plan['workspace']) / 'control/SKILL_BINDING.json'
    if binding_path.is_file():
        binding = load(binding_path)
        for key in ('baseline_mode', 'P', 'M', 'U', 'active_memory_entries', 'updates_enabled'):
            if key in binding:
                plan['job'][key] = binding[key]
    specs = load(COHORT / 'WORKSPACES.json')
    if not any(r['task'] == task for r in specs):
        specs.append(plan['job'])
    if args.dry_run:
        from rsi_ml.baseline_m0 import p_label
        if plan['job'].get('baseline_mode') == 'learning-pm-v1':
            prefix = 'rsi-learn-%s-20261031'
        else:
            p = p_label(plan['job'].get('baseline_mode'))
            prefix = 'rsi-m0p0071-%s-20261030' if p == 'p007.1' else 'rsi-m0p002-%s-20261027'
        print(json.dumps({'dry_run': True, 'task': task,
                          'would_append_spec': not any(r['task'] == task for r in load(COHORT / 'WORKSPACES.json')),
                          'admission': adm.get('status'),
                          'unit_prefix': prefix % task}, indent=1))
        return 0
    save(COHORT / 'WORKSPACES.json', specs)
    sys.path.insert(0, str(COHORT))
    import admit_and_launch
    admit_and_launch.launch(task)
    save(run_dir(task) / 'LAUNCH.json', {'task': task, 'launched_epoch': time.time(),
                                         'workspace': plan['workspace'],
                                         'job': plan['job']})
    print('launched', task)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('preflight')
    sub.add_parser('sync')
    d = sub.add_parser('discover')
    d.add_argument('slug')
    d.add_argument('--direction', choices=['higher', 'lower'])
    d.add_argument('--task')
    d.add_argument('--no-dashboard', action='store_true')
    d.add_argument('--dashboard-only', action='store_true')
    sc = sub.add_parser('scout')
    sc.add_argument('slug')
    sc.add_argument('--task')
    dg = sub.add_parser('digest')
    dg.add_argument('slug')
    dg.add_argument('--task')
    pr = sub.add_parser('prepare')
    pr.add_argument('--slug', required=True)
    pr.add_argument('--task', required=True)
    pr.add_argument('--direction', choices=['higher', 'lower'], required=True)
    pr.add_argument('--hours', type=int, default=8)
    pr.add_argument('--gpu-mib', type=int, default=16384)
    pr.add_argument('--cpu-slot', type=int, default=4)
    pr.add_argument('--seed', type=int, default=2026102801)
    pr.add_argument('--output', default='submission.csv')
    pr.add_argument('--publication', choices=['notebook', '3lc'], default=None)
    pr.add_argument('--data-dir')
    pr.add_argument('--task-md')
    pr.add_argument('--dry-run', action='store_true')
    pr.add_argument('--allow-unregistered', action='store_true')
    pr.add_argument('--cpu-threads', type=int, default=12)
    pr.add_argument('--memory-gib', type=int, default=60)
    pr.add_argument('--starts', type=int)
    pr.add_argument('--prior-score', type=float)
    pr.add_argument('--prior-ref', type=int)
    pr.add_argument('--mode', default='fixed-p-empty-m-p0071-v1', choices=['fixed-p-empty-m-v1', 'fixed-p-empty-m-cov-v1', 'fixed-p-empty-m-cov2-v1', 'fixed-p-empty-m-p005-v1', 'fixed-p-empty-m-p0051-v1', 'fixed-p-empty-m-p006-v1', 'fixed-p-empty-m-p0071-v1'])
    ad = sub.add_parser('admit')
    ad.add_argument('--task', required=True)
    ad.add_argument('--min-data-files', type=int, default=1)
    la = sub.add_parser('launch')
    la.add_argument('--task', required=True)
    la.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    return {'preflight': preflight, 'sync': sync, 'discover': discover,
            'prepare': prepare, 'admit': admit, 'launch': launch, 'digest': digest, 'scout': scout}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
