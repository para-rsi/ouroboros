#!/usr/bin/env python3
"""Serve registered workspaces through writable root requests and bounded host tools."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from rsi_ml.baseline_requests import process_research, process_sources, process_gpu, policy
from rsi_ml.io import save
from rsi_ml.baseline_gpu_control import process_control
from rsi_ml.baseline_assets import process_assets
from rsi_ml.baseline_3lc import process_3lc, process_3lc_control
KAGGLE_READ = ROOT / 'control/kaggle19-baseline-20261024/kaggle_read.py'
KAGGLE_READ_PY = Path(os.environ.get('RSI_KAGGLE_READ_PYTHON',
                                     sys.executable))
KAGGLE_CODE = ROOT / 'control/kaggle19-baseline-20261024/kaggle_code.py'
KAGGLE_DISCUSSIONS = ROOT / 'control/kaggle19-baseline-20261024/kaggle_discussions.py'
KAGGLE_CODE_PY = Path(os.environ.get('RSI_KAGGLE_CODE_PYTHON',
                                     sys.executable))
PREAMBLE = (
    'You are a search service for a research team. Answer EACH numbered question below '
    'using web search. For each question return: 2-5 sources with full URLs plus one-to-three '
    'line factual snippets or exact numbers. Facts and sources ONLY: do not propose methods, '
    'strategies, models, or solve the underlying research task. If a question cannot be '
    'answered from public sources, say so and return the closest source found.\n\nQuestions:\n')


def answer(request_text, timeout=420):
    # Preferred backend: DeepSeek official Search API (host key; facts-only rendering).
    # Falls back to the Codex web_search route when the key is absent or the API errors.
    try:
        from rsi_ml.baseline_search import answer_research
        text = answer_research(request_text)
        if text.strip():
            return text, 0
    except Exception:
        pass
    environment = os.environ.copy()
    # Public downloads use the worker's route; Codex retains its original route.
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
        if 'RSI_CODEX_' + key in environment:
            environment[key] = environment['RSI_CODEX_' + key]
    proc = subprocess.run(
        ['codex', 'exec', '-c', 'tools.web_search=true', '--skip-git-repo-check',
         '-s', 'read-only', PREAMBLE + request_text],
        capture_output=True, text=True, timeout=timeout, cwd='/tmp', env=environment)
    return proc.stdout, proc.returncode


def serve_research(workspace):
    binding = policy(workspace)
    process_research(workspace, lambda text: answer(text, timeout=max(1, min(420, binding['deadline_epoch'] - time.time()))))


def serve_mcp_search(workspace):
    """Answer MCP web_search/web_fetch tool calls dropped under artifacts/mcp-search/."""
    d = Path(workspace) / 'artifacts/mcp-search'
    if not d.is_dir():
        return
    requests = sorted(d.glob('req-*.json'))
    if not requests:
        return
    from rsi_ml.baseline_search import search, fetch, facts_block
    for req in requests:
        try:
            data = json.loads(req.read_text())
        except (OSError, ValueError):
            continue
        rid = data.get('id') or req.stem[4:]
        response_path = d / ('resp-%s.json' % rid)
        if response_path.exists():
            continue
        tool, a = data.get('tool'), (data.get('arguments') or {})
        try:
            if tool == 'web_search':
                count = max(1, min(20, int(a.get('count') or 8)))
                results = search(a.get('query', ''), count=count, need_content=bool(a.get('need_content')))
                text, status = facts_block(results, max_items=count), 'ok'
            elif tool == 'web_fetch':
                offset = max(0, int(a.get('offset') or 0))
                max_chars = max(1, min(200000, int(a.get('max_chars') or 60000)))
                title, content = fetch(a.get('url', ''))
                end_idx = min(len(content), offset + max_chars)
                chunk = content[offset:end_idx]
                header = '# %s (offset=%d..%d/%d)\n' % (title, offset, end_idx, len(content)) if offset or end_idx < len(content) else '# %s\n' % title
                text, status = header + chunk, ('ok' if content else 'empty')
            elif tool == 'kaggle_read':
                action = str(a.get('action') or '')
                target = str((a.get('url') if action=='discussion_read' else a.get('competition')) or a.get('url') or '')
                if action in ('leaderboard', 'discussion_list', 'discussion_read', 'code_list','rules'):
                    if not target:
                        raise ValueError('kaggle_read target is empty')
                    command = [str(KAGGLE_READ_PY), str(KAGGLE_READ), action, target]
                    if action in ('discussion_list','discussion_read','rules'):
                        command=[str(KAGGLE_CODE_PY),str(KAGGLE_DISCUSSIONS),action,target]
                    if action == 'leaderboard':
                        command += ['--limit', str(max(1, min(100, int(a.get('limit') or 30))))]
                    elif action == 'discussion_list':
                        command += ['--sort', str(a.get('sort') or 'updated'),
                                    '--page', str(max(1, int(a.get('page') or 1))),
                                    '--limit', str(max(1, min(100, int(a.get('limit') or 30))))]
                    elif action in ('discussion_read', 'rules'):
                        if a.get('offset') is not None:
                            command += ['--offset', str(max(0, int(a['offset'])))]
                        if a.get('max_chars') is not None:
                            command += ['--max-chars', str(max(1, min(200000, int(a['max_chars']))))]
                    elif action == 'code_list':
                        command += ['--sort', str(a.get('sort') or 'score'),
                                    '--page', str(max(1, int(a.get('page') or 1))),
                                    '--limit', str(max(1, min(100, int(a.get('limit') or 30))))]
                        direction = a.get('direction') or policy(workspace).get('direction')
                        if direction in ('higher', 'lower'):
                            command += ['--direction', direction]
                elif action == 'code_read':
                    ref = str(a.get('ref') or target)
                    if not ref:
                        raise ValueError('kaggle_read code_read requires ref=owner/kernel-slug')
                    command = [str(KAGGLE_CODE_PY), str(KAGGLE_CODE), ref]
                    if a.get('version') not in (None, ''):
                        command += ['--version', str(a['version'])]
                    if a.get('cell') is not None:
                        command += ['--cell', str(int(a['cell']))]
                    if a.get('full'):
                        command += ['--full']
                else:
                    raise ValueError('unknown kaggle_read action')
                env = None
                if action == 'code_read':
                    # The Kaggle SDK's token introspection is flaky on direct
                    # connections; use the authorized public download proxy for
                    # this subprocess only.
                    env = os.environ.copy()
                    proxy = os.environ.get('RSI_KAGGLE_CODE_PROXY', 'http://127.0.0.1:17891')
                    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY',
                                'http_proxy', 'https_proxy', 'all_proxy'):
                        env[key] = proxy
                    existing_np = [x.strip() for x in (env.get('NO_PROXY') or env.get('no_proxy') or '').split(',') if x.strip()]
                    for h in ('127.0.0.1', 'localhost', '::1', 'api.kaggle.com'):
                        if h not in existing_np:
                            existing_np.append(h)
                    env['NO_PROXY'] = env['no_proxy'] = ','.join(existing_np)
                deadline = min(float(data.get('deadline_epoch') or time.time()+300),
                               policy(workspace)['deadline_epoch'])
                remaining = deadline - time.time() - 1
                if remaining <= 0: raise TimeoutError('Original request/task deadline exhausted')
                proc = subprocess.run(command, capture_output=True, text=True,
                                      timeout=min(300, remaining), env=env)
                text = proc.stdout.strip() or proc.stderr.strip()[-4000:]
                status = 'ok' if proc.returncode == 0 else 'error'
            else:
                text, status = 'unknown tool: %s' % tool, 'error'
        except Exception as error:
            text, status = 'host search error: %s' % type(error).__name__, 'error'
        response_path.write_text(json.dumps({'status': status, 'tool': tool, 'text': text,
                                             'checked_epoch': time.time()}, ensure_ascii=False))


HANDLERS = {'mcp_search': serve_mcp_search,
            'sources': process_sources, 'research': serve_research,
            'gpu': process_gpu, 'gpu_control': process_control, 'assets': process_assets,
            'threelc': process_3lc, 'threelc_control': process_3lc_control}


def serve_once(workspaces, handlers=None):
    handlers = handlers or HANDLERS
    with ThreadPoolExecutor(max_workers=len(workspaces) * len(handlers)) as pool:
        futures = [pool.submit(handler, ws) for ws in workspaces for handler in handlers.values()]
        for future in futures:
            future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, action='append', default=[])
    parser.add_argument('--registry', type=Path, help='JSON list of explicit workspace paths')
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--operations', nargs='+', choices=list(HANDLERS))
    parser.add_argument('--heartbeat', type=Path)
    args = parser.parse_args()
    workspaces = args.workspace + ([Path(p) for p in json.loads(args.registry.read_text())] if args.registry else [])
    if not workspaces:
        parser.error('Supply --workspace or --registry; there is no two-task fallback')
    workspaces = list(dict.fromkeys(p.resolve() for p in workspaces))
    handlers = {name: HANDLERS[name] for name in args.operations} if args.operations else HANDLERS
    if args.once:
        serve_once(workspaces,handlers)
        return
    with ThreadPoolExecutor(max_workers=len(workspaces) * len(handlers)) as pool:
        pending = {}
        while workspaces:
            if args.heartbeat:
                args.heartbeat.parent.mkdir(parents=True,exist_ok=True)
                save(args.heartbeat,{'status':'running','checked_epoch':time.time(),'operations':list(handlers)})
            for ws in list(workspaces):
                try:
                    policy(ws)
                except TimeoutError:
                    workspaces.remove(ws)
                    continue
                for name, handler in handlers.items():
                    key = (ws, name)
                    previous = pending.get(key)
                    if previous and not previous.done():
                        continue
                    if previous:
                        try:
                            previous.result()
                        except Exception as error:
                            print(json.dumps({'workspace': str(ws), 'operation': name, 'error_type': type(error).__name__}), flush=True)
                    pending[key] = pool.submit(handler, ws)
            time.sleep(2)


if __name__ == '__main__':
    main()
