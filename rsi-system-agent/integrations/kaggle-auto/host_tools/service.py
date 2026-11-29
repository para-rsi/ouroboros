"""Serve public research and downloads for explicitly registered workspaces.

Run on the host with its own approved credential store, separately from the research agent.
This service has no competition submission, model-research or GPU scheduler.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from rsi_agent.host_tools.io import load, save
from rsi_agent.host_tools.policy import _begin, policy, run_bounded
from rsi_agent.host_tools.sources import prepare_sources
from rsi_agent.host_tools.assets import process_assets, public_download_environment
from rsi_agent.tools import PUBLIC_TOOLS

CAPABILITIES = PUBLIC_TOOLS


def _optional_binding(workspace):
    if not workspace:
        return {}
    try:
        data = load(Path(workspace) / 'control/BASELINE_SUPPORT.json')
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def execute(tool, arguments, workspace, end):
    if tool == 'web_search':
        from rsi_agent.host_tools.search import search, facts_block
        count = max(1, min(20, int(arguments.get('count') or 8)))
        timeout = max(.1, min(60, end-time.time()))
        return {'status': 'ok', 'text': facts_block(search(arguments['query'], count, timeout=timeout), max_items=count)}
    if tool == 'web_fetch':
        from rsi_agent.host_tools.search import fetch
        offset = max(0, int(arguments.get('offset') or 0))
        max_chars = max(1, min(200000, int(arguments.get('max_chars') or 60000)))
        title, text = fetch(arguments['url'], timeout=max(1, min(60, end-time.time())))
        end_idx = min(len(text), offset + max_chars)
        return {'status': 'ok' if text else 'empty', 'title': title,
                'offset': offset, 'total_chars': len(text),
                'next_offset': end_idx if end_idx < len(text) else None,
                'text': text[offset:end_idx], 'truncated': end_idx < len(text)}
    if tool == 'paper_search':
        from rsi_agent.host_tools.academic import paper_search
        timeout = max(2.0, min(60.0, end - time.time()))
        binding = _optional_binding(workspace)
        cache_dir = binding.get('paper_search_cache_dir') or (
            str(Path(workspace) / 'artifacts/mcp-search/paper-cache') if workspace else None
        )
        return paper_search(
            query=arguments.get('query', ''),
            sources=arguments.get('sources'),
            sort=arguments.get('sort') or 'relevance',
            year_from=arguments.get('year_from'),
            citations_of=arguments.get('citations_of'),
            count=arguments.get('count') or 10,
            timeout=timeout,
            cache_dir=cache_dir,
        )
    if tool == 'deep_research':
        from rsi_agent.host_tools.deep_research import deep_research
        timeout = max(10.0, min(180.0, end - time.time()))
        binding = _optional_binding(workspace)
        return deep_research(
            question=arguments['question'],
            seed_papers=arguments.get('seed_papers'),
            domains=arguments.get('domains'),
            year_from=arguments.get('year_from'),
            max_papers=arguments.get('max_papers') or 12,
            fetch_top=arguments.get('fetch_top') if arguments.get('fetch_top') is not None else 2,
            workspace=workspace,
            timeout=timeout,
            research_store_dir=binding.get('research_store_dir'),
            context_hint=arguments.get('context_hint') or binding.get('research_context_hint'),
        )
    if tool != 'kaggle_read':
        raise ValueError('Unsupported public research tool')
    action = arguments['action']
    if action in ('discussion_list', 'discussion_read', 'rules'):
        module = 'rsi_agent.host_tools.discussions'
        target = arguments['url'] if action == 'discussion_read' else arguments['competition']
        command = [sys.executable, '-m', module, action, target]
        if action == 'discussion_list':
            for key in ('sort', 'page', 'limit'):
                if key in arguments:
                    command += ['--'+key, str(arguments[key])]
        else:
            if arguments.get('offset') is not None:
                command += ['--offset', str(int(arguments['offset']))]
            if arguments.get('max_chars') is not None:
                command += ['--max-chars', str(int(arguments['max_chars']))]
    elif action == 'code_read':
        command = [sys.executable, '-m', 'rsi_agent.host_tools.code', arguments['ref']]
        for key in ('version', 'cell'):
            if key in arguments:
                command += ['--'+key, str(arguments[key])]
        if arguments.get('full'):
            command += ['--full']
    elif action in ('leaderboard', 'code_list'):
        command = [sys.executable, '-m', 'rsi_agent.host_tools.web', action, arguments['competition']]
        for key in ('sort', 'page', 'limit', 'direction'):
            if key in arguments:
                command += ['--'+key, str(arguments[key])]
        if action == 'code_list' and 'direction' not in arguments:
            command += ['--direction', policy(workspace)['direction']]
    else:
        raise ValueError('Unsupported Kaggle read action')
    # The request-owning outer process group also contains browser descendants.
    result = subprocess.run(command, timeout=max(.1, min(300, end-time.time())),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        value = json.loads(result.stdout)
    except ValueError:
        return {'status': 'error', 'error_type': 'ReaderProcessFailed', 'exit_code': result.returncode}
    if result.returncode:
        value['status'] = 'error'
    return value


def serve_research(workspace):
    end = policy(workspace)['deadline_epoch']
    folder = workspace / 'artifacts/mcp-search'
    for request in sorted(folder.glob('req-*.json')):
        response = folder / request.name.replace('req-', 'resp-', 1)
        if response.exists():
            continue
        try:
            data = load(request)
            if data['tool'] not in policy(workspace)['tool_capabilities']:
                raise ValueError('Tool is not registered for this workspace')
            request_end = min(end, data['deadline_epoch'])
            if time.time() >= request_end:
                raise TimeoutError('Original request deadline exhausted')
            run_bounded([sys.executable, '-m', __spec__.name, '--workspace', str(workspace),
                         '--read-once', str(request)], request_end,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if not response.exists():
                raise RuntimeError('Research reader did not deliver its response')
            continue
        except Exception as error:
            result = {'status': 'error', 'error_type': type(error).__name__}
        save(response, {**result, 'checked_epoch': time.time()})


def read_once(workspace, request):
    data = load(request)
    end = min(policy(workspace)['deadline_epoch'], data['deadline_epoch'])
    if time.time() >= end:
        raise TimeoutError('Original request deadline exhausted')
    try:
        result = execute(data['tool'], data['arguments'], workspace, end)
    except Exception as error:
        # Keep the actionable failure layer; never serialize headers, keys or raw bodies.
        result={'status':'error','error_type':type(error).__name__}
        status=getattr(error,'code',getattr(error,'status',None))
        if type(status) is int:result['http_status']=status
    response = request.with_name(request.name.replace('req-', 'resp-', 1))
    save(response, {**result, 'checked_epoch': time.time()})


def source_once(workspace):
    binding = policy(workspace)
    pending = _begin(workspace, 'PUBLIC_SOURCE')
    if pending is None:
        return
    request, record, response, receipt = pending
    try:
        result = prepare_sources(binding['competition'], workspace/'artifacts/public-sources',
                                 direction=binding['direction'])
        receipt.update(status=result['status'], result=result)
    except Exception as error:
        receipt.update(status='failed', error_type=type(error).__name__)
    receipt['ended_epoch'] = time.time()
    save(record, receipt)
    save(response, receipt)


def serve_sources(workspace):
    return serve_file_request(workspace, 'PUBLIC_SOURCE', '--sources-once')


def serve_assets(workspace):
    return serve_file_request(workspace, 'PUBLIC_ASSET', '--assets-once')


def serve_file_request(workspace, kind, option):
    request = workspace/(kind+'_REQUEST.json')
    if not request.exists():
        return
    rid = load(request).get('id')
    record = workspace/'control/support-receipts'/kind.lower()/(str(rid)+'.json')
    if record.exists():
        receipt = load(record)
        if receipt.get('request') != load(request):
            raise ValueError('The request id already names different work')
        save(workspace/(kind+'_RESPONSE.json'), receipt)
        return
    try:
        return run_bounded([sys.executable, '-m', __spec__.name, '--workspace', str(workspace), option],
                           policy(workspace)['deadline_epoch'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        receipt = load(record) if record.exists() else {'id': rid, 'request': load(request)}
        receipt.update(status='failed', error_type='OriginalDeadlineReached', ended_epoch=time.time())
        save(record, receipt)
        save(workspace/(kind+'_RESPONSE.json'), receipt)


def serve_registered(workspace, binding, provided):
    handlers = {'research': serve_research, 'sources': serve_sources, 'assets': serve_assets}
    if 'public_sources' not in provided:
        handlers.pop('sources')
    if 'public_asset' not in provided:
        handlers.pop('assets')
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {}
        while time.time() < binding['deadline_epoch']:
            save(workspace/'artifacts/mcp-search/service.json',
                 {'status': 'running', 'checked_epoch': time.time(), 'capabilities': sorted(provided)})
            for name, handler in handlers.items():
                old = pending.get(name)
                if old is not None and not old.done():
                    continue
                if old is not None:
                    try:
                        old.result()
                    except Exception as error:
                        print(json.dumps({'operation': name, 'error_type': type(error).__name__}), flush=True)
                pending[name] = pool.submit(handler, workspace)
            time.sleep(.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--sources-once', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--assets-once', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--read-once', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    binding = policy(workspace)
    declared = set(binding.get('tool_capabilities', []))
    provided = declared & CAPABILITIES
    if not provided:
        parser.error('Bind tool_capabilities to the public tools this service actually provides')
    os.environ.update(public_download_environment('research'))
    if args.read_once:
        read_once(workspace, args.read_once)
        return
    if args.sources_once:
        if 'public_sources' not in declared:
            parser.error('Source discovery is not registered')
        source_once(workspace)
        return
    if args.assets_once:
        if 'public_asset' not in provided:
            parser.error('Public asset access is not registered')
        process_assets(workspace)
        return
    serve_registered(workspace, binding, provided)


if __name__ == '__main__':
    main()
