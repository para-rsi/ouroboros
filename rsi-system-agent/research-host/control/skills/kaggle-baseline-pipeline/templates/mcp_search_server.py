#!/usr/bin/env python3
"""Minimal stdio MCP server: web_search / web_fetch / kaggle_read mediated by the host search worker.

The sandbox holds no credentials. Each tool call writes a request file under
artifacts/mcp-search/ and waits for the host worker's response file.
Protocol: MCP JSON-RPC 2.0 over newline-delimited stdio (initialize, tools/list, tools/call).
"""
import json
import os
import sys
import time
import uuid
from pathlib import Path

WS = Path(os.environ.get("MCP_WORKSPACE") or Path.cwd())
DIR = WS / 'artifacts' / 'mcp-search'
DIR.mkdir(parents=True, exist_ok=True)
LOG = DIR / 'server.log'
TIMEOUT = 300

TOOLS = [
    {'name': 'web_search',
     'description': 'Facts-only web search through the host service (DeepSeek Search API). Returns sources with URLs and snippets. Use for discovering official rules, discussions, public solutions, leaks/pitfalls, external data. Do not use it to ask for methods; verify sources yourself.',
     'inputSchema': {'type': 'object',
                     'properties': {'query': {'type': 'string', 'description': 'search query; supports site:, lang:, after:, "phrase"'},
                                    'count': {'type': 'integer', 'minimum': 1, 'maximum': 20, 'default': 8}},
                     'required': ['query']}},
    {'name': 'web_fetch',
     'description': 'Fetch a URL as Markdown through the host service (DeepSeek Fetch API).',
     'inputSchema': {'type': 'object',
                     'properties': {'url': {'type': 'string'}},
                     'required': ['url']}},
    {'name': 'kaggle_read',
     'description': 'Read live Kaggle leaderboard/discussions/rules/public code through host authenticated APIs or browser. Read-only; never posts or submits. Actions: leaderboard, discussion_list, discussion_read, rules, code_list, code_read. rules returns official competition-specific and foundational rules. code_list discovers public notebooks with score/votes/update time; code_read returns notebook structure, then a full cell (cell=N) or the whole source (full=true). Prefer this over any static public-source score packet; a score badge is not execution evidence.',
     'inputSchema': {'type': 'object',
                     'properties': {
                         'action': {'type': 'string', 'enum': ['leaderboard', 'discussion_list', 'discussion_read', 'code_list', 'code_read','rules']},
                         'competition': {'type': 'string', 'description': 'competition slug, e.g. one-dollar'},
                         'url': {'type': 'string', 'description': 'full discussion URL for discussion_read'},
                         'ref': {'type': 'string', 'description': 'owner/kernel-slug for code_read'},
                         'version': {'type': 'string', 'description': 'optional kernel version for code_read'},
                         'cell': {'type': 'integer', 'minimum': 0, 'description': 'return this cell in full'},
                         'full': {'type': 'boolean', 'description': 'return the complete notebook source'},
                         'sort': {'type': 'string', 'enum': ['score', 'updated', 'votes'], 'default': 'score'},
                         'direction': {'type': 'string', 'enum': ['higher', 'lower'], 'description': 'verified metric direction; defaults to the current task binding'},
                         'page': {'type': 'integer', 'minimum': 1, 'default': 1},
                         'limit': {'type': 'integer', 'minimum': 1, 'maximum': 100, 'default': 30}},
                     'required': ['action']}},
]


def log(msg):
    try:
        with LOG.open('a') as f:
            f.write(json.dumps({'at': time.time(), 'msg': msg}) + '\n')
    except OSError:
        pass


def send(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + '\n')
    sys.stdout.flush()


def call_host(tool, arguments):
    rid = uuid.uuid4().hex[:12]
    deadline = time.time() + TIMEOUT
    policy = WS / 'control/BASELINE_SUPPORT.json'
    if policy.is_file():
        deadline = min(deadline, json.loads(policy.read_text())['deadline_epoch'])
    if time.time() >= deadline:
        return 'Original task deadline exhausted', False
    request = {'id': rid, 'tool': tool, 'arguments': arguments, 'created_epoch': time.time(),
               'deadline_epoch': deadline}
    (DIR / ('req-%s.json' % rid)).write_text(json.dumps(request, ensure_ascii=False))
    response_path = DIR / ('resp-%s.json' % rid)
    while time.time() < deadline:
        if response_path.exists():
            try:
                data = json.loads(response_path.read_text())
            except ValueError:
                time.sleep(0.2)
                continue
            return data.get('text', ''), data.get('status') == 'ok'
        time.sleep(0.25)
    return 'host search timed out at the request/task deadline', False


def handle(msg):
    method = msg.get('method')
    mid = msg.get('id')
    if method == 'initialize':
        return {'jsonrpc': '2.0', 'id': mid,
                'result': {'protocolVersion': '2024-11-05',
                           'capabilities': {'tools': {}},
                           'serverInfo': {'name': 'search', 'version': '1.0'}}}
    if method == 'notifications/initialized':
        return None
    if method == 'tools/list':
        return {'jsonrpc': '2.0', 'id': mid, 'result': {'tools': TOOLS}}
    if method == 'tools/call':
        params = msg.get('params') or {}
        name = params.get('name')
        args = params.get('arguments') or {}
        if name not in ('web_search', 'web_fetch', 'kaggle_read'):
            return {'jsonrpc': '2.0', 'id': mid,
                    'result': {'content': [{'type': 'text', 'text': 'unknown tool: %s' % name}], 'isError': True}}
        log({'tool': name, 'args': args})
        text, ok = call_host(name, args)
        return {'jsonrpc': '2.0', 'id': mid,
                'result': {'content': [{'type': 'text', 'text': text}], 'isError': not ok}}
    if method in ('ping',):
        return {'jsonrpc': '2.0', 'id': mid, 'result': {}}
    return {'jsonrpc': '2.0', 'id': mid,
            'error': {'code': -32601, 'message': 'method not found: %s' % method}}


def main():
    log({'start': str(WS)})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        try:
            response = handle(msg)
        except Exception as e:  # never kill the server on one bad call
            response = {'jsonrpc': '2.0', 'id': msg.get('id'),
                        'error': {'code': -32603, 'message': '%s: %s' % (type(e).__name__, e)}}
        if response is not None:
            send(response)


if __name__ == '__main__':
    main()
