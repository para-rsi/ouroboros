"""Public research MCP tool plugin: web_search, web_fetch, paper_search, deep_research, kaggle_read, public_sources, public_asset."""
import time
import uuid

from rsi_agent.tool_plugins.base import (
    A, I, S, ToolPlugin, file_queue_request, read_json_or_empty, schema, wait_file_response, write_json_atomic,
)

PUBLIC_TOOLS = {
    'web_search', 'web_fetch', 'paper_search', 'deep_research',
    'kaggle_read', 'public_sources', 'public_asset',
}


class PublicResearchToolPlugin(ToolPlugin):
    name = 'public_research'

    def tool_schemas(self):
        return [
            {'name': 'web_search', 'description': 'Search public sources through the bound factual service. No strategy generation.',
             'inputSchema': schema({'query': S, 'count': I}, ['query'])},
            {'name': 'web_fetch', 'description': 'Read the requested public page through the bound service. Supports optional offset and max_chars (up to 200000) to paginate large texts without truncation.',
             'inputSchema': schema({'url': S, 'offset': I, 'max_chars': I}, ['url'])},
            {'name': 'paper_search', 'description': 'Search arXiv and OpenAlex scholarly papers (short 2-5 word queries, sort=relevance|date|citations, optional year_from) or run 1-hop forward citation snowballing via citations_of (arXiv ID, OpenAlex ID, DOI, or title) to uncover recent citing breakthroughs.',
             'inputSchema': schema({'query': S, 'citations_of': S, 'sources': A,
                                    'sort': {'type': 'string', 'enum': ['relevance', 'date', 'citations']},
                                    'year_from': I, 'count': I})},
            {'name': 'deep_research', 'description': 'Run a host-side 4-step deep literature/web research loop (short-query EN+ZH decomposition -> parallel arXiv + OpenAlex + 1-hop citation snowballing + web search -> targeted fetch -> isolated synthesis) and return a compact cited brief plus saved report_path without bloating context.',
             'inputSchema': schema({'question': S, 'seed_papers': A, 'domains': A,
                                    'year_from': I, 'max_papers': I, 'fetch_top': I}, ['question'])},
            {'name': 'kaggle_read', 'description': 'Read live rules, discussions, public code and standings (discussion_read/rules support optional offset and max_chars up to 200000). Never submits.',
             'inputSchema': schema({'action': {'type': 'string', 'enum': ['rules', 'leaderboard', 'discussion_list', 'discussion_read', 'code_list', 'code_read']},
                                    'competition': S, 'url': S, 'ref': S, 'version': S, 'cell': I, 'full': {'type': 'boolean'},
                                    'sort': S, 'direction': S, 'page': I, 'limit': I, 'offset': I, 'max_chars': I}, ['action'])},
            {'name': 'public_sources', 'description': 'Request an on-demand public-source snapshot, not a preselected answer.',
             'inputSchema': schema({'id': S}, ['id'])},
            {'name': 'public_asset', 'description': 'Request/poll a public Kaggle dataset (optional files/file_name for targeted single-file download instead of whole archive)/model/kernel_output (alias kernel) asset, HF model (kind=hf, ref=owner/model[@revision], optional list_files=true to preview filenames/sizes before downloading, allow_patterns/ignore_patterns globs), HF dataset (kind=hf_dataset, ref=owner/dataset[@revision], optional list_files=true, allow_patterns/ignore_patterns), public GitHub repo (kind=github), task-local Python package overlay (kind=python, optional python_version, include_deps=true, exclude_packages), or isolated task-local uv virtualenv (kind=python_venv, ref/packages as PyPI requirements, optional inherit_runtime_site=true/false, exclude_packages — returns workspace_relative_python with zero external symlinks). Reuse id only for identical work.',
             'inputSchema': schema({'id': S, 'kind': S, 'ref': S, 'mode': S, 'version': S, 'python_version': S,
                                    'include_deps': {'type': 'boolean'}, 'exclude_packages': A, 'packages': A,
                                    'inherit_runtime_site': {'type': 'boolean'}, 'list_files': {'type': 'boolean'},
                                    'allow_patterns': A, 'ignore_patterns': A,
                                    'files': A, 'file_name': S}, ['id', 'kind', 'ref'])},
        ]

    def check_health(self, workspace, active_caps, requested_tool=None):
        needs = bool(PUBLIC_TOOLS.intersection(active_caps)) if requested_tool is None else requested_tool in PUBLIC_TOOLS
        if needs:
            service = read_json_or_empty(workspace / 'artifacts/mcp-search/service.json')
            if service.get('status') != 'running' or time.time() - service.get('checked_epoch', 0) > 15:
                raise ValueError('The registered research service is not running; start it before the research agent')

    def invoke(self, workspace, tool, args, deadline):
        if tool in ('web_search', 'web_fetch', 'paper_search', 'deep_research', 'kaggle_read'):
            rid = uuid.uuid4().hex
            folder = workspace / 'artifacts/mcp-search'
            write_json_atomic(folder / ('req-' + rid + '.json'), {
                'id': rid, 'tool': tool, 'arguments': args,
                'deadline_epoch': deadline, 'created_epoch': time.time(),
            })
            return wait_file_response(folder / ('resp-' + rid + '.json'), deadline)
        kind = {'public_sources': 'PUBLIC_SOURCE', 'public_asset': 'PUBLIC_ASSET'}[tool]
        rid = args.get('id')
        if not isinstance(rid, str) or not rid:
            raise ValueError('Use a stable request id and reuse it when polling/recovering')
        return file_queue_request(workspace, kind, rid, args, deadline, terminal=False)

    def host_services(self, workspace, settings, binding, host_source, active_caps):
        if not (set(active_caps) & PUBLIC_TOOLS):
            return []
        return [{
            'name': 'research',
            'command': [settings['research_service_python'], '-m', 'rsi_agent.host_tools.service', '--workspace', str(workspace)],
            'heartbeat': str(workspace / 'artifacts/mcp-search/service.json'),
            'pythonpath': settings.get('research_service_pythonpath'),
            'environment_file': settings.get('host_environment_file'),
            'credential_bindings': settings.get('credential_bindings', {}),
        }]
