"""Host-side 4-step Deep Research orchestrator for RSI agents.

Pipeline (all executed on the host to keep sandboxed agent context small and clean):
1. Short-query decomposition (LLM-guided EN+ZH queries + neighbor-task queries + citation anchors).
2. Parallel multi-source fan-out: arXiv Atom API + OpenAlex API + 1-hop forward citation snowballing + DeepSeek Web Search.
3. Lightweight targeted fetch (enrich arXiv IDs discovered via web search + optional fetch of top web pages).
4. Isolated fast-model synthesis producing a compact, strictly grounded <4 KB cited Markdown brief,
   persisted under `<workspace>/artifacts/research/` when a workspace is bound.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from rsi_agent.host_tools import academic, search

_DEFAULT_LLM_URL = 'https://api.deepseek.com/chat/completions'
_DEFAULT_LLM_MODEL = 'deepseek-chat'
_RETRY_HTTP_CODES = {429, 500, 502, 503, 504}


def _llm_config():
    url = os.environ.get('RSI_DEEP_RESEARCH_LLM_URL') or _DEFAULT_LLM_URL
    model = os.environ.get('RSI_DEEP_RESEARCH_MODEL') or _DEFAULT_LLM_MODEL
    key = os.environ.get('RSI_DEEP_RESEARCH_LLM_KEY')
    if not key:
        try:
            key = search._key()
        except Exception:
            key = ''
    return url, model, (key or '').strip()


def _chat_completion(messages, max_tokens=1400, temperature=0.1, timeout=45.0, response_json=False, attempts=4):
    url, model, api_key = _llm_config()
    if not api_key:
        raise RuntimeError('No LLM API key available for deep_research synthesis')
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or '').lower()
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if host in ('127.0.0.1', 'localhost', '::1')
        else urllib.request.build_opener()
    )
    payload = {
        'model': model,
        'messages': messages,
        'max_tokens': int(max_tokens),
        'temperature': float(temperature),
    }
    if response_json:
        payload['response_format'] = {'type': 'json_object'}
    body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    deadline = time.time() + max(5.0, float(timeout))
    last_exc = None
    for attempt in range(max(1, attempts)):
        rem = deadline - time.time()
        if rem <= 1.0:
            break
        req = urllib.request.Request(url, data=body, method='POST')
        req.add_header('Authorization', 'Bearer ' + api_key)
        req.add_header('Content-Type', 'application/json')
        try:
            with opener.open(req, timeout=max(3.0, min(35.0, rem))) as resp:
                data = json.loads(resp.read().decode('utf-8', 'replace'))
            return ((data.get('choices') or [{}])[0].get('message') or {}).get('content') or ''
        except urllib.error.HTTPError as exc:
            if exc.code not in _RETRY_HTTP_CODES or attempt + 1 >= attempts:
                raise
            last_exc = exc
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            if attempt + 1 >= attempts:
                raise
            last_exc = exc
        sleep_s = min(2.0, 0.4 * (2 ** attempt), max(0.0, deadline - time.time() - 1.0))
        if sleep_s > 0:
            time.sleep(sleep_s)
    if last_exc is not None:
        raise last_exc
    raise TimeoutError('LLM completion deadline exhausted')


def _fallback_plan(question, domains, seed_papers):
    q = (question or '').strip()
    ascii_tokens = [t for t in re.findall(r'[A-Za-z0-9][A-Za-z0-9._+-]*', q) if len(t) >= 2]
    ax_q = ' '.join(ascii_tokens[:4]) if ascii_tokens else q[:60]
    arxiv_queries = [ax_q] if ax_q else []
    for dom in (domains or [])[:2]:
        d = str(dom).strip()
        if d and d not in arxiv_queries:
            arxiv_queries.append(d)
    web_queries = [q[:80]]
    if ascii_tokens:
        web_queries.append(' '.join(ascii_tokens[:6]) + f' arXiv {datetime.now().year}')
    anchors = [str(s).strip() for s in (seed_papers or []) if str(s).strip()][:3]
    return {
        'arxiv_queries': arxiv_queries[:4],
        'web_queries': web_queries[:3],
        'anchor_papers': anchors,
    }


def _decompose_question(question, domains, seed_papers, year_from, timeout=20.0):
    now_year = datetime.now().year
    yf = int(year_from) if year_from else max(2024, now_year - 1)
    sys_prompt = (
        'You are a scientific literature search planner. Decompose a research bottleneck into '
        'short, high-recall queries across arXiv, OpenAlex citation graphs, and web search. '
        'Return ONLY valid JSON with keys: "arxiv_queries" (4 strings), '
        '"web_queries" (3 strings), and "anchor_papers" (0-2 strings).\n'
        'Rules:\n'
        '1. Every arxiv_query MUST be strictly 2-3 concrete English technical terms (NEVER long sentences, '
        'NEVER pad with generic words like "optimization", "count", "method", "framework", "analysis").\n'
        '2. Include at least ONE arxiv_query pairing the primary cost/metric with a major neighbor or '
        'flagship benchmark problem while dropping narrow sub-module acronyms (to catch cross-task breakthroughs).\n'
        '3. Include at least ONE arxiv_query focused tightly on the core algorithmic primitive.\n'
        '4. Every web_query MUST be 4-7 words. Include at least 1 English query with recent year '
        f'({now_year}), 1 English neighbor-benchmark query with {now_year}, and 1 Chinese technical query '
        'when the prompt is in Chinese or fast-moving breakthroughs appear in Chinese research news/blogs.\n'
        '5. anchor_papers: 1-2 REAL, well-known seminal paper titles (exact real titles or arXiv IDs, '
        'NEVER invented generic phrases) whose recent citing papers likely contain SOTA improvements.'
    )
    user_payload = {
        'question': question,
        'domains': list(domains or []),
        'seed_papers': list(seed_papers or []),
        'target_year_from': yf,
        'current_year': now_year,
    }
    raw = _chat_completion(
        [{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': json.dumps(user_payload, ensure_ascii=False)}],
        max_tokens=450,
        temperature=0.0,
        timeout=timeout,
        response_json=True,
    )
    m = re.search(r'\{[\s\S]*\}', raw)
    plan = json.loads(m.group(0) if m else raw)
    ax = [str(x).strip() for x in (plan.get('arxiv_queries') or []) if str(x).strip()][:4]
    wq = [str(x).strip() for x in (plan.get('web_queries') or []) if str(x).strip()][:3]
    anchors = []
    for item in list(seed_papers or []) + list(plan.get('anchor_papers') or []):
        s = str(item).strip()
        if s and s not in anchors:
            anchors.append(s)
    return {
        'arxiv_queries': ax or _fallback_plan(question, domains, seed_papers)['arxiv_queries'],
        'web_queries': wq or _fallback_plan(question, domains, seed_papers)['web_queries'],
        'anchor_papers': anchors[:3],
    }


def _query_terms(question, domains, plan):
    blob = ' '.join(
        [question or '']
        + list(domains or [])
        + list(plan.get('arxiv_queries') or [])
        + list(plan.get('web_queries') or [])
    )
    raw = re.findall(r'[A-Za-z0-9][A-Za-z0-9-]{1,}', blob.lower())
    drop = academic._STOPWORDS | academic._SOFT_FILLER | {'arxiv', '2024', '2025', '2026', '2027', 'gate', 'gates', 'circuit', 'circuits'}
    return {t for t in raw if t not in drop and len(t) >= 3}


def _rank_papers(papers, now_year, terms=None, max_papers=12):
    terms = terms or set()

    def score(p):
        yr = p.get('year') or 0
        recency = 2.6 if yr >= now_year else (1.3 if yr >= now_year - 1 else 0.0)
        hits = float(p.get('hit_count') or 1)
        srcs = set(p.get('sources') or [])
        direct_bonus = 1.6 if ('arxiv' in srcs or 'web_arxiv' in srcs) else 0.0
        web_bonus = 1.2 if 'web_arxiv' in srcs else 0.0
        cites = math.log1p(max(0, int(p.get('cited_by_count') or 0))) * 0.35
        text = ((p.get('title') or '') + ' ' + (p.get('abstract') or '')[:600]).lower()
        title_l = (p.get('title') or '').lower()
        overlap = sum(1.2 if t in title_l else 0.5 for t in terms if t in text)
        rel = min(5.5, overlap)
        return (rel + direct_bonus + web_bonus + recency + hits * 1.1 + cites, p.get('published') or '')

    ranked = sorted(papers, key=score, reverse=True)
    if len(ranked) <= max_papers:
        return ranked
    # Channel-balanced top-k: prevent citation-snowball results from crowding out direct arXiv / web_arxiv hits.
    direct = [p for p in ranked if set(p.get('sources') or []) & {'arxiv', 'openalex', 'web_arxiv'}]
    cite_only = [p for p in ranked if not (set(p.get('sources') or []) & {'arxiv', 'openalex', 'web_arxiv'})]
    direct_quota = max(max_papers - max(3, max_papers // 3), min(len(direct), max_papers))
    picked = direct[:direct_quota]
    picked_ids = {id(p) for p in picked}
    for p in cite_only:
        if len(picked) >= max_papers:
            break
        picked.append(p)
        picked_ids.add(id(p))
    for p in ranked:
        if len(picked) >= max_papers:
            break
        if id(p) not in picked_ids:
            picked.append(p)
            picked_ids.add(id(p))
    return sorted(picked, key=score, reverse=True)


def _fallback_synthesis(question, papers, web_results):
    lines = [f'# Deep Research Brief (Deterministic Fallback)\n\n**Question**: {question}\n']
    lines.append('## Top Papers\n')
    lines.append(academic.format_papers_markdown(papers[:10], max_abstract=420))
    if web_results:
        lines.append('\n## Top Web Sources\n')
        for idx, r in enumerate(web_results[:6], 1):
            lines.append(f"{idx}. **{r.get('title', '')}** — {r.get('url', '')}")
            snip = (r.get('summary') or r.get('snippet') or '').strip().replace('\n', ' ')
            if snip:
                lines.append('   ' + snip[:300])
    return '\n'.join(lines)


def _synthesize(question, domains, papers, web_results, fetched_pages, timeout=45.0):
    now_year = datetime.now().year
    evidence_papers = []
    for p in papers[:14]:
        evidence_papers.append({
            'title': p.get('title'),
            'arxiv_id': p.get('arxiv_id') or None,
            'openalex_id': p.get('openalex_id') or None,
            'published': p.get('published'),
            'cited_by_count': p.get('cited_by_count'),
            'sources': p.get('sources'),
            'cited_anchor': p.get('cited_anchor'),
            'url': p.get('url'),
            'abstract': (p.get('abstract') or '')[:900],
        })
    evidence_web = [
        {
            'title': r.get('title'),
            'url': r.get('url'),
            'date': r.get('date'),
            'summary': (r.get('summary') or r.get('snippet') or '')[:450],
        }
        for r in web_results[:8]
    ]
    sys_prompt = (
        'You are a rigorous research synthesis engine for an autonomous ML/algorithm engineering agent. '
        'Synthesize ONLY from the provided retrieved papers, web snippets, and fetched pages. '
        'NEVER fabricate arXiv IDs, titles, authors, numbers, or citations. If experimental conditions '
        'or implementation details are absent from the evidence, explicitly mark them as unverified.\n'
        'Output a concise, high-density Markdown brief (<= 3500 characters) in the same language as the '
        'question (default Chinese if Chinese characters appear, else English) with exactly 3 sections:\n'
        '## 1. 关键前沿突破与文献清单 (Top Breakthroughs & Sources)\n'
        '- Prioritize the newest and highest-leverage findings (especially '
        f'{now_year - 1}–{now_year}), including exact arXiv ID / URL, date, headline improvement, and core mechanism.\n'
        '## 2. 可迁移的核心算法思路与假设 (Actionable Techniques & Hypotheses)\n'
        '- Concrete algorithmic mechanisms transferable to the stated bottleneck, applicability conditions, and risks/unknowns.\n'
        '## 3. 优先验证与精读建议 (Next Reads & Experiments)\n'
        '- 2-4 concrete verification experiments or primary papers/codebases to inspect next.'
    )
    payload = {
        'question': question,
        'domains': list(domains or []),
        'papers': evidence_papers,
        'web_results': evidence_web,
        'fetched_excerpts': fetched_pages,
    }
    return _chat_completion(
        [{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}],
        max_tokens=1700,
        temperature=0.1,
        timeout=timeout,
    ).strip()


def _format_report_markdown(stamp, question, plan, summary, papers, web_results, warnings):
    parts = [
        f'# Deep Research Report ({stamp})\n',
        f'- **Question**: {question}',
        f"- **arXiv queries**: {', '.join(plan.get('arxiv_queries') or [])}",
        f"- **Web queries**: {', '.join(plan.get('web_queries') or [])}",
        f"- **Citation anchors**: {', '.join(plan.get('anchor_papers') or []) or '(none)'}",
    ]
    if warnings:
        parts.append(f"- **Warnings**: {'; '.join(warnings)}")
    parts.append('\n---\n')
    parts.append(summary)
    parts.append('\n\n---\n## Raw Retrieved Papers\n')
    parts.append(academic.format_papers_markdown(papers, max_abstract=500))
    if web_results:
        parts.append('\n\n## Raw Web Results\n')
        for idx, r in enumerate(web_results[:10], 1):
            parts.append(f"{idx}. [{r.get('date') or '-'}] **{r.get('title', '')}** — {r.get('url', '')}")
    return '\n'.join(parts) + '\n'


def _save_report(workspace, question, plan, summary, papers, web_results, warnings):
    if not workspace:
        return None
    ws = Path(workspace)
    out_dir = ws / 'artifacts' / 'research'
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    fname = f'deep-research-{stamp}-{uuid.uuid4().hex[:6]}.md'
    path = out_dir / fname
    path.write_text(_format_report_markdown(stamp, question, plan, summary, papers, web_results, warnings), encoding='utf-8')
    try:
        return str(path.relative_to(ws))
    except ValueError:
        return str(path)


def research_dedup_key(question, domains=None, year_from=None, seed_papers=None):
    """Canonical normalized key for cross-turn / cross-role deep_research deduplication."""
    norm_q = re.sub(r'\s+', ' ', (question or '').strip().lower())
    norm_doms = sorted({re.sub(r'\s+', ' ', str(d).strip().lower()) for d in (domains or []) if str(d).strip()})
    norm_seeds = sorted({re.sub(r'\s+', ' ', str(s).strip().lower()) for s in (seed_papers or []) if str(s).strip()})
    payload = json.dumps({
        'q': norm_q,
        'domains': norm_doms,
        'year_from': int(year_from) if year_from is not None else None,
        'seed_papers': norm_seeds,
    }, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _extract_summary_lines(summary, limit=3, max_line_chars=160):
    lines = []
    for raw in str(summary or '').splitlines():
        s = raw.strip()
        if not s or s.startswith('#') or s == '---':
            continue
        clean = re.sub(r'^[-*•\d.)\s]+', '', s).strip()
        if not clean:
            continue
        lines.append(clean[:max_line_chars])
        if len(lines) >= limit:
            break
    return lines


def _atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


def _load_research_index(store_dir):
    idx_path = Path(store_dir) / 'INDEX.json'
    if not idx_path.is_file():
        return {'version': 1, 'items': []}
    try:
        data = json.loads(idx_path.read_text(encoding='utf-8'))
        if isinstance(data, dict) and isinstance(data.get('items'), list):
            return data
    except (OSError, ValueError):
        pass
    return {'version': 1, 'items': []}


def _find_cached_research(store_dir, dedup_key):
    if not store_dir:
        return None
    store = Path(store_dir)
    idx = _load_research_index(store)
    for item in reversed(idx.get('items') or []):
        if not isinstance(item, dict) or item.get('normalized_key') != dedup_key:
            continue
        report_p = Path(item.get('report_path') or '')
        if not report_p.is_file() and item.get('report_file'):
            report_p = store / item['report_file']
        if not report_p.is_file():
            continue
        meta_p = store / f"{item.get('id', '')}.meta.json"
        meta = {}
        if meta_p.is_file():
            try:
                loaded = json.loads(meta_p.read_text(encoding='utf-8'))
                if isinstance(loaded, dict):
                    meta = loaded
            except (OSError, ValueError):
                meta = {}
        summary = meta.get('summary')
        if not summary:
            try:
                summary = report_p.read_text(encoding='utf-8', errors='replace')[:4000]
            except OSError:
                continue
        return {
            'status': 'ok',
            'summary': summary,
            'report_path': str(report_p),
            'store_report_path': str(report_p),
            'research_id': item.get('id'),
            'queries_used': meta.get('queries_used') or {},
            'papers': meta.get('papers') or [],
            'web_results': meta.get('web_results') or [],
            'warnings': [],
            'deduped': True,
            'completed_at': item.get('created_utc'),
        }
    return None


def _persist_research_store(store_dir, dedup_key, question, domains, year_from, seed_papers,
                            plan, summary, papers, web_results, warnings, compact_papers, compact_web):
    if not store_dir:
        return None, None
    store = Path(store_dir)
    store.mkdir(parents=True, exist_ok=True)
    lock_path = store / '.index.lock'
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    entry_id = f'dr-{stamp}-{uuid.uuid4().hex[:6]}'
    fname = f'{entry_id}.md'
    report_path = store / fname
    meta_path = store / f'{entry_id}.meta.json'
    created_utc = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    md_text = _format_report_markdown(stamp, question, plan, summary, papers, web_results, warnings)
    meta_payload = {
        'id': entry_id,
        'question': question,
        'normalized_key': dedup_key,
        'summary': summary,
        'queries_used': plan,
        'papers': compact_papers,
        'web_results': compact_web,
        'created_utc': created_utc,
    }
    with lock_path.open('a+', encoding='utf-8') as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            idx = _load_research_index(store)
            for existing in idx.get('items') or []:
                if isinstance(existing, dict) and existing.get('normalized_key') == dedup_key:
                    ep = Path(existing.get('report_path') or '')
                    if ep.is_file():
                        return existing.get('id'), str(ep)
            _atomic_write_text(report_path, md_text)
            _atomic_write_text(meta_path, json.dumps(meta_payload, ensure_ascii=False))
            idx.setdefault('items', []).append({
                'id': entry_id,
                'question': question,
                'normalized_key': dedup_key,
                'domains': list(domains or []),
                'year_from': int(year_from) if year_from is not None else None,
                'seed_papers': list(seed_papers or []),
                'summary_lines': _extract_summary_lines(summary),
                'report_file': fname,
                'report_path': str(report_path),
                'created_utc': created_utc,
                'created_epoch': time.time(),
                'paper_count': len(compact_papers),
                'web_count': len(compact_web),
            })
            _atomic_write_text(store / 'INDEX.json', json.dumps(idx, ensure_ascii=False, indent=2))
            return entry_id, str(report_path)
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def deep_research(question, seed_papers=None, domains=None, year_from=None,
                  max_papers=12, fetch_top=2, workspace=None, timeout=150.0,
                  research_store_dir=None):
    """Run the 4-step host-side deep research loop and return a compact cited brief."""
    q = (question or '').strip()
    if not q:
        raise ValueError('question is required for deep_research')
    dedup_key = research_dedup_key(q, domains=domains, year_from=year_from, seed_papers=seed_papers)
    if research_store_dir:
        cached = _find_cached_research(research_store_dir, dedup_key)
        if cached is not None:
            return cached
    deadline = time.time() + max(15.0, float(timeout))
    max_papers = max(3, min(20, int(max_papers or 12)))
    fetch_top = max(0, min(3, int(fetch_top if fetch_top is not None else 2)))
    now_year = datetime.now().year
    warnings = []

    # Step 1: Query decomposition
    try:
        plan = _decompose_question(q, domains, seed_papers, year_from, timeout=min(22.0, max(6.0, deadline - time.time())))
    except Exception as exc:
        warnings.append(f'decompose_fallback:{type(exc).__name__}')
        plan = _fallback_plan(q, domains, seed_papers)

    # Step 2: Multi-source parallel fan-out (arXiv + OpenAlex + citation snowballing + web search)
    fanout_budget = max(8.0, min(45.0, (deadline - time.time()) * 0.45))
    raw_papers = []
    raw_web = []
    futures = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for idx, aq in enumerate(plan['arxiv_queries']):
            futures.append(('arxiv_date:' + aq, 'paper', pool.submit(
                academic.search_arxiv, aq, max_results=6, sort='date', year_from=year_from, timeout=fanout_budget
            )))
            if idx < 2:
                futures.append(('arxiv_rel:' + aq, 'paper', pool.submit(
                    academic.search_arxiv, aq, max_results=5, sort='relevance', year_from=year_from, timeout=fanout_budget
                )))
                futures.append(('openalex:' + aq, 'paper', pool.submit(
                    academic.search_openalex, aq, max_results=6, sort='date', year_from=year_from, timeout=fanout_budget
                )))
        for anchor in plan['anchor_papers']:
            futures.append(('cite:' + anchor, 'cite', pool.submit(
                academic.forward_citations, anchor, max_results=8, year_from=year_from, timeout=fanout_budget
            )))
        for wq in plan['web_queries']:
            futures.append(('web:' + wq, 'web', pool.submit(
                search.search, wq, count=6, timeout=fanout_budget
            )))

        for label, kind, fut in futures:
            try:
                res = fut.result()
                if kind == 'paper':
                    raw_papers.extend(res or [])
                elif kind == 'cite':
                    if res.get('warning'):
                        warnings.append(res['warning'])
                    raw_papers.extend(res.get('citations') or [])
                elif kind == 'web':
                    raw_web.extend(res or [])
            except Exception as exc:
                warnings.append(f'{label}:{type(exc).__name__}')

    # Deduplicate web hits and enrich any newly spotted arXiv IDs via arXiv Atom id_list
    web_seen = set()
    web_results = []
    discovered_arxiv_ids = []
    for r in raw_web:
        url = (r.get('url') or '').strip()
        if not url or url in web_seen:
            continue
        web_seen.add(url)
        web_results.append(r)
        for aid in academic.extract_arxiv_ids(url + ' ' + str(r.get('title') or '') + ' ' + str(r.get('summary') or '')):
            if aid not in discovered_arxiv_ids:
                discovered_arxiv_ids.append(aid)

    # Step 3: Lightweight targeted fetch of top non-arXiv web hits (also mines arXiv IDs linked from blogs/news)
    fetched_pages = []
    if fetch_top > 0 and web_results and (deadline - time.time()) > 20.0:
        fetch_candidates = [
            r for r in web_results
            if 'arxiv.org' not in (r.get('url') or '').lower()
        ][:fetch_top]
        fetch_timeout = min(20.0, max(5.0, (deadline - time.time()) * 0.22))
        if fetch_candidates:
            with ThreadPoolExecutor(max_workers=len(fetch_candidates)) as pool:
                futs = [(r, pool.submit(search.fetch, r['url'], timeout=fetch_timeout)) for r in fetch_candidates]
                for r, fut in futs:
                    try:
                        title, body = fut.result()
                        if body:
                            for aid in academic.extract_arxiv_ids(body[:12000]):
                                if aid not in discovered_arxiv_ids:
                                    discovered_arxiv_ids.append(aid)
                            fetched_pages.append({
                                'title': title or r.get('title'),
                                'url': r['url'],
                                'excerpt': body[:2800],
                            })
                    except Exception as exc:
                        warnings.append(f"fetch:{type(exc).__name__}")

    papers = academic.dedupe_papers(raw_papers)
    existing_bare = {p.get('bare_arxiv_id') for p in papers if p.get('bare_arxiv_id')}
    missing_arxiv = [aid for aid in discovered_arxiv_ids if aid not in existing_bare]
    if missing_arxiv and (deadline - time.time()) > 12.0:
        try:
            enriched = academic.fetch_arxiv_by_ids(missing_arxiv[:8], timeout=min(15.0, deadline - time.time() - 8.0))
            for item in enriched:
                item['sources'] = ['web_arxiv']
            papers = academic.dedupe_papers(papers + enriched)
        except Exception as exc:
            warnings.append(f'web_arxiv_enrich:{type(exc).__name__}')

    terms = _query_terms(q, domains, plan)
    papers = _rank_papers(papers, now_year, terms=terms, max_papers=max_papers)

    if not papers and not web_results:
        return {
            'status': 'error',
            'error_type': 'NoResearchEvidence',
            'queries_used': plan,
            'warnings': warnings,
            'papers': [],
            'web_results': [],
            'summary': '',
        }

    # Step 4: Isolated host-side synthesis
    synth_timeout = max(10.0, min(50.0, deadline - time.time() - 2.0))
    try:
        summary = _synthesize(q, domains, papers, web_results, fetched_pages, timeout=synth_timeout)
        if not summary:
            raise ValueError('Empty synthesis response')
    except Exception as exc:
        warnings.append(f'synthesize_fallback:{type(exc).__name__}')
        summary = _fallback_synthesis(q, papers, web_results)

    report_path = None
    try:
        report_path = _save_report(workspace, q, plan, summary, papers, web_results, warnings)
    except Exception as exc:
        warnings.append(f'save_report:{type(exc).__name__}')

    compact_papers = [
        {
            'title': p.get('title'),
            'arxiv_id': p.get('arxiv_id') or None,
            'openalex_id': p.get('openalex_id') or None,
            'published': p.get('published'),
            'cited_by_count': p.get('cited_by_count'),
            'sources': p.get('sources'),
            'url': p.get('url'),
        }
        for p in papers
    ]
    compact_web = [
        {'title': r.get('title'), 'url': r.get('url'), 'date': r.get('date')}
        for r in web_results[:8]
    ]
    research_id = None
    store_report_path = None
    if research_store_dir:
        try:
            research_id, store_report_path = _persist_research_store(
                research_store_dir, dedup_key, q, domains, year_from, seed_papers,
                plan, summary, papers, web_results, warnings, compact_papers, compact_web,
            )
        except Exception as exc:
            warnings.append(f'save_research_store:{type(exc).__name__}')
    out = {
        'status': 'ok',
        'summary': summary,
        'report_path': report_path or store_report_path,
        'queries_used': plan,
        'papers': compact_papers,
        'web_results': compact_web,
        'warnings': warnings,
    }
    if research_id:
        out['research_id'] = research_id
        out['store_report_path'] = store_report_path
        out['deduped'] = False
    return out


def _cli_main():
    import argparse
    p = argparse.ArgumentParser(description='Run bounded host-side deep_research into a persistent store.')
    p.add_argument('--question', required=True)
    p.add_argument('--store', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--domains-json', default='[]')
    p.add_argument('--seed-papers-json', default='[]')
    p.add_argument('--year-from', type=int, default=None)
    p.add_argument('--timeout', type=float, default=150.0)
    a = p.parse_args()
    try:
        domains = json.loads(a.domains_json) if a.domains_json else []
        seeds = json.loads(a.seed_papers_json) if a.seed_papers_json else []
        res = deep_research(
            question=a.question,
            domains=domains if isinstance(domains, list) else [],
            seed_papers=seeds if isinstance(seeds, list) else [],
            year_from=a.year_from,
            timeout=a.timeout,
            research_store_dir=a.store,
        )
    except Exception as exc:
        res = {'status': 'error', 'error_type': type(exc).__name__, 'error': str(exc)[:300]}
    _atomic_write_text(a.output, json.dumps(res, ensure_ascii=False))
    return 0 if res.get('status') == 'ok' else 1


if __name__ == '__main__':
    raise SystemExit(_cli_main())
