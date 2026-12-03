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
    pu = urllib.parse.urlsplit(str(url or '').strip())
    if not key and pu.scheme.lower() == 'https' and (pu.hostname or '').lower() == 'api.deepseek.com' and pu.port in (None, 443):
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
    is_local = host in ('127.0.0.1', 'localhost', '::1')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), search._NoRedirectHandler()) if is_local else None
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
        req.add_unredirected_header('Authorization', 'Bearer ' + api_key)
        req.add_header('Content-Type', 'application/json')
        try:
            if is_local:
                with opener.open(req, timeout=max(3.0, min(35.0, rem))) as resp:
                    raw = resp.read()
            else:
                raw = search._open_bytes(url, data=body, headers={'Authorization': 'Bearer ' + api_key, 'Content-Type': 'application/json'}, timeout=max(3.0, min(35.0, rem)), method='POST')
            data = json.loads(raw.decode('utf-8', 'replace'))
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


_HOSTNAME_RE = re.compile(r'^[a-z0-9](?:[a-z0-9-]*\.)+[a-z]{2,}$', re.I)
_NOISE_WEB_HOSTS = (
    'patentimages.storage.googleapis.com',
    'aiketra.com',
    'baike.io',
    'techbloat.com',
    'patodiainfo.com',
)
_PAYWALL_FETCH_HOSTS = (
    'ieeexplore.ieee.org',
    'sciencedirect.com',
    'dl.acm.org',
    'dlnext.acm.org',
    'onlinelibrary.wiley.com',
    'pubs.acs.org',
    'link.springer.com',
    'academic.oup.com',
)
_LOCALE_SEG_RE = re.compile(r'^/(?:en|zh|de|ar|fr|es|ja|ko|ru|pt|th|vi|id|it|nl|pl|tr)(/|$)', re.I)


def _split_domains(domains):
    """Separate website hostnames (e.g. github.com) from scientific topic labels."""
    site_hosts, topic_domains = [], []
    for raw in (domains or []):
        s = str(raw or '').strip()
        if not s:
            continue
        low = s.lower().removeprefix('https://').removeprefix('http://').split('/', 1)[0].removeprefix('www.')
        if _HOSTNAME_RE.match(low):
            if low not in site_hosts:
                site_hosts.append(low)
        elif s not in topic_domains:
            topic_domains.append(s)
    return site_hosts, topic_domains


def _clean_and_rank_web(raw_web, site_hosts=None):
    """Deduplicate, drop noisy proxy/SEO/patent hits, collapse multi-locale mirrors, and prefer requested hosts."""
    site_hosts = [h.lower() for h in (site_hosts or []) if h]
    seen_url = set()
    by_canonical = {}
    order = []
    for r in (raw_web or []):
        url = (r.get('url') or '').strip()
        if not url or url in seen_url:
            continue
        seen_url.add(url)
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or '').lower().removeprefix('www.')
        if not host:
            continue
        if any(host == bad or host.endswith('.' + bad) for bad in _NOISE_WEB_HOSTS):
            continue
        if 'webvpn' in host or 'ezproxy' in host:
            continue
        norm_path = _LOCALE_SEG_RE.sub('/', parsed.path or '/')
        canon = (host, norm_path.rstrip('/'))
        is_english_or_root = not bool(_LOCALE_SEG_RE.match(parsed.path or '')) or (parsed.path or '').lower().startswith('/en/')
        if canon in by_canonical:
            prev_idx, prev_en = by_canonical[canon]
            if is_english_or_root and not prev_en:
                order[prev_idx] = r
                by_canonical[canon] = (prev_idx, True)
            continue
        by_canonical[canon] = (len(order), is_english_or_root)
        order.append(r)

    def _web_priority(item):
        idx, r = item
        url = (r.get('url') or '').lower()
        host = (urllib.parse.urlparse(url).hostname or '').removeprefix('www.')
        score = 0
        if any(host == h or host.endswith('.' + h) for h in site_hosts):
            score += 3
        if any(host == h or host.endswith('.' + h) for h in ('github.com', 'kaggle.com', 'openreview.net', 'huggingface.co', 'preprints.org')):
            score += 2
        if url.endswith('.pdf') or '.pdf#' in url:
            score -= 1
        return (-score, idx)

    return [r for _, r in sorted(enumerate(order), key=_web_priority)]


def _select_fetch_candidates(web_results, fetch_top):
    """Pick top fetchable HTML pages, skipping arXiv (enriched via Atom), raw PDFs, and known 403 paywalls."""
    out = []
    for r in (web_results or []):
        url = (r.get('url') or '').strip()
        low = url.lower()
        host = (urllib.parse.urlparse(low).hostname or '').removeprefix('www.')
        if not host or 'arxiv.org' in host:
            continue
        if low.split('?', 1)[0].split('#', 1)[0].endswith('.pdf'):
            continue
        if any(host == pw or host.endswith('.' + pw) for pw in _PAYWALL_FETCH_HOSTS):
            continue
        out.append(r)
        if len(out) >= fetch_top:
            break
    return out


def extract_synthesis_body(report_text, max_chars=3200):
    """Extract only the compact synthesized brief from a persisted dr-*.md report (stripping raw appendix)."""
    text = str(report_text or '')
    head = text.split('\n---\n## Raw Retrieved Papers', 1)[0]
    parts = head.split('\n---\n', 1)
    body = parts[1].strip() if len(parts) > 1 else head.strip()
    if len(body) <= max_chars:
        return body
    cut = body[:max_chars]
    last_nl = cut.rfind('\n')
    if last_nl > max_chars // 2:
        cut = cut[:last_nl]
    return cut.rstrip() + '\n...(truncated)'


def _fallback_plan(question, domains, seed_papers, context_hint=''):
    q = (question or '').strip()
    _, topic_domains = _split_domains(domains)
    seed_text = f"{context_hint} {q}".strip() if context_hint else q
    ascii_tokens = [t for t in re.findall(r'[A-Za-z0-9][A-Za-z0-9._+-]*', seed_text) if len(t) >= 2]
    ax_q = ' '.join(ascii_tokens[:4]) if ascii_tokens else q[:60]
    arxiv_queries = [ax_q] if ax_q else []
    for dom in topic_domains[:2]:
        d = str(dom).strip()
        if d and d not in arxiv_queries:
            arxiv_queries.append(d)
    web_queries = [f"{context_hint[:60]} {q[:60]}".strip() if context_hint else q[:80]]
    if ascii_tokens:
        web_queries.append(' '.join(ascii_tokens[:6]) + f' arXiv {datetime.now().year}')
    anchors = [str(s).strip() for s in (seed_papers or []) if str(s).strip()][:3]
    return {
        'arxiv_queries': arxiv_queries[:4],
        'web_queries': web_queries[:3],
        'anchor_papers': anchors,
    }


def _decompose_question(question, domains, seed_papers, year_from, timeout=20.0, context_hint=''):
    now_year = datetime.now().year
    yf = int(year_from) if year_from else max(2024, now_year - 1)
    site_hosts, topic_domains = _split_domains(domains)
    sys_prompt = (
        'You are a scientific literature search planner. Decompose a research bottleneck into '
        'short, high-recall queries across arXiv, OpenAlex citation graphs, and web search. '
        'Return ONLY valid JSON with keys: "arxiv_queries" (4 strings), '
        '"web_queries" (3 strings), and "anchor_papers" (0-2 strings).\n'
        'Rules:\n'
        '0. DOMAIN ANCHORING: If "context_hint" is provided, anchor EVERY query strictly to that competition/problem '
        'domain and canonical English terminology. NEVER translate ambiguous Chinese terms or acronyms into an unrelated '
        'subfield (e.g., tilted strip for square packing != Lee codes; DQI != surface-code syndrome extraction; '
        'model source attribution != gradient token interpretability; never query generic "Kaggle" without the task name).\n'
        '1. Every arxiv_query MUST be strictly 2-4 concrete English technical terms anchored to the core task entity '
        '(NEVER long sentences, NEVER pad with generic words like "optimization", "count", "method", "framework", "analysis", '
        'and NEVER put website hostnames like "github.com" into arxiv_queries).\n'
        '2. Include at least ONE arxiv_query pairing the primary cost/metric with a major neighbor or '
        'flagship benchmark problem while keeping the true domain anchor.\n'
        '3. Include at least ONE arxiv_query focused tightly on the core algorithmic primitive.\n'
        '4. Every web_query MUST be 4-7 words. Include at least 1 English query targeting reproducible code/implementations '
        f'(GitHub/paper) with recent year ({now_year}), 1 English neighbor-benchmark query with {now_year}, and 1 Chinese technical query '
        'when the prompt is in Chinese or fast-moving breakthroughs appear in Chinese research news/blogs.\n'
        '5. anchor_papers: 1-2 REAL, well-known seminal paper titles (exact real titles or arXiv IDs, '
        'NEVER invented generic phrases) whose recent citing papers likely contain SOTA improvements.'
    )
    user_payload = {
        'question': question,
        'context_hint': (context_hint or '').strip()[:260],
        'topic_domains': topic_domains,
        'preferred_sites': site_hosts,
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
    ax = [str(x).strip() for x in (plan.get('arxiv_queries') or []) if str(x).strip() and not _HOSTNAME_RE.match(str(x).strip().lower())][:4]
    wq = [str(x).strip() for x in (plan.get('web_queries') or []) if str(x).strip()][:3]
    anchors = []
    for item in list(seed_papers or []) + list(plan.get('anchor_papers') or []):
        s = str(item).strip()
        if s and s not in anchors:
            anchors.append(s)
    fb = _fallback_plan(question, domains, seed_papers, context_hint=context_hint)
    return {
        'arxiv_queries': ax or fb['arxiv_queries'],
        'web_queries': wq or fb['web_queries'],
        'anchor_papers': anchors[:3],
    }


def _query_terms(question, domains, plan, context_hint=''):
    _, topic_domains = _split_domains(domains)
    blob = ' '.join(
        [question or '', context_hint or '']
        + topic_domains
        + list(plan.get('arxiv_queries') or [])
        + list(plan.get('web_queries') or [])
    )
    raw = re.findall(r'[A-Za-z0-9][A-Za-z0-9-]{1,}', blob.lower())
    drop = academic._STOPWORDS | academic._SOFT_FILLER | {'arxiv', '2024', '2025', '2026', '2027', 'gate', 'gates', 'circuit', 'circuits', 'github', 'kaggle', 'openreview'}
    return {t for t in raw if t not in drop and len(t) >= 3}


def _rank_papers(papers, now_year, terms=None, max_papers=12):
    terms = terms or set()

    def score(p):
        yr = p.get('year') or 0
        recency = 0.9 if yr >= now_year else (0.5 if yr >= now_year - 1 else 0.0)
        hits = float(p.get('hit_count') or 1)
        srcs = set(p.get('sources') or [])
        direct_bonus = 1.4 if ('arxiv' in srcs or 'web_arxiv' in srcs) else 0.0
        web_bonus = 1.3 if 'web_arxiv' in srcs else 0.0
        cites = math.log1p(max(0, int(p.get('cited_by_count') or 0))) * 0.60
        text = ((p.get('title') or '') + ' ' + (p.get('abstract') or '')[:700]).lower()
        title_l = (p.get('title') or '').lower()
        overlap = sum(1.3 if t in title_l else 0.55 for t in terms if t in text)
        rel = min(6.0, overlap)
        code_bonus = 0.8 if any(tok in text for tok in ('github.com', 'huggingface.co', 'code is available', 'open-source', 'open source', 'implementation')) else 0.0
        return (rel + direct_bonus + web_bonus + recency + hits * 1.1 + cites + code_bonus, p.get('published') or '')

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


def _synthesize(question, domains, papers, web_results, fetched_pages, timeout=45.0, context_hint=''):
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
        'question (default Chinese if Chinese characters appear, else English), starting with a 1-line '
        '`> **TL;DR**: ...` (<= 220 chars, complete sentence naming the strongest grounded paper/code or explicit gap) '
        'followed by exactly 3 sections:\n'
        '## 1. 关键前沿突破与文献清单 (Top Breakthroughs & Sources)\n'
        '- Prioritize the highest-leverage grounded findings (balance recent '
        f'{now_year - 1}–{now_year} breakthroughs with high-impact reproducible baselines/code), including exact arXiv ID / URL, date, headline improvement, and core mechanism.\n'
        '## 2. 可迁移的核心算法思路与假设 (Actionable Techniques & Hypotheses)\n'
        '- Concrete algorithmic mechanisms transferable to the stated bottleneck, applicability conditions, and risks/unknowns.\n'
        '## 3. 优先验证与精读建议 (Next Reads & Experiments)\n'
        '- 2-4 concrete verification experiments or primary papers/codebases to inspect next.'
    )
    payload = {
        'question': question,
        'context_hint': (context_hint or '').strip()[:260],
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


def research_dedup_key(question, domains=None, year_from=None, seed_papers=None, context_hint=None):
    """Canonical normalized key for cross-turn / cross-role deep_research deduplication."""
    norm_q = re.sub(r'\s+', ' ', (question or '').strip().lower())
    norm_doms = sorted({re.sub(r'\s+', ' ', str(d).strip().lower()) for d in (domains or []) if str(d).strip()})
    norm_seeds = sorted({re.sub(r'\s+', ' ', str(s).strip().lower()) for s in (seed_papers or []) if str(s).strip()})
    payload = {
        'q': norm_q,
        'domains': norm_doms,
        'year_from': int(year_from) if year_from is not None else None,
        'seed_papers': norm_seeds,
    }
    norm_ctx = re.sub(r'\s+', ' ', (context_hint or '').strip().lower())
    if norm_ctx:
        payload['ctx'] = norm_ctx[:260]
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def _clip_sentence(text, max_chars=240):
    s = re.sub(r'\s+', ' ', str(text or '').strip())
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars]
    for sep in ('。', '; ', '；', '. ', '，', ', '):
        pos = cut.rfind(sep)
        if pos >= max_chars // 2:
            return cut[:pos + len(sep)].strip()
    return cut.rstrip() + '…'


def _extract_summary_lines(summary, limit=3, max_line_chars=240):
    """Extract readable, complete takeaways across TL;DR / Section 1 / Section 2 / Section 3."""
    raw_lines = [ln.strip() for ln in str(summary or '').splitlines()]
    tldr = None
    sec_first = {}
    cur_sec = 0
    fallback = []
    for s in raw_lines:
        if not s or s == '---':
            continue
        if s.startswith('#'):
            m = re.search(r'\b([123])\.', s)
            if m:
                cur_sec = int(m.group(1))
            continue
        clean = re.sub(r'^(?:>\s*)*(?:[-*•]\s+|\d+[.)]\s+)?', '', s).strip()
        if not clean:
            continue
        if tldr is None and re.match(r'^(?:\*\*)?tl;?dr(?:\*\*)?\s*[:：]', clean, re.I):
            tldr = _clip_sentence(clean, max_line_chars)
            continue
        if cur_sec in (1, 2, 3) and cur_sec not in sec_first:
            sec_first[cur_sec] = _clip_sentence(clean, max_line_chars)
        fallback.append(_clip_sentence(clean, max_line_chars))
    picked = []
    if tldr:
        picked.append(tldr)
    for sec_idx in ((2, 3, 1) if tldr else (1, 2, 3)):
        item = sec_first.get(sec_idx)
        if item and item not in picked:
            picked.append(item)
        if len(picked) >= limit:
            break
    for item in fallback:
        if len(picked) >= limit:
            break
        if item not in picked:
            picked.append(item)
    return picked[:limit]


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
                  research_store_dir=None, context_hint=None):
    """Run the 4-step host-side deep research loop and return a compact cited brief."""
    q = (question or '').strip()
    if not q:
        raise ValueError('question is required for deep_research')
    ctx_hint = re.sub(r'\s+', ' ', str(context_hint or '').strip())[:260]
    dedup_key = research_dedup_key(q, domains=domains, year_from=year_from, seed_papers=seed_papers, context_hint=ctx_hint)
    if research_store_dir:
        cached = _find_cached_research(research_store_dir, dedup_key)
        if cached is not None:
            return cached
    deadline = time.time() + max(15.0, float(timeout))
    max_papers = max(3, min(20, int(max_papers or 12)))
    fetch_top = max(0, min(3, int(fetch_top if fetch_top is not None else 2)))
    now_year = datetime.now().year
    site_hosts, _ = _split_domains(domains)
    warnings = []

    # Step 1: Query decomposition
    try:
        plan = _decompose_question(
            q, domains, seed_papers, year_from,
            timeout=min(22.0, max(6.0, deadline - time.time())),
            context_hint=ctx_hint,
        )
    except Exception as exc:
        warnings.append(f'decompose_fallback:{type(exc).__name__}')
        plan = _fallback_plan(q, domains, seed_papers, context_hint=ctx_hint)

    # If caller specified non-arXiv hostnames (e.g. github.com, kaggle.com), add 1 targeted site: web query.
    site_web_queries = list(plan.get('web_queries') or [])
    non_arxiv_hosts = [h for h in site_hosts if 'arxiv.org' not in h]
    if non_arxiv_hosts and plan.get('arxiv_queries'):
        primary_site = next((h for h in non_arxiv_hosts if h in ('github.com', 'kaggle.com', 'openreview.net', 'huggingface.co')), non_arxiv_hosts[0])
        if not any(f'site:{primary_site}' in wq.lower() for wq in site_web_queries):
            core_terms = plan['arxiv_queries'][0]
            site_web_queries.append(f'site:{primary_site} {core_terms}')
            plan = {**plan, 'web_queries': site_web_queries}

    # Step 2: Multi-source parallel fan-out (balanced relevance + citations + recency + web search)
    fanout_budget = max(8.0, min(45.0, (deadline - time.time()) * 0.45))
    raw_papers = []
    raw_web = []
    futures = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for idx, aq in enumerate(plan['arxiv_queries']):
            if idx < 2:
                futures.append(('arxiv_rel:' + aq, 'paper', pool.submit(
                    academic.search_arxiv, aq, max_results=6, sort='relevance', year_from=year_from, timeout=fanout_budget
                )))
            if idx >= 1 or len(plan['arxiv_queries']) == 1:
                futures.append(('arxiv_date:' + aq, 'paper', pool.submit(
                    academic.search_arxiv, aq, max_results=5, sort='date', year_from=year_from, timeout=fanout_budget
                )))
            if idx == 0:
                futures.append(('openalex_cites:' + aq, 'paper', pool.submit(
                    academic.search_openalex, aq, max_results=6, sort='citations', year_from=year_from, timeout=fanout_budget
                )))
                futures.append(('openalex_date:' + aq, 'paper', pool.submit(
                    academic.search_openalex, aq, max_results=5, sort='date', year_from=year_from, timeout=fanout_budget
                )))
            elif idx == 1:
                futures.append(('openalex_rel:' + aq, 'paper', pool.submit(
                    academic.search_openalex, aq, max_results=6, sort='relevance', year_from=year_from, timeout=fanout_budget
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

    # Deduplicate, filter spam/proxy/multi-locale web hits, and mine newly spotted arXiv IDs
    web_results = _clean_and_rank_web(raw_web, site_hosts=site_hosts)
    discovered_arxiv_ids = []
    for r in web_results:
        url = (r.get('url') or '').strip()
        for aid in academic.extract_arxiv_ids(url + ' ' + str(r.get('title') or '') + ' ' + str(r.get('summary') or '')):
            if aid not in discovered_arxiv_ids:
                discovered_arxiv_ids.append(aid)

    # Step 3: Lightweight targeted fetch of top fetchable non-arXiv HTML pages (skip PDFs & known 403 paywalls)
    fetched_pages = []
    if fetch_top > 0 and web_results and (deadline - time.time()) > 20.0:
        fetch_candidates = _select_fetch_candidates(web_results, fetch_top)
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

    terms = _query_terms(q, domains, plan, context_hint=ctx_hint)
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
        summary = _synthesize(q, domains, papers, web_results, fetched_pages, timeout=synth_timeout, context_hint=ctx_hint)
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
    p.add_argument('--context-hint', default='')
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
            context_hint=a.context_hint or None,
        )
    except Exception as exc:
        res = {'status': 'error', 'error_type': type(exc).__name__, 'error': str(exc)[:300]}
    _atomic_write_text(a.output, json.dumps(res, ensure_ascii=False))
    return 0 if res.get('status') == 'ok' else 1


if __name__ == '__main__':
    raise SystemExit(_cli_main())
