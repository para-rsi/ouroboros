"""Host-side structured scholarly search and 1-hop citation snowballing (no API keys required).

Combines:
- arXiv Atom API (latest preprints sorted by submission date or relevance, full abstracts)
- OpenAlex API (250M+ works, citation counts, and 1-hop forward citation traversal via `cites:<id>`)

Runs strictly on the host via `integrations.gen2_ops.research_tools`, never inside sandboxes.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET

ARXIV_API = 'https://export.arxiv.org/api/query'
OPENALEX_API = 'https://api.openalex.org/works'
_OPENALEX_SELECT = (
    'id,title,publication_year,publication_date,cited_by_count,'
    'ids,authorships,abstract_inverted_index,primary_location,doi'
)
_USER_AGENT = 'rsi-lab-research/1.0 (mailto:research@rsi-lab.local)'
_RETRY_HTTP_CODES = {429, 500, 502, 503, 504}
_ATOM_NS = {'a': 'http://www.w3.org/2005/Atom', 'arxiv': 'http://arxiv.org/schemas/atom'}
_STOPWORDS = {
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'how',
    'in', 'into', 'is', 'of', 'on', 'or', 'that', 'the', 'to', 'using',
    'via', 'what', 'with',
}
_SOFT_FILLER = {
    'analysis', 'approach', 'count', 'efficient', 'framework', 'improving',
    'method', 'methods', 'optimization', 'optimize', 'optimizing', 'reduce',
    'reducing', 'reduction', 'study', 'technique', 'techniques',
}
_YYMM_ID = r'(?:0[7-9]|[1-3]\d)(?:0[1-9]|1[0-2])\.\d{4,5}'
_EXPLICIT_ARXIV_RE = re.compile(
    rf'(?:arxiv\.org/(?:abs|pdf|html)/|10\.48550/arxiv\.|arXiv:\s*)({_YYMM_ID})(v\d+)?\b',
    re.I,
)
_BARE_ARXIV_FULL_RE = re.compile(rf'^\s*({_YYMM_ID})(?:v\d+)?\s*$', re.I)


def _http_get(url, timeout=20.0, attempts=3):
    deadline = time.time() + max(1.0, float(timeout))
    opener = urllib.request.build_opener()
    last_exc = None
    for attempt in range(max(1, attempts)):
        rem = deadline - time.time()
        if rem <= 0.2:
            break
        req = urllib.request.Request(url, headers={'User-Agent': _USER_AGENT})
        try:
            with opener.open(req, timeout=max(1.0, min(25.0, rem))) as resp:
                return resp.read().decode('utf-8', 'replace')
        except urllib.error.HTTPError as exc:
            if exc.code not in _RETRY_HTTP_CODES or attempt + 1 >= attempts:
                raise
            last_exc = exc
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            if attempt + 1 >= attempts:
                raise
            last_exc = exc
        sleep_s = min(2.5, 0.4 * (2 ** attempt), max(0.0, deadline - time.time() - 0.5))
        if sleep_s > 0:
            time.sleep(sleep_s)
    if last_exc is not None:
        raise last_exc
    raise TimeoutError('HTTP request deadline exhausted')


def extract_arxiv_ids(text):
    """Return deduplicated bare arXiv IDs (e.g. '2611.08907') with explicit arXiv markers."""
    seen = []
    for match in _EXPLICIT_ARXIV_RE.finditer(text or ''):
        bare = match.group(1)
        if bare not in seen:
            seen.append(bare)
    return seen


def _bare_arxiv_id(raw):
    if not raw:
        return ''
    s = str(raw)
    m = _EXPLICIT_ARXIV_RE.search(s)
    if m:
        return m.group(1)
    m = _BARE_ARXIV_FULL_RE.match(s)
    return m.group(1) if m else ''


def _norm_title(title):
    return re.sub(r'[^a-z0-9]+', '', (title or '').lower())


def _build_arxiv_query(query):
    q = (query or '').strip()
    if not q:
        return ''
    if re.search(r'\b(?:all|ti|abs|au|cat|co|jr|rn|id):', q):
        return q
    tokens = re.findall(r'"[^"]+"|[A-Za-z0-9][A-Za-z0-9._+-]*', q)
    core, soft = [], []
    seen = set()
    for tok in tokens:
        if tok.startswith('"') and tok.endswith('"'):
            inner = tok[1:-1].strip()
            if inner and inner.lower() not in seen:
                seen.add(inner.lower())
                core.append(f'all:"{inner}"')
            continue
        low = tok.lower()
        if low in _STOPWORDS or len(low) < 2 or low in seen:
            continue
        seen.add(low)
        clause = f'all:"{tok}"' if '-' in tok else f'all:{tok}'
        if low in _SOFT_FILLER:
            soft.append(clause)
        else:
            core.append(clause)
    terms = core[:3] if len(core) >= 2 else (core + soft)[:3]
    return ' AND '.join(terms) if terms else f'all:"{q}"'


def _parse_arxiv_xml(xml_text, max_abstract=1500):
    root = ET.fromstring(xml_text)
    papers = []
    for entry in root.findall('a:entry', _ATOM_NS):
        raw_id = (entry.findtext('a:id', '', _ATOM_NS) or '').strip()
        if '/abs/' not in raw_id:
            continue
        arxiv_id = raw_id.split('/abs/')[-1].strip()
        bare = _bare_arxiv_id(arxiv_id) or arxiv_id
        title = re.sub(r'\s+', ' ', (entry.findtext('a:title', '', _ATOM_NS) or '')).strip()
        if not title:
            continue
        abstract = re.sub(r'\s+', ' ', (entry.findtext('a:summary', '', _ATOM_NS) or '')).strip()
        published = (entry.findtext('a:published', '', _ATOM_NS) or '')[:10]
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
        authors = [
            (a.findtext('a:name', '', _ATOM_NS) or '').strip()
            for a in entry.findall('a:author', _ATOM_NS)
        ]
        authors = [a for a in authors if a]
        if len(authors) > 4:
            authors = authors[:4] + ['et al.']
        cats = [c.attrib.get('term', '') for c in entry.findall('a:category', _ATOM_NS) if c.attrib.get('term')]
        papers.append({
            'title': title,
            'arxiv_id': arxiv_id,
            'bare_arxiv_id': bare,
            'openalex_id': '',
            'published': published,
            'year': year,
            'authors': authors,
            'cited_by_count': None,
            'url': f'https://arxiv.org/abs/{arxiv_id}',
            'categories': cats[:4],
            'abstract': abstract[:max_abstract],
            'sources': ['arxiv'],
        })
    return papers


def search_arxiv(query, max_results=8, sort='relevance', year_from=None, timeout=20.0):
    built = _build_arxiv_query(query)
    if not built:
        return []
    fetch_n = min(30, max(1, int(max_results)) * (2 if year_from else 1))
    sort_by = 'submittedDate' if sort == 'date' else 'relevance'
    params = urllib.parse.urlencode({
        'search_query': built,
        'sortBy': sort_by,
        'sortOrder': 'descending',
        'max_results': fetch_n,
    })
    xml_text = _http_get(f'{ARXIV_API}?{params}', timeout=timeout)
    papers = _parse_arxiv_xml(xml_text)
    if year_from is not None:
        yf = int(year_from)
        papers = [p for p in papers if p.get('year') is None or p['year'] >= yf]
    return papers[:max(1, int(max_results))]


def fetch_arxiv_by_ids(arxiv_ids, timeout=20.0):
    clean = []
    for aid in arxiv_ids or []:
        bare = _bare_arxiv_id(aid)
        if bare and bare not in clean:
            clean.append(bare)
    if not clean:
        return []
    params = urllib.parse.urlencode({'id_list': ','.join(clean[:12]), 'max_results': len(clean[:12])})
    xml_text = _http_get(f'{ARXIV_API}?{params}', timeout=timeout)
    return _parse_arxiv_xml(xml_text)


def _reconstruct_abstract(inv_idx, max_chars=1500):
    if not isinstance(inv_idx, dict) or not inv_idx:
        return ''
    positions = []
    for word, idxs in inv_idx.items():
        if not isinstance(idxs, list):
            continue
        for pos in idxs:
            if isinstance(pos, int):
                positions.append((pos, word))
    if not positions:
        return ''
    positions.sort(key=lambda pair: pair[0])
    return ' '.join(w for _, w in positions)[:max_chars].strip()


def _parse_openalex_work(work):
    title = re.sub(r'\s+', ' ', (work.get('title') or '')).strip()
    if not title:
        return None
    oa_raw = str(work.get('id') or '')
    oa_id = oa_raw.rsplit('/', 1)[-1] if oa_raw else ''
    doi = str(work.get('doi') or '')
    primary_loc = work.get('primary_location') or {}
    landing = str(primary_loc.get('landing_page_url') or '')
    pdf_url = str(primary_loc.get('pdf_url') or '')
    bare_arxiv = ''
    for candidate in (landing, pdf_url, doi):
        found = extract_arxiv_ids(candidate)
        if found:
            bare_arxiv = found[0]
            break
    url = (
        f'https://arxiv.org/abs/{bare_arxiv}' if bare_arxiv
        else (landing or doi or oa_raw)
    )
    authors = []
    for auth in (work.get('authorships') or [])[:5]:
        name = ((auth or {}).get('author') or {}).get('display_name') or ''
        if name:
            authors.append(name)
    if len(work.get('authorships') or []) > 4:
        authors = authors[:4] + ['et al.']
    pub_date = str(work.get('publication_date') or '')[:10]
    year = work.get('publication_year')
    if year is None and len(pub_date) >= 4 and pub_date[:4].isdigit():
        year = int(pub_date[:4])
    return {
        'title': title,
        'arxiv_id': bare_arxiv,
        'bare_arxiv_id': bare_arxiv,
        'openalex_id': oa_id,
        'published': pub_date or (str(year) if year else ''),
        'year': int(year) if year is not None else None,
        'authors': authors,
        'cited_by_count': int(work.get('cited_by_count') or 0),
        'url': url,
        'categories': [],
        'abstract': _reconstruct_abstract(work.get('abstract_inverted_index')),
        'sources': ['openalex'],
    }


def search_openalex(query, max_results=8, sort='relevance', year_from=None, timeout=20.0):
    q = (query or '').strip()
    if not q:
        return []
    params = {
        'search': q,
        'per-page': min(25, max(1, int(max_results))),
        'select': _OPENALEX_SELECT,
    }
    if year_from is not None:
        params['filter'] = f'from_publication_date:{int(year_from)}-01-01'
    if sort == 'date':
        params['sort'] = 'publication_date:desc'
    elif sort == 'citations':
        params['sort'] = 'cited_by_count:desc'
    raw = _http_get(f'{OPENALEX_API}?{urllib.parse.urlencode(params)}', timeout=timeout)
    data = json.loads(raw)
    papers = []
    for w in data.get('results') or []:
        parsed = _parse_openalex_work(w)
        if parsed:
            papers.append(parsed)
    return papers[:max(1, int(max_results))]


def _resolve_openalex_anchor(paper_ref, timeout=15.0):
    ref = (paper_ref or '').strip()
    if not ref:
        return None
    if re.fullmatch(r'W\d+', ref, re.I):
        raw = _http_get(f'{OPENALEX_API}/{ref.upper()}?select={_OPENALEX_SELECT}', timeout=timeout)
        return _parse_openalex_work(json.loads(raw))
    bare_arxiv = _bare_arxiv_id(ref)
    if bare_arxiv:
        params = urllib.parse.urlencode({
            'filter': f'doi:https://doi.org/10.48550/arxiv.{bare_arxiv}',
            'per-page': 1,
            'select': _OPENALEX_SELECT,
        })
        data = json.loads(_http_get(f'{OPENALEX_API}?{params}', timeout=timeout))
        res = data.get('results') or []
        if res:
            return _parse_openalex_work(res[0])
        # Fallback: look up exact title on arXiv, then resolve in OpenAlex.
        ax_hits = fetch_arxiv_by_ids([bare_arxiv], timeout=min(10.0, timeout))
        if ax_hits:
            oa_hits = search_openalex(ax_hits[0]['title'], max_results=1, timeout=timeout)
            if oa_hits:
                return oa_hits[0]
        return None
    doi_m = re.search(r'(10\.\d{4,9}/[^\s]+)', ref)
    if doi_m:
        params = urllib.parse.urlencode({
            'filter': f'doi:https://doi.org/{doi_m.group(1)}',
            'per-page': 1,
            'select': _OPENALEX_SELECT,
        })
        data = json.loads(_http_get(f'{OPENALEX_API}?{params}', timeout=timeout))
        res = data.get('results') or []
        if res:
            return _parse_openalex_work(res[0])
    hits = search_openalex(ref, max_results=1, timeout=timeout)
    return hits[0] if hits else None


def forward_citations(paper_ref, max_results=10, year_from=None, timeout=25.0):
    """1-hop forward citation snowballing: find recent papers citing `paper_ref`."""
    t0 = time.time()
    anchor = _resolve_openalex_anchor(paper_ref, timeout=min(12.0, timeout * 0.5))
    if not anchor or not anchor.get('openalex_id'):
        return {'anchor': anchor, 'citations': [], 'warning': f'Anchor work not found in OpenAlex: {paper_ref}'}
    rem = max(3.0, timeout - (time.time() - t0))
    flt = f"cites:{anchor['openalex_id']}"
    if year_from is not None:
        flt += f',from_publication_date:{int(year_from)}-01-01'
    params = urllib.parse.urlencode({
        'filter': flt,
        'sort': 'publication_date:desc',
        'per-page': min(25, max(1, int(max_results))),
        'select': _OPENALEX_SELECT,
    })
    data = json.loads(_http_get(f'{OPENALEX_API}?{params}', timeout=rem))
    citing = []
    for w in data.get('results') or []:
        parsed = _parse_openalex_work(w)
        if parsed:
            parsed['sources'] = ['openalex_citation']
            parsed['cited_anchor'] = anchor.get('arxiv_id') or anchor.get('openalex_id') or anchor.get('title')
            citing.append(parsed)
    return {'anchor': anchor, 'citations': citing[:max(1, int(max_results))]}


def dedupe_papers(items):
    """Deduplicate papers by arXiv ID or normalized title, merging metadata."""
    merged = []
    by_key = {}
    for item in items:
        if not item or not item.get('title'):
            continue
        bare = item.get('bare_arxiv_id') or _bare_arxiv_id(item.get('arxiv_id'))
        ntitle = _norm_title(item.get('title'))
        existing = None
        if bare and ('ax:' + bare) in by_key:
            existing = by_key['ax:' + bare]
        elif ntitle and ('ti:' + ntitle) in by_key:
            existing = by_key['ti:' + ntitle]
        if existing is None:
            copy = {
                **item,
                'bare_arxiv_id': bare,
                'sources': list(dict.fromkeys(item.get('sources') or [])),
                'hit_count': int(item.get('hit_count') or 1),
            }
            merged.append(copy)
            if bare:
                by_key['ax:' + bare] = copy
            if ntitle:
                by_key['ti:' + ntitle] = copy
        else:
            existing['hit_count'] = existing.get('hit_count', 1) + int(item.get('hit_count') or 1)
            for s in item.get('sources') or []:
                if s not in existing['sources']:
                    existing['sources'].append(s)
            if item.get('arxiv_id') and (not existing.get('arxiv_id') or len(item['arxiv_id']) > len(existing['arxiv_id'])):
                existing['arxiv_id'] = item['arxiv_id']
                existing['url'] = f"https://arxiv.org/abs/{item['arxiv_id']}"
            if bare and not existing.get('bare_arxiv_id'):
                existing['bare_arxiv_id'] = bare
                by_key['ax:' + bare] = existing
            if item.get('openalex_id') and not existing.get('openalex_id'):
                existing['openalex_id'] = item['openalex_id']
            if item.get('cited_by_count') is not None:
                prev = existing.get('cited_by_count')
                existing['cited_by_count'] = max(prev or 0, int(item['cited_by_count']))
            if len(item.get('abstract') or '') > len(existing.get('abstract') or ''):
                existing['abstract'] = item['abstract']
            if item.get('published') and len(item['published']) > len(existing.get('published') or ''):
                existing['published'] = item['published']
            if item.get('authors') and not existing.get('authors'):
                existing['authors'] = item['authors']
            if item.get('cited_anchor') and not existing.get('cited_anchor'):
                existing['cited_anchor'] = item['cited_anchor']
    return merged


def format_papers_markdown(papers, max_abstract=360):
    if not papers:
        return '(no matching papers found)'
    lines = []
    for idx, p in enumerate(papers, 1):
        tags = []
        if p.get('published'):
            tags.append(str(p['published']))
        if p.get('arxiv_id'):
            tags.append('arXiv:' + str(p['arxiv_id']))
        elif p.get('openalex_id'):
            tags.append(str(p['openalex_id']))
        if p.get('cited_by_count') is not None:
            tags.append(f"cites={p['cited_by_count']}")
        if p.get('cited_anchor'):
            tags.append(f"citing:{p['cited_anchor']}")
        meta = ' | '.join(tags)
        lines.append(f"{idx}. [{meta}] **{p.get('title', '')}**")
        if p.get('authors'):
            lines.append('   Authors: ' + ', '.join(p['authors']))
        if p.get('url'):
            lines.append('   URL: ' + p['url'])
        if p.get('abstract'):
            snippet = p['abstract'][:max_abstract].strip()
            if len(p['abstract']) > max_abstract:
                snippet += '...'
            lines.append('   Abstract: ' + snippet)
    return '\n'.join(lines)


def _paper_search_cache_key(q, cite_ref, req_sources, sort, year_from, count):
    norm_q = re.sub(r'\s+', ' ', (q or '').strip().lower())
    norm_cite = re.sub(r'\s+', ' ', (cite_ref or '').strip().lower())
    norm_srcs = sorted({str(s).strip().lower() for s in (req_sources or ()) if str(s).strip()})
    payload = json.dumps({
        'q': norm_q,
        'citations_of': norm_cite,
        'sources': norm_srcs,
        'sort': sort,
        'year_from': int(year_from) if year_from is not None else None,
        'count': int(count),
    }, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _read_paper_cache(cache_dir, key):
    if not cache_dir:
        return None
    path = Path(cache_dir) / f'{key}.json'
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if isinstance(data, dict) and data.get('status') == 'ok':
        return {**data, 'cached': True}
    return None


def _write_paper_cache(cache_dir, key, record):
    if not cache_dir or not isinstance(record, dict) or record.get('status') != 'ok':
        return
    try:
        folder = Path(cache_dir)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f'{key}.json'
        tmp = folder / f'.{key}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp'
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, target)
    except OSError:
        pass


def paper_search(query='', sources=None, sort='relevance', year_from=None,
                 citations_of=None, count=10, timeout=30.0, cache_dir=None):
    """Unified scholarly search + 1-hop forward citation lookup."""
    q = (query or '').strip()
    cite_ref = (citations_of or '').strip()
    if not q and not cite_ref:
        raise ValueError('Provide query and/or citations_of for paper_search')
    count = max(1, min(25, int(count or 10)))
    req_sources = list(sources or ('arxiv', 'openalex'))
    sort = sort if sort in ('relevance', 'date', 'citations') else 'relevance'
    cache_key = _paper_search_cache_key(q, cite_ref, req_sources, sort, year_from, count) if cache_dir else None
    if cache_key:
        cached = _read_paper_cache(cache_dir, cache_key)
        if cached is not None:
            return cached
    per_source_timeout = max(4.0, min(25.0, float(timeout) * 0.85))

    tasks = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        if cite_ref:
            tasks.append(('citations', pool.submit(
                forward_citations, cite_ref, max_results=count, year_from=year_from, timeout=per_source_timeout
            )))
        if q:
            if 'arxiv' in req_sources:
                ax_sort = 'date' if sort == 'date' else 'relevance'
                tasks.append(('arxiv', pool.submit(
                    search_arxiv, q, max_results=count, sort=ax_sort, year_from=year_from, timeout=per_source_timeout
                )))
            if 'openalex' in req_sources:
                tasks.append(('openalex', pool.submit(
                    search_openalex, q, max_results=count, sort=sort, year_from=year_from, timeout=per_source_timeout
                )))

        collected = []
        warnings = []
        anchor = None
        succeeded = 0
        for label, fut in tasks:
            try:
                res = fut.result()
                succeeded += 1
                if label == 'citations':
                    anchor = res.get('anchor')
                    if res.get('warning'):
                        warnings.append(res['warning'])
                    collected.extend(res.get('citations') or [])
                else:
                    collected.extend(res or [])
            except Exception as exc:
                warnings.append(f'{label}: {type(exc).__name__}')

    if succeeded == 0 and warnings:
        return {'status': 'error', 'error_type': 'ScholarlySearchFailed', 'warnings': warnings, 'papers': [], 'text': ''}

    papers = dedupe_papers(collected)
    if sort == 'date':
        papers.sort(key=lambda p: (p.get('published') or '', p.get('cited_by_count') or 0), reverse=True)
    elif sort == 'citations':
        papers.sort(key=lambda p: (p.get('cited_by_count') or 0, p.get('published') or ''), reverse=True)
    papers = papers[:count]

    header = ''
    if anchor:
        header = f"Anchor: {anchor.get('title')} ({anchor.get('published')}, cites={anchor.get('cited_by_count')}, {anchor.get('url')})\n\n"
    result = {
        'status': 'ok',
        'count': len(papers),
        'anchor': anchor,
        'papers': papers,
        'text': header + format_papers_markdown(papers),
        'warnings': warnings,
    }
    if cache_key and not warnings:
        _write_paper_cache(cache_dir, cache_key, result)
    return result
