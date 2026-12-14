"""Host-side structured scholarly query, parsing, dedup, and formatting helpers.

Combines:
- arXiv Atom API query building and XML parsing
- OpenAlex work parsing and abstract reconstruction
- Cross-source deduplication and compact markdown formatting

Network transport is owned exclusively by `integrations.gen2_ops.research_tools.PaperSearch`
through `proxy_guard`.
"""
import re
import xml.etree.ElementTree as ET

ARXIV_API = 'https://export.arxiv.org/api/query'
OPENALEX_API = 'https://api.openalex.org/works'
_OPENALEX_SELECT = (
    'id,title,publication_year,publication_date,cited_by_count,'
    'ids,authorships,abstract_inverted_index,primary_location,doi'
)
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
