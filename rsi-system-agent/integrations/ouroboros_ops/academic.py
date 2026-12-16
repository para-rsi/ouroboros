"""Scholarly arXiv & OpenAlex query, parsing, dedup, and markdown formatting."""
import re, xml.etree.ElementTree as ET
ARXIV_API, OPENALEX_API = "https://export.arxiv.org/api/query", "https://api.openalex.org/works"
_OPENALEX_SELECT = "id,title,publication_year,publication_date,cited_by_count,ids,authorships,abstract_inverted_index,primary_location,doi"
_ATOM_NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_STOPWORDS = frozenset({"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in", "into", "is", "of", "on", "or", "that", "the", "to", "using", "via", "what", "with"})
_SOFT = frozenset({"analysis", "approach", "count", "efficient", "framework", "improving", "method", "methods", "optimization", "optimize", "reduce", "study", "technique", "techniques"})
_YYMM = r"(?:0[7-9]|[1-3]\d)(?:0[1-9]|1[0-2])\.\d{4,5}"
_EXPLICIT_ARXIV_RE, _BARE_ARXIV_FULL_RE = re.compile(rf"(?:arxiv\.org/(?:abs|pdf|html)/|10\.48550/arxiv\.|arXiv:\s*)({_YYMM})(v\d+)?\b", re.I), re.compile(rf"^\s*({_YYMM})(?:v\d+)?\s*$", re.I)
extract_arxiv_ids = lambda text: list(dict.fromkeys(m.group(1) for m in _EXPLICIT_ARXIV_RE.finditer(text or "")))
_bare_arxiv_id = lambda raw: m.group(1) if (m := _EXPLICIT_ARXIV_RE.search(s := str(raw or "")) or _BARE_ARXIV_FULL_RE.match(s)) else ""
def _build_arxiv_query(query):
    if not (q := (query or "").strip()) or re.search(r"\b(?:all|ti|abs|au|cat|co|jr|rn|id):", q):
        return q
    core, soft, seen = [], [], set()
    for tok in re.findall(r'"[^"]+"|[A-Za-z0-9][A-Za-z0-9._+-]*', q):
        low = tok.strip('"').lower()
        if tok.startswith('"') and low and low not in seen:
            seen.add(low)
            core.append(f'all:"{tok[1:-1].strip()}"')
        elif not tok.startswith('"') and len(low) >= 2 and low not in _STOPWORDS and low not in seen:
            seen.add(low)
            (soft if low in _SOFT else core).append(f'all:"{tok}"' if "-" in tok else f"all:{tok}")
    terms = core[:3] if len(core) >= 2 else (core + soft)[:3]
    return " AND ".join(terms) if terms else f'all:"{q}"'
def _parse_arxiv_xml(xml_text, max_abstract=1500):
    out = []
    for e in ET.fromstring(xml_text).findall("a:entry", _ATOM_NS):
        if "/abs/" not in (rid := (e.findtext("a:id", "", _ATOM_NS) or "").strip()) or not (title := re.sub(r"\s+", " ", e.findtext("a:title", "", _ATOM_NS) or "").strip()):
            continue
        aid, pub = rid.split("/abs/")[-1].strip(), (e.findtext("a:published", "", _ATOM_NS) or "")[:10]
        auth = [nm for a in e.findall("a:author", _ATOM_NS) if (nm := (a.findtext("a:name", "", _ATOM_NS) or "").strip())]
        out.append({"title": title, "arxiv_id": aid, "bare_arxiv_id": _bare_arxiv_id(aid) or aid, "openalex_id": "", "published": pub, "year": int(pub[:4]) if pub[:4].isdigit() else None, "authors": auth[:4] + (["et al."] if len(auth) > 4 else []), "cited_by_count": None, "url": f"https://arxiv.org/abs/{aid}", "categories": [c.attrib["term"] for c in e.findall("a:category", _ATOM_NS) if c.attrib.get("term")][:4], "abstract": re.sub(r"\s+", " ", e.findtext("a:summary", "", _ATOM_NS) or "").strip()[:max_abstract], "sources": ["arxiv"]})
    return out
def _parse_openalex_work(work):
    if not (title := re.sub(r"\s+", " ", work.get("title") or "").strip()):
        return None
    oa, doi, ploc = str(work.get("id") or "").rsplit("/", 1)[-1], str(work.get("doi") or ""), work.get("primary_location") or {}
    landing, pdf = str(ploc.get("landing_page_url") or ""), str(ploc.get("pdf_url") or "")
    bare = next((b for c in (landing, pdf, doi) if (b := _bare_arxiv_id(c))), "")
    auth = [a["author"]["display_name"].strip() for a in (work.get("authorships") or []) if isinstance(a, dict) and isinstance(a.get("author"), dict) and a["author"].get("display_name")]
    inv = work.get("abstract_inverted_index")
    ab = " ".join(w for _, w in sorted((p, w) for w, ix in inv.items() if isinstance(ix, list) for p in ix if isinstance(p, int)))[:1500].strip() if isinstance(inv, dict) else ""
    return {"title": title, "arxiv_id": bare, "bare_arxiv_id": bare, "openalex_id": oa, "published": str(work.get("publication_date") or "")[:10], "year": work.get("publication_year"), "authors": auth[:4] + (["et al."] if len(auth) > 4 else []), "cited_by_count": work.get("cited_by_count"), "url": (f"https://arxiv.org/abs/{bare}" if bare else landing or doi or str(work.get("id") or "")), "categories": [], "abstract": ab, "sources": ["openalex"]}
def dedupe_papers(items):
    by_k, order = {}, []
    for p in items:
        if not isinstance(p, dict) or not p.get("title"):
            continue
        k = f"arxiv:{p['bare_arxiv_id']}" if p.get("bare_arxiv_id") else (f"oa:{p['openalex_id']}" if p.get("openalex_id") else f"t:{re.sub(r'[^a-z0-9]+', '', p['title'].lower())}")
        if k not in by_k:
            by_k[k] = {**p, "sources": list(p.get("sources") or [])}
            order.append(k)
        else:
            by_k[k]["sources"].extend(s for s in (p.get("sources") or []) if s not in by_k[k]["sources"])
            [by_k[k].__setitem__(f, p[f]) for f in ("arxiv_id", "bare_arxiv_id", "openalex_id", "published", "year", "cited_by_count", "abstract", "url", "authors") if not by_k[k].get(f) and p.get(f)]
    return [by_k[k] for k in order]
def format_papers_markdown(papers, max_abstract=600):
    rows = []
    for i, p in enumerate(papers, 1):
        meta = [x for x in (str(p.get("year") or ""), f"cited={p['cited_by_count']}" if p.get("cited_by_count") is not None else "", f"arXiv:{p['arxiv_id']}" if p.get("arxiv_id") else "", ", ".join(p.get("authors") or [])) if x]
        rows.append(f"{i}. **{p['title']}** ({' | '.join(meta)})\n   URL: {p.get('url', '')}" + (f"\n   {p['abstract'][:max_abstract]}" if p.get("abstract") else ""))
    return "\n\n".join(rows)
