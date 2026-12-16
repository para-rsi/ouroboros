#!/usr/bin/env python3
"""Host-only isolated worker invoking assafelovic/gpt-researcher (CONTEXT_FILTER=keyword, Tavily->Serper failover)."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import sys
import time


_SITE_OPERATOR_PATTERN = re.compile(r"site:(\S+)", re.IGNORECASE)


def _scrub(text: str, *secrets: str) -> str:
    out = str(text or "")
    for sec in secrets:
        if sec and len(sec) >= 6:
            out = out.replace(sec, "[redacted]")
    return out


def _configure_env() -> tuple[str, str, str]:
    model = str(os.environ.get("RSI_GPTR_MODEL") or "gpt-6.2-sol").strip()
    os.environ["FAST_LLM"] = f"openai:{model}"
    os.environ["SMART_LLM"] = f"openai:{model}"
    os.environ["STRATEGIC_LLM"] = f"openai:{model}"
    os.environ.setdefault("CONTEXT_FILTER", "keyword")
    os.environ.setdefault("MAX_ITERATIONS", "3")
    os.environ.setdefault("TOTAL_WORDS", "1800")
    os.environ.setdefault("REPORT_FORMAT", "APA")
    os.environ.setdefault("CURATE_SOURCES", "False")
    tavily_key = str(os.environ.get("TAVILY_API_KEY") or "").strip()
    serper_key = str(os.environ.get("SERPER_API_KEY") or "").strip()
    if tavily_key:
        os.environ["RETRIEVER"] = "tavily"
    elif serper_key:
        os.environ["RETRIEVER"] = "serper"
    else:
        sys.stderr.write("missing_search_credentials: neither TAVILY_API_KEY nor SERPER_API_KEY configured\n")
        raise SystemExit(2)
    return model, tavily_key, serper_key


def _context_text(context, researcher) -> str:
    parts: list[str] = []
    for src in (context, getattr(researcher, "context", None)):
        if isinstance(src, str) and src.strip():
            parts.append(src.strip())
        elif isinstance(src, (list, tuple)):
            parts.extend(str(x).strip() for x in src if str(x or "").strip())
    return "\n".join(parts).strip()


def _is_empty_source_report(report: str, *, visited_count: int, successful_searches: int) -> bool:
    clean = str(report or "").strip()
    if not clean:
        return True
    low = clean.lower()
    if visited_count == 0 and successful_searches == 0 and any(
        tok in low for tok in ("no sources were retrieved", "no relevant sources", "could not retrieve any sources")
    ):
        return True
    return False


async def _run(topic: str, out_md: Path, out_meta: Path) -> None:
    model, tavily_key, serper_key = _configure_env()
    from gpt_researcher import GPTResearcher
    import gpt_researcher.retrievers.serper.serper as serper_mod
    import gpt_researcher.retrievers.tavily.tavily_search as tavily_mod

    state: dict = {
        "initial_provider": "tavily" if tavily_key else "serper",
        "tavily_calls": 0,
        "serper_calls": 0,
        "successful_searches": 0,
        "failed_searches": 0,
        "use_serper": not bool(tavily_key),
        "fallback_reason": None if tavily_key else "missing_tavily_key",
        "error": None,
    }
    visited: list = []
    sub_qs: list = []
    context_chars = 0
    t0 = time.time()

    orig_serper_search = serper_mod.SerperSearch.search

    def _run_serper(query: str, query_domains, max_results: int) -> list[dict]:
        state["serper_calls"] += 1
        try:
            rows = orig_serper_search(serper_mod.SerperSearch(query, query_domains=query_domains), max_results=max_results) or []
        except Exception:
            state["failed_searches"] += 1
            return []
        if rows:
            state["successful_searches"] += 1
        else:
            state["failed_searches"] += 1
        return rows

    def _counted_serper(self, max_results=7):
        state["serper_calls"] += 1
        try:
            rows = orig_serper_search(self, max_results=max_results) or []
        except Exception:
            state["failed_searches"] += 1
            return []
        if rows:
            state["successful_searches"] += 1
        else:
            state["failed_searches"] += 1
        return rows

    serper_mod.SerperSearch.search = _counted_serper

    def _tavily_with_failover(self, max_results=10):
        if max_results <= 0:
            return []
        if state["use_serper"] and serper_key:
            return _run_serper(self.query, self.query_domains, max_results)
        state["tavily_calls"] += 1
        try:
            query = self.query
            include_domains = self.query_domains
            site_domains = _SITE_OPERATOR_PATTERN.findall(query)
            if site_domains:
                query = _SITE_OPERATOR_PATTERN.sub("", query).strip()
                site_domains = [d.strip(",").split("/")[0] for d in site_domains]
                include_domains = list(dict.fromkeys(site_domains + (include_domains or [])))
            if include_domains:
                clean_domains = [d.strip() for d in include_domains if isinstance(d, str) and d.strip()]
                include_domains = list(dict.fromkeys(clean_domains)) or None
            else:
                include_domains = None
            results = self._search(
                query[:400],
                search_depth="basic",
                max_results=max_results,
                topic=self.topic,
                include_domains=include_domains,
            )
            if not isinstance(results, dict):
                raise RuntimeError("tavily_invalid_response")
            sources = results.get("results", [])
            if not isinstance(sources, list) or not sources:
                raise RuntimeError("tavily_empty_results")
            out = []
            for obj in sources:
                if not isinstance(obj, dict):
                    continue
                href = obj.get("url")
                if not href:
                    continue
                body = obj.get("content") or obj.get("snippet") or ""
                out.append({"href": href, "body": body})
            if not out:
                raise RuntimeError("tavily_empty_results")
            state["successful_searches"] += 1
            return out[:max_results]
        except Exception as exc:
            resp = getattr(exc, "response", None)
            status = getattr(resp, "status_code", None)
            reason = f"tavily_http_{status}" if status else _scrub(f"tavily_{type(exc).__name__}:{exc}", tavily_key, serper_key)[:120]
            if serper_key:
                if not state["fallback_reason"]:
                    state["fallback_reason"] = reason
                if status in (401, 402, 403, 429, 432):
                    state["use_serper"] = True
                return _run_serper(self.query, self.query_domains, max_results)
            state["failed_searches"] += 1
            return []

    tavily_mod.TavilySearch.search = _tavily_with_failover

    try:
        researcher = GPTResearcher(query=topic, report_type="research_report", verbose=False)
        context = await researcher.conduct_research()
        visited = list(researcher.visited_urls) if hasattr(researcher, "visited_urls") else []
        sub_qs = list(researcher.sub_queries) if hasattr(researcher, "sub_queries") else []
        ctx_str = _context_text(context, researcher)
        context_chars = len(ctx_str)
        total_attempts = state["tavily_calls"] + state["serper_calls"]
        if not ctx_str or (total_attempts > 0 and state["successful_searches"] == 0 and not visited):
            state["error"] = "gptr_all_searches_failed_or_empty_context"
            sys.stderr.write("gptr_all_searches_failed_or_empty_context: retrieval returned no usable sources/context\n")
            raise SystemExit(3)
        report = await researcher.write_report()
        if _is_empty_source_report(report, visited_count=len(visited), successful_searches=state["successful_searches"]):
            state["error"] = "gptr_empty_or_no_source_report"
            sys.stderr.write("gptr_empty_or_no_source_report: generated report had no retrieved sources\n")
            raise SystemExit(3)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(str(report or ""), encoding="utf-8")
    except SystemExit:
        raise
    except Exception as exc:
        state["error"] = _scrub(f"{type(exc).__name__}:{exc}", tavily_key, serper_key)[:240]
        sys.stderr.write(state["error"] + "\n")
        raise SystemExit(1) from None
    finally:
        elapsed = round(time.time() - t0, 2)
        if state["tavily_calls"] > 0 and state["serper_calls"] > 0:
            search_provider = "tavily->serper"
        elif state["serper_calls"] > 0:
            search_provider = "serper"
        else:
            search_provider = state["initial_provider"]
        out_meta.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "elapsed_s": elapsed,
            "model": model,
            "search_provider": search_provider,
            "search_fallback_reason": state["fallback_reason"],
            "search_calls": int(state["tavily_calls"] + state["serper_calls"]),
            "tavily_search_calls": int(state["tavily_calls"]),
            "serper_search_calls": int(state["serper_calls"]),
            "successful_searches": int(state["successful_searches"]),
            "failed_searches": int(state["failed_searches"]),
            "visited_urls_count": len(visited),
            "context_chars": context_chars,
            "sub_queries": sub_qs,
            "error": state["error"],
        }
        out_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Isolated gpt-researcher worker")
    ap.add_argument("--topic-file", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-meta", required=True)
    ns = ap.parse_args(argv)
    topic = Path(ns.topic_file).read_text(encoding="utf-8").strip()
    if not topic:
        sys.stderr.write("empty_topic\n")
        return 2
    asyncio.run(_run(topic, Path(ns.out_md), Path(ns.out_meta)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
