"""Unit tests for host-side academic paper_search and 4-step deep_research plugin."""
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rsi_agent import tools
from rsi_agent.host_tools import academic, deep_research, search, service
from rsi_agent.tool_plugins import PUBLIC_TOOLS, ToolPluginRegistry

SAMPLE_ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2611.31158v1</id>
    <published>2026-11-23T12:00:00Z</published>
    <title>Reducing RSA-2048 Factoring Resources Below One Billion Toffolis</title>
    <summary>We optimize fault-tolerant circuits for modular exponentiation via verifiable synthesis.</summary>
    <author><name>Alice Zhang</name></author>
    <author><name>Bob Li</name></author>
    <category term="quant-ph"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2301.00001v1</id>
    <published>2023-01-05T00:00:00Z</published>
    <title>Older Toffoli Baseline</title>
    <summary>Legacy circuit construction.</summary>
    <author><name>Old Author</name></author>
    <category term="quant-ph"/>
  </entry>
</feed>
"""

SAMPLE_OPENALEX_WORK = {
    'id': 'https://openalex.org/W7239367419',
    'title': 'Reducing RSA-2048 Factoring Resources Below One Billion Toffolis',
    'publication_year': 2026,
    'publication_date': '2026-11-23',
    'cited_by_count': 7,
    'doi': 'https://doi.org/10.48550/arxiv.2611.31158',
    'primary_location': {'landing_page_url': 'https://arxiv.org/abs/2611.31158'},
    'authorships': [{'author': {'display_name': 'Alice Zhang'}}],
    'abstract_inverted_index': {'Verifiable': [0], 'quantum': [1], 'compilation': [2]},
}

SAMPLE_CITING_WORK = {
    'id': 'https://openalex.org/W9999999999',
    'title': 'Shared Lookups and Lazy Residues: Fewer Toffoli Gates for Factoring RSA-2048',
    'publication_year': 2026,
    'publication_date': '2026-11-06',
    'cited_by_count': 3,
    'doi': 'https://doi.org/10.48550/arxiv.2611.08907',
    'primary_location': {'landing_page_url': 'https://arxiv.org/abs/2611.08907'},
    'authorships': [{'author': {'display_name': 'S. Sharma'}}, {'author': {'display_name': 'H. Lau'}}],
    'abstract_inverted_index': {'Shared': [0], 'lookups': [1], 'cut': [2], 'Toffoli': [3], 'gates': [4]},
}


class AcademicSearchTests(unittest.TestCase):
    def test_arxiv_query_builder_short_and_hyphen_safe(self):
        q = academic._build_arxiv_query('How to reduce Toffoli gates for RSA-2048 factoring in fault-tolerant QROM circuits')
        self.assertIn('all:Toffoli', q)
        self.assertIn('all:"RSA-2048"', q)
        self.assertLessEqual(q.count(' AND '), 5)
        self.assertEqual(academic._build_arxiv_query('ti:QROM AND cat:quant-ph'), 'ti:QROM AND cat:quant-ph')

    def test_search_arxiv_parses_xml_and_filters_year(self):
        with patch.object(academic, '_http_get', return_value=SAMPLE_ARXIV_XML):
            all_res = academic.search_arxiv('Toffoli RSA-2048', max_results=5)
            recent = academic.search_arxiv('Toffoli RSA-2048', max_results=5, year_from=2025)
        self.assertEqual(len(all_res), 2)
        self.assertEqual(len(recent), 1)
        self.assertEqual(recent[0]['arxiv_id'], '2611.31158v1')
        self.assertEqual(recent[0]['bare_arxiv_id'], '2611.31158')

    def test_openalex_and_forward_citations_merge_with_arxiv(self):
        anchor = {**SAMPLE_OPENALEX_WORK, 'id': 'https://openalex.org/W1000', 'title': 'Gidney 2025'}
        def fake_get(url, timeout=20.0, attempts=3):
            if 'export.arxiv.org' in url:
                return SAMPLE_ARXIV_XML
            if 'filter=cites%3AW1000' in url:
                return json.dumps({'results': [SAMPLE_CITING_WORK]})
            if 'doi%3Ahttps%3A%2F%2Fdoi.org%2F10.48550%2Farxiv.2505.15917' in url:
                return json.dumps({'results': [anchor]})
            return json.dumps({'results': [SAMPLE_OPENALEX_WORK]})

        with patch.object(academic, '_http_get', side_effect=fake_get):
            res = academic.paper_search(
                query='Toffoli RSA-2048',
                citations_of='arXiv:2505.15917',
                sort='date',
                year_from=2025,
                count=5,
            )
        self.assertEqual(res['status'], 'ok')
        self.assertEqual(res['anchor']['openalex_id'], 'W1000')
        ids = [p['bare_arxiv_id'] for p in res['papers']]
        self.assertIn('2611.31158', ids)
        self.assertIn('2611.08907', ids)
        merged = next(p for p in res['papers'] if p['bare_arxiv_id'] == '2611.31158')
        self.assertEqual(merged['cited_by_count'], 7)
        self.assertEqual(set(merged['sources']), {'arxiv', 'openalex'})

    def test_arxiv_id_extraction_rejects_non_arxiv_dois_and_invalid_yymm(self):
        non_arxiv = {
            **SAMPLE_OPENALEX_WORK,
            'id': 'https://openalex.org/W123456',
            'doi': 'https://doi.org/10.5194/8976.2025',
            'primary_location': {'landing_page_url': 'https://journal.example/article/5010.2025'},
        }
        parsed = academic._parse_openalex_work(non_arxiv)
        self.assertEqual(parsed['arxiv_id'], '')
        self.assertEqual(parsed['url'], 'https://journal.example/article/5010.2025')
        self.assertEqual(academic.extract_arxiv_ids('See 8976.2025 and 2611.08907 and https://arxiv.org/abs/2610.02321v1'), ['2610.02321'])
        self.assertEqual(academic._bare_arxiv_id('2605.20334'), '2605.20334')
        self.assertEqual(academic._bare_arxiv_id('arXiv:2611.08907v1'), '2611.08907')
        self.assertEqual(academic._bare_arxiv_id('8976.2025'), '')

    def test_paper_search_tolerates_single_source_failure(self):
        with patch.object(academic, 'search_arxiv', return_value=academic._parse_arxiv_xml(SAMPLE_ARXIV_XML)), \
             patch.object(academic, 'search_openalex', side_effect=TimeoutError('oa timeout')):
            res = academic.paper_search(query='Toffoli RSA-2048', count=5)
        self.assertEqual(res['status'], 'ok')
        self.assertEqual(len(res['papers']), 2)
        self.assertTrue(any('openalex: TimeoutError' in w for w in res['warnings']))


class DeepResearchPluginTests(unittest.TestCase):
    def test_plugin_registration_and_standalone_fallback_parity(self):
        self.assertIn('paper_search', PUBLIC_TOOLS)
        self.assertIn('deep_research', PUBLIC_TOOLS)
        self.assertIn('paper_search', tools.PUBLIC_TOOLS)
        self.assertIn('deep_research', tools.PUBLIC_TOOLS)
        reg = ToolPluginRegistry.load()
        reg_names = {s['name'] for s in reg.all_schemas()}
        fallback_names = {s['name'] for s in tools.TOOLS}
        self.assertIn('paper_search', reg_names)
        self.assertIn('deep_research', reg_names)
        self.assertIn('paper_search', fallback_names)
        self.assertIn('deep_research', fallback_names)

    def test_deep_research_four_step_pipeline_and_web_arxiv_enrichment(self):
        plan_json = json.dumps({
            'arxiv_queries': ['Toffoli RSA-2048', 'QROM dense encoding'],
            'web_queries': ['fewer Toffoli gates arXiv 2026'],
            'anchor_papers': ['2505.15917'],
        })
        synth_md = '## 1. 关键前沿突破与文献清单\n- arXiv:2611.31158v1\n- arXiv:2610.02321\n'
        enriched_paper = {
            'title': 'Halving the cost of QROM again via dense encoding',
            'arxiv_id': '2610.02321v1',
            'bare_arxiv_id': '2610.02321',
            'openalex_id': '',
            'published': '2026-10-03',
            'year': 2026,
            'authors': ['D. Motlagh'],
            'cited_by_count': None,
            'url': 'https://arxiv.org/abs/2610.02321v1',
            'categories': ['quant-ph'],
            'abstract': 'Dense encoding halves QROM Toffoli cost.',
            'sources': ['arxiv'],
        }
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            with patch.object(deep_research, '_chat_completion', side_effect=[plan_json, synth_md]), \
                 patch.object(academic, 'search_arxiv', return_value=academic._parse_arxiv_xml(SAMPLE_ARXIV_XML)[:1]), \
                 patch.object(academic, 'search_openalex', return_value=[academic._parse_openalex_work(SAMPLE_OPENALEX_WORK)]), \
                 patch.object(academic, 'forward_citations', return_value={'anchor': None, 'citations': [academic._parse_openalex_work(SAMPLE_CITING_WORK)]}), \
                 patch.object(academic, 'fetch_arxiv_by_ids', return_value=[enriched_paper]) as enrich_mock, \
                 patch.object(search, 'search', return_value=[
                     {'title': 'Xanadu QROM blog', 'url': 'https://www.xanadu.ai/blog/qrom-again', 'summary': 'Dense encoding'},
                 ]), \
                 patch.object(search, 'fetch', return_value=('Xanadu QROM blog', 'See our preprint https://arxiv.org/abs/2610.02321 for details.')):
                res = service.execute('deep_research', {'question': '如何降低 QROM Toffoli 门数？', 'fetch_top': 1}, ws, time.time() + 120)

            self.assertEqual(res['status'], 'ok')
            self.assertEqual(res['summary'], synth_md.strip())
            self.assertIsNotNone(res['report_path'])
            self.assertTrue((ws / res['report_path']).is_file())
            enrich_mock.assert_called_once()
            found_ids = {p['arxiv_id'] for p in res['papers'] if p.get('arxiv_id')}
            self.assertIn('2611.31158v1', found_ids)
            self.assertIn('2611.08907', found_ids)
            self.assertIn('2610.02321v1', found_ids)

    def test_deep_research_graceful_fallback_without_llm_key(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            with patch.object(deep_research, '_chat_completion', side_effect=RuntimeError('No key')), \
                 patch.object(academic, 'search_arxiv', return_value=academic._parse_arxiv_xml(SAMPLE_ARXIV_XML)[:1]), \
                 patch.object(academic, 'search_openalex', return_value=[]), \
                 patch.object(search, 'search', side_effect=RuntimeError('No search key')):
                res = deep_research.deep_research('Toffoli gate optimization QROM', workspace=ws, fetch_top=0)
            self.assertEqual(res['status'], 'ok')
            self.assertIn('Deterministic Fallback', res['summary'])
            self.assertIn('2611.31158v1', res['summary'])
            self.assertTrue((ws / res['report_path']).is_file())


if __name__ == '__main__':
    unittest.main()
