"""Unit tests for dual-engine, change-triggered competition summaries."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import ProxyHandler

from board.summaries import (
    SummaryStore,
    build_competition_evidence,
    call_phanthy_summary,
    find_latest_tree_dir,
)


class SummaryStoreTests(unittest.TestCase):
    def test_find_latest_tree_dir_picks_highest_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem = Path(tmp)
            (mem / "quantum-tree-v2").mkdir()
            (mem / "quantum-tree-v3").mkdir()
            (mem / "quantum-tree-v10").mkdir()
            picked = find_latest_tree_dir(mem, "google-verifiable-quantum-circuit-compilation")
            self.assertIsNotNone(picked)
            self.assertEqual(picked.name, "quantum-tree-v10")

    def test_evidence_gap_hints_respect_min_and_max_directions(self) -> None:
        pack_min, _, _ = build_competition_evidence(
            slug="obscura",
            standing={
                "competition": "obscura",
                "direction": "min",
                "ended": True,
                "my_public": 1.03733,
                "open_source_best": 1.12427,
                "lb_top10": 1.0012,
                "lb_top1": 0.92847,
                "rank": 15,
                "total_teams": 86,
            },
            comp_runs=[],
            run_dir_map={},
            portfolio_note={"note": "cross-site shift"},
            memory_dir=None,
        )
        self.assertIn("已领先开源最佳", pack_min["standing"]["gap_vs_open_source"])
        self.assertIn("落后公榜前十线", pack_min["standing"]["gap_vs_top10"])

        pack_max, _, _ = build_competition_evidence(
            slug="enveda-CASMI26-molecule-id-mass-spectra",
            standing={
                "competition": "enveda-CASMI26-molecule-id-mass-spectra",
                "direction": "max",
                "ended": False,
                "my_public": 0.446,
                "open_source_best": 0.509,
                "lb_top10": 0.526,
                "lb_top1": 0.554,
            },
            comp_runs=[],
            run_dir_map={},
            portfolio_note=None,
            memory_dir=None,
        )
        self.assertIn("落后开源最佳", pack_max["standing"]["gap_vs_open_source"])

    def test_primary_and_fallback_and_change_triggered_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "comp_summaries.json"
            mem_dir = Path(tmp) / "mem"
            tree_dir = mem_dir / "obscura-tree-v1"
            tree_dir.mkdir(parents=True)
            (tree_dir / "TRAJECTORY.md").write_text("# Obscura trajectory v1\n", encoding="utf-8")

            calls = {"primary": 0, "fallback": 0}
            fail_primary = {"flag": False}

            def primary_fn(pack):
                calls["primary"] += 1
                if fail_primary["flag"]:
                    return None
                return {
                    "status_tag": "已截榜·领先开源",
                    "strategy": f"主力融合方案（公榜 {pack['standing']['my_public_score']}）。",
                    "blocker": "跨站点迁移存在偏移。",
                    "next_step": "复盘并沉淀稳定验证框架。",
                    "engine": "agy",
                    "model": "gemini-4-hydrogen-medium",
                    "model_label": "Hydrogen",
                    "latency_s": 1.2,
                }

            def fallback_fn(pack):
                calls["fallback"] += 1
                return {
                    "status_tag": "兜底生成·领先开源",
                    "strategy": "使用多模态融合与稳健验证。",
                    "blocker": "距前十线尚有差距。",
                    "next_step": "总结防过拟合经验。",
                    "engine": "gateway",
                    "model": "phanrouter/deepseek-v4.1-flash-1017",
                    "model_label": "DS Flash",
                    "latency_s": 0.8,
                }

            now_val = [1000.0]
            store = SummaryStore(
                portfolio_dir=None,
                memory_dir=mem_dir,
                cache_path=cache_path,
                enable_auto=True,
                primary_fn=primary_fn,
                fallback_fn=fallback_fn,
                clock=lambda: now_val[0],
            )
            standings = [
                {
                    "competition": "obscura",
                    "group": "board",
                    "direction": "min",
                    "ended": True,
                    "my_public": 1.03733,
                    "open_source_best": 1.12427,
                    "lb_top1": 0.92847,
                    "lb_top10": 1.0012,
                    "rank": 15,
                    "total_teams": 86,
                    "active_count": 0,
                }
            ]

            # First snapshot enqueues primary-board slug automatically
            store.get_snapshot(standings, [], {})
            for _ in range(40):
                sums, st = store.get_snapshot(standings, [], {})
                if sums["obscura"]["ready"] and not sums["obscura"]["generating"]:
                    break
                time.sleep(0.02)

            self.assertEqual(calls["primary"], 1)
            self.assertEqual(calls["fallback"], 0)
            self.assertEqual(sums["obscura"]["model_label"], "Hydrogen")
            self.assertEqual(sums["obscura"]["evidence_meta"]["tree"], "obscura-tree-v1")

            # Repeated poll with only noisy rank/total_teams change must NOT re-trigger LLM
            standings[0]["total_teams"] = 87
            now_val[0] = 1500.0
            sums2, _ = store.get_snapshot(standings, [], {})
            self.assertFalse(sums2["obscura"]["generating"])
            self.assertEqual(calls["primary"], 1)

            # Material score change + primary outage triggers seamless fallback while keeping cached text readable
            fail_primary["flag"] = True
            standings[0]["my_public"] = 1.01
            now_val[0] = 2000.0
            sums3, _ = store.get_snapshot(standings, [], {})
            # While regenerating, previous summary remains ready & readable (no ugly raw draft!)
            self.assertTrue(sums3["obscura"]["ready"])

            for _ in range(40):
                sums4, _ = store.get_snapshot(standings, [], {})
                if sums4["obscura"]["engine"] == "gateway" and not sums4["obscura"]["generating"]:
                    break
                time.sleep(0.02)

            self.assertEqual(calls["fallback"], 1)
            self.assertEqual(sums4["obscura"]["model_label"], "DS Flash")
            self.assertEqual(sums4["obscura"]["status_tag"], "兜底生成·领先开源")

            # Disk persistence check
            reloaded = SummaryStore(
                portfolio_dir=None,
                memory_dir=mem_dir,
                cache_path=cache_path,
                enable_auto=False,
                clock=lambda: 2100.0,
            )
            sums5, st5 = reloaded.get_snapshot(standings, [], {})
            self.assertEqual(st5["ready_count"], 1)
            self.assertEqual(sums5["obscura"]["status_tag"], "兜底生成·领先开源")

    def test_call_phanthy_summary_success_fenced_and_error(self) -> None:
        pack = {"competition": "obscura", "standing": {"my_public_score": 1.037}}
        sample_out = {
            "status_tag": "领先开源·冲刺前十",
            "strategy": "多模型融合并做跨站点特征校准。",
            "blocker": "测试集存在分布偏移。",
            "next_step": "增加按站点分层的验证权重。",
        }
        captured = []

        class _FakeResp:
            def __init__(self, body: dict):
                self._raw = json.dumps(body, ensure_ascii=False).encode("utf-8")

            def read(self):
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        class _FakeOpener:
            def open(self, req, timeout=None):
                captured.append((req, timeout))
                content = "```json\n" + json.dumps(sample_out, ensure_ascii=False) + "\n```"
                return _FakeResp({"choices": [{"message": {"content": content}}]})

        with patch("board.summaries._read_phanthy_creds", return_value=("http://127.0.0.1:8789/v1/chat/completions", "k123")), \
             patch("board.summaries.build_opener", return_value=_FakeOpener()) as bo:
            res = call_phanthy_summary(pack)

        self.assertIsNotNone(res)
        self.assertEqual(res["engine"], "phanthy")
        self.assertEqual(res["model"], "phanthy.com/deepseek-v4")
        self.assertEqual(res["model_label"], "DS V4")
        self.assertEqual(res["status_tag"], sample_out["status_tag"])
        self.assertIsInstance(bo.call_args.args[0], ProxyHandler)
        self.assertEqual(bo.call_args.args[0].proxies, {})
        self.assertEqual(captured[0][0].get_header("Authorization"), "Bearer k123")

        class _ErrOpener:
            def open(self, req, timeout=None):
                raise HTTPError(req.full_url, 502, "Bad Gateway", {}, BytesIO(b"err"))

        with patch("board.summaries._read_phanthy_creds", return_value=("http://127.0.0.1:8789/v1/chat/completions", "k123")), \
             patch("board.summaries.build_opener", return_value=_ErrOpener()):
            err_res = call_phanthy_summary(pack)
        self.assertIsNone(err_res)

    def test_summary_store_defaults_use_phanthy_not_agy(self) -> None:
        pack = {"competition": "obscura", "standing": {"my_public_score": 1.037}}
        with tempfile.TemporaryDirectory() as tmp:
            store = SummaryStore(
                portfolio_dir=None,
                cache_path=Path(tmp) / "comp_summaries.json",
                enable_auto=False,
            )
            self.assertEqual(store._primary_model, "phanthy.com/deepseek-v4")
            self.assertEqual(store._fallback_model, "deepseek-v4.1-flash-1017")
            expected = {
                "status_tag": "稳步推进·领先开源",
                "strategy": "主力多模型融合。",
                "blocker": "暂无明显阻塞。",
                "next_step": "继续验证稳定性。",
                "engine": "phanthy",
                "model": "phanthy.com/deepseek-v4",
                "model_label": "DS V4",
                "latency_s": 0.5,
            }
            with patch("board.summaries.call_phanthy_summary", return_value=expected) as cp:
                res = store._primary_fn(pack)
            cp.assert_called_once()
            self.assertEqual(res["engine"], "phanthy")

            fb_expected = dict(expected, model="deepseek-v4.1-flash-1017", model_label="DS Flash")
            with patch("board.summaries.call_phanthy_summary", return_value=fb_expected) as cp2, \
                 patch("board.summaries.call_gateway_summary") as cg:
                fb_res = store._fallback_fn(pack)
            cp2.assert_called_once()
            cg.assert_not_called()
            self.assertEqual(fb_res["model_label"], "DS Flash")


if __name__ == "__main__":
    unittest.main()
