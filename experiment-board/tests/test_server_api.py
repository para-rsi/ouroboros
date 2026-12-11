"""HTTP API integration tests using ThreadingHTTPServer on an ephemeral port."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from board.cache import BoardStateStore
from board.config import BoardConfig
from board.server import create_server
from board.summaries import SummaryStore


def _write_json(path: str, obj: object) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)


class ServerApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = self._tmp.name
        exp_dir = os.path.join(root, "rsi-sprint", "climx_r3_u007")
        run_dir = os.path.join(exp_dir, "run")

        _write_json(
            os.path.join(run_dir, "CONFIG.json"),
            {
                "condition": "D",
                "u_enabled": False,
                "started_epoch": 1000.0,
                "inputs": {"p_version": "p5", "m_version": "m3"},
                "selection": {"metric": "heldout_rnnse", "mode": "max"},
                "budget": {"deadline_epoch": 5000.0, "gpu_seconds": 7200},
                "mid_submissions": {"enabled": False, "competition": "climx-main-track"},
            },
        )
        _write_json(
            os.path.join(run_dir, "STATE.json"),
            {
                "status": "running",
                "phase": "research",
                "revision": 2,
                "director": {"status": "completed", "pid": os.getpid()},
                "tasks": {
                    "t1": {"status": "running", "family": "neural", "pid": os.getpid()},
                },
                "candidates": [
                    {
                        "id": "baseline-0",
                        "source": "host_qualified_startpoint",
                        "family": "baseline",
                        "return": {
                            "saved_epoch": 1010.0,
                            "evaluation": {"results": {"valid": True, "heldout_rnnse": 0.10}},
                            "delivery_validation": {"valid": True},
                        },
                    },
                    {
                        "id": "t1:1",
                        "task_id": "t1",
                        "return": {
                            "saved_epoch": 1100.0,
                            "evaluation": {"results": {"valid": True, "heldout_rnnse": 0.12}},
                            "delivery_validation": {"valid": True},
                        },
                    },
                ],
                "decisions": {
                    "director-0": {"action": "dispatch", "based_on_revision": 0, "reason": "start neural"}
                },
            },
        )
        with open(os.path.join(run_dir, "events.jsonl"), "w", encoding="utf-8") as fh:
            fh.write('{"epoch": 1010, "type": "start"}\n{"epoch": 1100, "type": "return"}\n')
        res_dir = os.path.join(run_dir, "live", "research")
        os.makedirs(res_dir, exist_ok=True)
        with open(os.path.join(res_dir, "dr-20261129-demo.md"), "w", encoding="utf-8") as fh:
            fh.write("# Demo Deep Research\n\nKey finding: Fourier neural operators.\n")

        web_dir = Path(__file__).resolve().parent.parent / "web"
        cfg = BoardConfig(
            host="127.0.0.1",
            port=0,
            roots=[root],
            portfolio_dir=None,
            egguo_registry_path=None,
            benchmark_cache_path=None,
            standings_history_path=None,
            summary_cache_path=None,
            harvest_jobs_path=None,
            harvest_staging_dir=Path(root) / "harvest-staging",
            mlebench_source_dir=None,
            mlebench_data_dir=None,
            shared_gpu_sched_path=None,
            legacy_gpu_sched_path=None,
            enable_live_kaggle=False,
            enable_auto_summary=False,
            operator_token="test-operator-token-api",
            web_dir=web_dir,
        )
        store = BoardStateStore(
            cfg,
            systemd_discoverer=lambda: [],
            cockpit_fetcher=lambda _url, _t: None,
            summary_store=SummaryStore(
                enable_auto=False,
                primary_fn=lambda _pack: None,
                fallback_fn=lambda _pack: None,
                clock=lambda: 1500.0,
            ),
            clock=lambda: 1500.0,
        )
        self.server = create_server(cfg, store=store)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)
        self._tmp.cleanup()

    def _get(self, path: str) -> tuple[int, dict | str]:
        url = f"http://127.0.0.1:{self.port}{path}"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                raw = resp.read().decode("utf-8")
                ctype = resp.headers.get("Content-Type", "")
                if "application/json" in ctype:
                    return resp.status, json.loads(raw)
                return resp.status, raw
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8")
            try:
                return exc.code, json.loads(raw)
            except json.JSONDecodeError:
                return exc.code, raw

    def test_endpoints_and_security_guards(self) -> None:
        st, health = self._get("/api/health")
        self.assertEqual(st, 200)
        self.assertTrue(health["ok"])
        self.assertEqual(health["run_count"], 1)
        self.assertEqual(health["active_count"], 1)
        self.assertFalse(health["cockpit_gpu_available"])

        st, ov = self._get("/api/overview?window=7d")
        self.assertEqual(st, 200)
        self.assertEqual(len(ov["runs"]), 1)
        run_id = ov["runs"][0]["run_id"]
        self.assertEqual(run_id, "rsi-sprint--climx_r3_u007")

        # Curated group (2026-12 medal pool 5+1) exposed cleanly even with zero local runs for new slugs
        cgroups = ov.get("curated_groups") or []
        medal_grp = next((g for g in cgroups if g.get("id") == "dec2026_medal_pool"), None)
        self.assertIsNotNone(medal_grp)
        assert medal_grp is not None
        self.assertEqual(medal_grp["counts"]["total"], 6)
        self.assertEqual(medal_grp["counts"]["medal_total"], 5)
        self.assertEqual(medal_grp["counts"]["special_non_medal_total"], 1)
        self.assertEqual(len(medal_grp["medal_items"]), 5)
        self.assertEqual(len(medal_grp["special_items"]), 1)
        self.assertIs(medal_grp["special_items"][0]["awards_points"], False)
        self.assertEqual(medal_grp["special_items"][0]["competition"], "physical-engineerings-last-exam")

        # Summary endpoint works safely for brand-new curated slugs with zero local run dirs
        for new_slug in ("generalist-gaming-agent", "physical-engineerings-last-exam"):
            st_ns, ns_sum = self._get(f"/api/summary?competition={new_slug}")
            self.assertEqual(st_ns, 200)
            self.assertEqual(ns_sum["competition"], new_slug)

        st, detail = self._get(f"/api/runs/{run_id}")
        self.assertEqual(st, 200)
        self.assertEqual(detail["run"]["best_local_score"], 0.12)
        self.assertEqual(len(detail["score_series"]), 2)
        self.assertEqual(len(detail["decisions"]), 1)

        st, logs = self._get(f"/api/runs/{run_id}/logs?source=events&tail=10")
        self.assertEqual(st, 200)
        self.assertEqual(len(logs["lines"]), 2)

        # Query-param aliases used by Antigravity sidebar sidecar
        st, detail_q = self._get(f"/api/run?id={run_id}")
        self.assertEqual(st, 200)
        self.assertEqual(detail_q["run"]["best_local_score"], 0.12)

        st, logs_q = self._get(f"/api/run/logs?id={run_id}&source=events&tail=10")
        self.assertEqual(st, 200)
        self.assertEqual(len(logs_q["lines"]), 2)

        st, cmp_data = self._get("/api/compare")
        self.assertEqual(st, 200)
        self.assertEqual(cmp_data["competitions"][0]["competition"], "climx-main-track")

        # Evolution & research report endpoints
        self.assertIn("harvest_queue", ov)
        self.assertIn("standings_history", ov)

        st, evo = self._get("/api/evolution?window=all")
        self.assertEqual(st, 200)
        self.assertEqual(evo["totals"]["runs"], 1)
        self.assertEqual(evo["totals"]["research_reports"], 1)
        self.assertEqual(len(evo["p_generations"]), 1)
        self.assertEqual(evo["research_library"][0]["filename"], "dr-20261129-demo.md")

        st, mle = self._get("/api/mlebench")
        self.assertEqual(st, 200)
        self.assertEqual(mle["totals"]["lite_total"], 22)
        self.assertEqual(len(mle["tasks"]), 22)

        st, rep = self._get(f"/api/run/research?id={run_id}&file=dr-20261129-demo.md")
        self.assertEqual(st, 200)
        self.assertIn("Fourier neural operators", rep["content"])

        st, bad_rep = self._get(f"/api/run/research?id={run_id}&file=../../etc/passwd")
        self.assertEqual(st, 400)
        self.assertEqual(bad_rep["error"], "invalid_research_filename")

        st, miss_rep = self._get(f"/api/run/research?id={run_id}&file=missing.md")
        self.assertEqual(st, 404)
        self.assertEqual(miss_rep["error"], "report_not_found")

        st, bad_sum = self._get("/api/summary")
        self.assertEqual(st, 400)
        self.assertEqual(bad_sum["error"], "missing_competition")

        st, nf_sum = self._get("/api/summary?competition=nonexistent-slug")
        self.assertEqual(st, 404)
        self.assertEqual(nf_sum["error"], "competition_not_found")

        # 404 & 400 error cases
        st, nf = self._get("/api/runs/does-not-exist")
        self.assertEqual(st, 404)
        self.assertEqual(nf["error"], "run_not_found")

        st, bad_src = self._get(f"/api/runs/{run_id}/logs?source=secret")
        self.assertEqual(st, 400)
        self.assertEqual(bad_src["error"], "invalid_log_source")

        # Static index and path traversal rejection
        st, html = self._get("/")
        self.assertEqual(st, 200)
        self.assertIn("RSI Experiment Board", html)

        st, trav = self._get("/web/../../board/config.py")
        self.assertEqual(st, 403)

        # Read-only enforcement (arbitrary POST rejected with 405)
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/overview",
            data=b"{}",
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=3.0)
        self.assertEqual(ctx.exception.code, 405)

        # Scoped Harvest submit endpoint: GET jobs works; loopback mode allows write without token (still enforces Same-Origin & allowlist)
        st, hjobs = self._get("/api/harvest/jobs")
        self.assertEqual(st, 200)
        self.assertTrue(hjobs["submit_enabled"])
        self.assertEqual(hjobs["jobs"], [])

        st_auth, auth_doc = self._get("/api/launcher/auth")
        self.assertEqual(st_auth, 200)
        self.assertEqual(auth_doc["auth_required"], False)
        self.assertEqual(auth_doc["loopback_only"], True)
        self.assertEqual(auth_doc["unlocked"], True)

        loopback_req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/harvest/submit",
            data=json.dumps({"competition": "climx-main-track", "run_id": "nonexistent"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(loopback_req, timeout=3.0)
        self.assertEqual(ctx.exception.code, 404)
        self.assertEqual(json.loads(ctx.exception.read().decode("utf-8"))["error"], "harvest_candidate_not_found")

        # Loopback STILL enforces Origin & Content-Type strictly!
        bad_origin_req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/harvest/submit",
            data=json.dumps({"competition": "climx-main-track", "run_id": "nonexistent"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": "http://evil.invalid:9999"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx_orig:
            urllib.request.urlopen(bad_origin_req, timeout=3.0)
        self.assertEqual(ctx_orig.exception.code, 403)
        self.assertEqual(json.loads(ctx_orig.exception.read().decode("utf-8"))["error"], "origin_mismatch")

    def test_non_loopback_enforces_operator_token_fail_closed(self) -> None:
        web_dir = Path(__file__).resolve().parent.parent / "web"
        cfg_pub = BoardConfig(
            host="0.0.0.0",
            port=0,
            roots=[self._tmp.name],
            portfolio_dir=None,
            egguo_registry_path=None,
            benchmark_cache_path=None,
            standings_history_path=None,
            summary_cache_path=None,
            harvest_jobs_path=None,
            harvest_staging_dir=Path(self._tmp.name) / "harvest-staging-pub",
            mlebench_source_dir=None,
            mlebench_data_dir=None,
            shared_gpu_sched_path=None,
            legacy_gpu_sched_path=None,
            enable_live_kaggle=False,
            enable_auto_summary=False,
            operator_token="test-operator-token-api",
            web_dir=web_dir,
        )
        store_pub = BoardStateStore(
            cfg_pub,
            systemd_discoverer=lambda: [],
            cockpit_fetcher=lambda _url, _t: None,
            clock=lambda: 1500.0,
        )
        srv = create_server(cfg_pub, store=store_pub)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/launcher/auth", timeout=3.0) as resp:
                auth_doc = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(
                auth_doc,
                {"auth_required": True, "loopback_only": False, "configured": True, "unlocked": False},
            )

            unauth_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/harvest/submit",
                data=json.dumps({"competition": "climx-main-track", "run_id": "nonexistent"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_unauth:
                urllib.request.urlopen(unauth_req, timeout=3.0)
            self.assertEqual(ctx_unauth.exception.code, 401)
            self.assertEqual(json.loads(ctx_unauth.exception.read().decode("utf-8"))["error"], "operator_auth_required")

            authed_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/harvest/submit",
                data=json.dumps({"competition": "climx-main-track", "run_id": "nonexistent"}).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-RSI-Operator-Token": "test-operator-token-api",
                },
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_ok:
                urllib.request.urlopen(authed_req, timeout=3.0)
            self.assertEqual(ctx_ok.exception.code, 404)
            self.assertEqual(json.loads(ctx_ok.exception.read().decode("utf-8"))["error"], "harvest_candidate_not_found")
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
