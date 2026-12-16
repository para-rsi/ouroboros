"""Consolidated slim test suite for rsi-skills (API, runtime, installer, discover, regression)."""
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel, pkg=False):
    kw = {"submodule_search_locations": [str(ROOT)]} if pkg else {}
    spec = importlib.util.spec_from_file_location(name, ROOT / rel, **kw)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


api = _load("rsi_skills", "__init__.py", pkg=True)
skills_cli = _load("rsi_skills_cli", "scripts/skills.py")
discover_mod = _load("rsi_kaggle_discover", "skills/atomic/rsi-kaggle-ops/scripts/discover.py")
regression_mod = _load("rsi_kaggle_regression", "skills/atomic/rsi-kaggle-ops/scripts/regression.py")


class _FakePages:
    def __init__(self, pages, *, is_max=True, lb=None, lb_err=None):
        self.pages, self.is_max, self.lb, self.lb_err = list(pages), is_max, lb, lb_err
        self.idx = 0

    def competition(self, slug):
        return {
            "id": 42,
            "competitionName": slug,
            "title": "Demo Comp",
            "evaluationAlgorithm": {"name": "AUC", "isMax": self.is_max},
        }

    def notebooks(self, req):
        out = self.pages[self.idx] if self.idx < len(self.pages) else {"kernels": []}
        self.idx += 1
        return out

    def leaderboard(self, cid):
        if self.lb_err:
            raise self.lb_err
        return self.lb or {}


class TestRsiSkillsSlim(unittest.TestCase):
    def test_catalog_install_snapshot_runtime_and_cli(self):
        cat = api.catalog(ROOT)
        self.assertEqual(cat["library"], "rsi-skills")
        self.assertGreaterEqual(len(cat["skills"]), 1)
        fp = api.fingerprint(cat)
        self.assertEqual(len(fp), 64)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            target = tdp / "installed"
            snap = api.install(target, source=ROOT)
            self.assertEqual(snap.identity, fp)
            entries = snap.entries()
            first = entries[0]["name"]
            ev = tdp / "events.jsonl"
            body = snap.read(first, events=ev, scope="unit")
            self.assertTrue(body.strip())
            self.assertEqual(json.loads(ev.read_text("utf-8").splitlines()[0])["event"], "skill.loaded")
            rendered = snap.render([first], events=ev, scope="render")
            self.assertIn(first, rendered)
            disc = snap.discover(events=ev, scope="disc", relative_to=tdp)
            self.assertIn(".rsi-runtime.py", disc)
            staged = snap.stage(tdp / "ws")
            self.assertEqual(staged.identity, snap.identity)
            self.assertEqual(snap.stage(tdp / "ws").identity, snap.identity)
            # Idempotent reinstall & CLI commands
            self.assertIn("Already installed", skills_cli.run_install(ROOT, target))
            cp = subprocess.run(
                [sys.executable, str(ROOT / "scripts/skills.py"), "--source", str(ROOT), "check"],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("Validated", cp.stdout)
            cp2 = subprocess.run(
                [sys.executable, str(target / ".rsi-runtime.py"), "list"],
                capture_output=True, text=True, check=True,
            )
            self.assertTrue(json.loads(cp2.stdout))
            cp3 = subprocess.run(
                [sys.executable, str(ROOT / "scripts/skills.py"), "--source", str(ROOT), "uninstall", "--target", str(target)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("Removed", cp3.stdout)
            # Tamper detection on runtime
            snap2 = api.install(target, source=ROOT)
            (target / ".rsi-runtime.py").write_text("# tampered\n", "utf-8")
            with self.assertRaises(ValueError):
                api.open_snapshot(target)
            with self.assertRaises(ValueError):
                snap2.entries()

    def test_load_config_validation(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "cfg.json"
            cfg.write_text(json.dumps({"library_path": "./lib", "selection": "auto"}), "utf-8")
            res = api.load_config(cfg)
            self.assertEqual(res["selection"], "auto")
            self.assertEqual(res["library_path"], str((Path(td) / "lib").resolve()))
            with self.assertRaises(ValueError):
                api.load_config({"library_path": "x", "selection": "manual"})

    def test_discover_slug_ranking_and_lb(self):
        self.assertEqual(discover_mod.competition_slug("titanic"), "titanic")
        self.assertEqual(discover_mod.competition_slug("https://www.kaggle.com/competitions/titanic/code"), "titanic")
        with self.assertRaises(ValueError):
            discover_mod.competition_slug("https://www.kaggle.com/competitions/titanic/leaderboard?tab=private")
        pages = [
            {
                "kernels": [
                    {"title": "nb1", "scriptUrl": "/code/alice/nb1", "bestPublicScore": 0.91, "totalVotes": 5, "scriptVersionId": 1},
                    {"title": "nb2", "scriptUrl": "/code/bob/nb2", "bestPublicScore": 0.85, "totalVotes": 9, "scriptVersionId": 2},
                ],
                "pinnedKernels": [
                    {"title": "pin", "scriptUrl": "/code/carol/pin", "bestPublicScore": None, "totalVotes": 1},
                ],
            }
        ]
        lb = {
            "publicLeaderboard": [
                {"teamId": 1, "rank": 1, "displayScore": "0.95"},
                {"teamId": 2, "rank": 2, "displayScore": "0.91"},
                {"teamId": 3, "rank": 0, "displayScore": "0.50"},
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            out.mkdir()
            rep = discover_mod.discover(_FakePages(pages, lb=lb), "demo", "auto", 5, 10, 2, out)
            self.assertEqual(rep["direction"], "higher")
            self.assertEqual(rep["leaderboard"]["status"], "complete")
            self.assertEqual(rep["candidates"][0]["author"], "alice")
            self.assertEqual(rep["candidates"][0]["leaderboard_position"]["score_rank_start"], 2)
            out2 = Path(td) / "out2"
            out2.mkdir()
            rep2 = discover_mod.discover(_FakePages(pages, is_max=False, lb_err=ValueError("down")), "demo", "auto", 1, 10, 1, out2)
            self.assertEqual(rep2["direction"], "lower")
            self.assertEqual(rep2["leaderboard"]["status"], "unavailable")
            self.assertEqual(rep2["candidates"][0]["author"], "bob")

    def test_regression_preflight_pass_and_blocks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            code = root / "train.py"
            art = root / "sub.csv"
            meta = root / "kernel-metadata.json"
            code.write_text("print(1)\n", "utf-8")
            art.write_text("id,y\n1,0.5\n", "utf-8")
            meta.write_text(json.dumps({"is_private": True}), "utf-8")
            c_sha = hashlib.sha256(code.read_bytes()).hexdigest()
            a_sha = hashlib.sha256(art.read_bytes()).hexdigest()
            for cid, sc in (("base", 0.80), ("cand", 0.85)):
                (root / f"{cid}.json").write_text(json.dumps({
                    "candidate_id": cid, "code_sha256": c_sha, "artifact_sha256": a_sha,
                    "competition": "demo", "metric": "auc", "protocol": "5fold", "direction": "higher",
                    "kind": "validation", "status": "complete", "artifact_valid": True, "score": sc,
                }), "utf-8")
            plan = {
                "competition": "demo", "metric": "auc", "protocol": "5fold", "direction": "higher",
                "baseline_id": "base",
                "uploads": [{"resource": "nb", "visibility": "private", "kind": "kaggle-notebook", "metadata": "kernel-metadata.json"}],
                "candidates": [
                    {"id": "base", "code": "train.py", "artifact": "sub.csv", "evaluation": "base.json"},
                    {"id": "cand", "code": "train.py", "artifact": "sub.csv", "evaluation": "cand.json"},
                ],
            }
            res = regression_mod.check(plan, root)
            self.assertTrue(res["passed"])
            self.assertEqual(res["selected_id"], "cand")
            self.assertEqual(res["decision"], "validation_improvement")
            plan["uploads"][0]["visibility"] = "public"
            bad = regression_mod.check(plan, root)
            self.assertFalse(bad["passed"])
            self.assertEqual(bad["decision"], "blocked")


if __name__ == "__main__":
    unittest.main()
