"""Exercise portable discovery, score provenance and bounded pagination."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "skills/atomic/rsi-kaggle-open-sota/scripts/discover.py"
spec = importlib.util.spec_from_file_location("kaggle_open_sota", SCRIPT)
discovery = importlib.util.module_from_spec(spec)
# Do not create bytecode inside the installable skill resource tree.
exec(compile(SCRIPT.read_bytes(), str(SCRIPT), "exec"), discovery.__dict__)


def notebook(ref, score=None, **extra):
    result = {"scriptUrl": f"/code/{ref}", "title": ref, **extra}
    if score is not None:
        result["bestPublicScore"] = score
    return result


class FakePages:
    def __init__(self, pages, is_max=True, leaderboard=None):
        self.pages = pages
        self.requests = []
        self.is_max = is_max
        self.leaderboard_payload = leaderboard or {"publicLeaderboard": []}

    def competition(self, slug):
        return {"id": 123, "competitionName": slug, "title": "Example",
                "evaluationAlgorithm": {"name": "Example metric", "isMax": self.is_max}}

    def notebooks(self, request):
        self.requests.append(request)
        return self.pages[len(self.requests) - 1]

    def leaderboard(self, competition_id):
        return self.leaderboard_payload


class KaggleOpenSota(unittest.TestCase):
    def test_rank_uses_public_snapshot_time_and_excludes_unranked_teams(self):
        payload = {"publicLeaderboard": [
            {"teamId": 1, "rank": 1, "displayScore": "0.700"},
            {"teamId": 2, "rank": 2, "displayScore": "0.636"},
            {"teamId": 3, "rank": 3, "displayScore": "0.636"},
            {"teamId": 4, "rank": 4, "displayScore": "0.500"},
            {"teamId": 5, "displayScore": "0.999"},
        ]}
        pages = [{"kernels": [notebook("alice/best", 0.636)]}]
        with tempfile.TemporaryDirectory() as temporary:
            report = discovery.discover(FakePages(pages, leaderboard=payload), "example", "auto", 1, 50, 1, Path(temporary))
            self.assertEqual(report["direction_label"], "越高越好")
            self.assertEqual(report["leaderboard"]["ranked_teams"], 4)
            self.assertEqual(report["leaderboard"]["excluded_unranked_rows"], 1)
            position = report["candidates"][0]["leaderboard_position"]
            self.assertEqual(position["as_of"], report["leaderboard"]["retrieved_at"])
            self.assertEqual(position["kind"], "score_estimate")
            self.assertEqual(position["new_entry_rank_range"], {"best": 2, "worst": 4})
            self.assertEqual(position["existing_same_score_rank_range"], {"first": 2, "last": 3})
            self.assertTrue((Path(temporary) / "leaderboard.json").is_file())

    def test_lower_rank_projection_and_incomplete_snapshot(self):
        payload = {"publicLeaderboard": [{"teamId": i, "rank": i, "displayScore": score}
            for i, score in enumerate(["0.1", "0.2", "0.2", "0.9"], 1)]}
        snapshot, rows = discovery.leaderboard_snapshot(payload, "example", "2026-10-24T02:00:00+08:00")
        position = discovery.score_position(0.2, "lower", snapshot, rows)
        self.assertEqual(position["strictly_better_teams"], 1)
        self.assertEqual(position["new_entry_rank_range"], {"best": 2, "worst": 4})
        payload["publicLeaderboard"].pop(1)
        snapshot, rows = discovery.leaderboard_snapshot(payload, "example", "2026-10-24T02:00:00+08:00")
        self.assertEqual(snapshot["status"], "incomplete")
        self.assertIsNone(discovery.score_position(0.2, "lower", snapshot, rows))

    def test_unavailable_leaderboard_retains_scores_without_inventing_rank(self):
        class MissingLeaderboard(FakePages):
            def leaderboard(self, competition_id):
                raise OSError("Leaderboard unavailable")

        with tempfile.TemporaryDirectory() as temporary:
            client = MissingLeaderboard([{"kernels": [notebook("alice/a", 0.636)]}])
            report = discovery.discover(client, "example", "auto", 1, 50, 1, Path(temporary))
            self.assertEqual(report["candidates"][0]["public_score"], 0.636)
            self.assertIsNone(report["candidates"][0]["leaderboard_position"])
            self.assertEqual(report["leaderboard"]["status"], "unavailable")

    def test_inputs_and_unknown_direction(self):
        self.assertEqual(discovery.competition_slug("https://www.kaggle.com/competitions/example/leaderboard?tab=public"), "example")
        self.assertEqual(discovery.competition_slug("https://kaggle.com/c/example/code"), "example")
        for invalid in ("https://evil.test/competitions/example", "https://kaggle.com.evil.test/competitions/example", "../example",
                        "https://www.kaggle.com/competitions/example/leaderboard?tab=private"):
            with self.assertRaises(ValueError):
                discovery.competition_slug(invalid)
        with self.assertRaises(ValueError):
            discovery.direction_for({}, "auto")
        self.assertEqual(discovery.direction_for({}, "lower"), ("lower", "explicit"))

    def test_paginated_scores_pins_zero_and_best_version_provenance(self):
        pinned = notebook("alice/starter", 0.322, totalVotes=999)
        pages = [
            {"totalCount": 0, "kernels": [notebook("bob/best", 0.636, scriptVersionId=999),
                notebook("carol/second", 0.628)], "pinnedKernels": [pinned]},
            {"kernels": [notebook("dave/zero", 0),
                notebook("eve/no-score", title="LB 0.999", totalVotes=2000)], "pinnedKernels": [pinned]},
            {"kernels": []},
        ]
        client = FakePages(pages)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            report = discovery.discover(client, "example", "auto", 10, 2, 4, output)
            self.assertEqual([r["public_score"] for r in report["candidates"]], [0.636, 0.628, 0.322, 0])
            self.assertEqual(report["coverage"]["unique_notebooks"], 5)
            self.assertEqual(report["coverage"]["unscored_notebooks"], 1)
            self.assertEqual(report["coverage"]["stop_reason"], "end_of_results")
            self.assertEqual(report["candidates"][0]["current_version_id"], 999)
            self.assertIsNone(report["candidates"][0]["best_score_version_id"])
            self.assertNotIn("scriptVersionId", report["candidates"][0]["evidence_url"])
            self.assertEqual([r["kernelFilterCriteria"]["listRequest"]["page"] for r in client.requests], [1, 2, 3])
            snapshot = json.loads((output / "page-001.json").read_text())
            self.assertEqual(snapshot["response"]["totalCount"], 0)
            self.assertEqual(report["raw_files"][1]["sha256"], discovery.hashlib.sha256((output / "page-001.json").read_bytes()).hexdigest())

    def test_lower_scores_and_bounded_coverage(self):
        page = {"kernels": [notebook("alice/a", 8), notebook("bob/b", 2)]}
        with tempfile.TemporaryDirectory() as temporary:
            report = discovery.discover(FakePages([page], is_max=False), "example", "auto", 1, 2, 1, Path(temporary))
            self.assertEqual(report["candidates"][0]["public_score"], 2)
            self.assertEqual(report["coverage"]["stop_reason"], "page_limit")
            client = FakePages([page, page], is_max=False)
            report = discovery.discover(client, "example", "auto", 10, 2, 4, Path(temporary))
            self.assertEqual(report["coverage"]["stop_reason"], "repeated_page")
            self.assertEqual(client.requests[0]["kernelFilterCriteria"]["listRequest"]["sortBy"], "SCORE_ASCENDING")

    def test_installed_helper_is_self_contained(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "runtime skills"
            subprocess.run([sys.executable, str(ROOT / "scripts/skills.py"), "install", "--target", str(target)],
                           check=True, capture_output=True, text=True)
            helper = target / "rsi-kaggle-open-sota/scripts/discover.py"
            result = subprocess.run([sys.executable, str(helper), "--help"], cwd=temporary, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--output-dir", result.stdout)


if __name__ == "__main__":
    unittest.main()
