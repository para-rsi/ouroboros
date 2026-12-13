"""Offline test cases for the read-only experiments endpoints."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from board.config import BoardConfig
from board.experiments import ExperimentIndex, curves
from board.experiment_records import jobs


class Experiments(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root/"rsi-competition-test/gen2-test"
        self.private = self.root/"state/gen2-test"
        self.cfg = BoardConfig(roots=[str(self.root)], gen2_roots=[str(self.root)],
                               gen2_state_dir=self.root/"state", darvin_runs_dirs=[],
                               launcher_jobs_path=self.root/"jobs.json", bench_ledger_path=None,
                               egguo_registry_path=self.root/"registry.json", gen1_archive_path=None)
        self.key = {"line":["kaggle"],"target":["old"],"run_id":["gen2-test"]}
        self.index = ExperimentIndex()
        fake = patch("board.experiments.jobs",return_value=[])
        fake.start()
        self.addCleanup(fake.stop)
        self.write(self.folder/"RUN_MANIFEST.json", dict(run_id="gen2-test", competition="old",
                                                      created_at=1, task="kaggle"))
        self.write(self.root/"registry.json",dict(competitions={"old":{},"empty":{}}))
        self.write(self.private/"RUN.json",dict(run_id="gen2-test", run_path=str(self.folder),
                                              phase="sealed",direction=-1,t0={"dev_score":0}))
        self.write(self.private/"host/eval/e1.json",dict(id="e1",state="scored",metric="loss",fold="v1",
                   dev_score=-1,queued_at=5,started_at=8,finished_at=9,note="secret",account="secret"))

    @staticmethod
    def write(path, data):
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(data))

    def query(self, key=None):
        return self.index.query(self.cfg, key is not None, key or {})

    def test_bound_detail_redacted_and_refresh(self):
        work = self.folder/"work"
        self.write(work/"runs/base/dev/score.json",dict(version="v1",ok=True,loss=0,baseline_loss=0,
                   predictions=["secret"],reference="/mnt/secret"))
        self.write(work/"runs/base/result.json",dict(id="e1",dev_score=99))
        self.write(work/"receipts/stale.json",dict(id="foreign",state="scored",dev_score=100))
        self.write(self.private/"host/PUBLIC_LB.json",{"e1":{"public_lb_verified":
                   {"observed_at":10,"score":0,"account":"secret"}}})
        code,d = self.query(self.key)
        self.assertEqual(code,200)
        self.assertNotIn("secret", json.dumps(d))
        scored = {a["stage"]:a for a in d["events"] if a.get("score") is not None}
        self.assertEqual([scored[k]["score"] for k in ("dev","acceptance","platform")],[0,-1,0])
        self.assertEqual(scored["acceptance"]["candidate"],"base")
        self.assertEqual(scored["acceptance"]["resources"]["wait_s"],3)
        self.assertEqual(scored["acceptance"]["delta"],1)
        self.assertNotIn("gain",scored["dev"])
        self.assertEqual(len(set(a["series"] for a in scored.values())),3)
        (work/"runs/base/dev/score.json").write_text("{")
        _,new = self.query(self.key)
        self.assertTrue(new["warnings"])
        self.assertFalse(any(e["stage"]=="dev" and e.get("score") is not None for e in new["events"]))

    def test_isolation_and_denied(self):
        for key in ({"target":["other"]},{"line":["darvin"]},{"run_id":["other"]}):
            self.assertEqual(self.query({**self.key,**key})[0],404)
        for key in ({"run_id":["../../etc/passwd"]},{"path":["/tmp"]},{"target":["a","b"]}):
            self.assertEqual(self.query({**self.key,**key})[0],400)
        path = self.folder/"work/runs/linked"
        path.parent.mkdir(parents=True)
        path.symlink_to(self.private, target_is_directory=True)
        self.assertNotIn("linked",json.dumps(self.query(self.key)))
        with patch("board.experiments.os.access",return_value=False):
            self.index.expires=0
            self.assertIn("无权",str(self.query()[1]["warnings"]))

    def test_index_cache_and_fallback(self):
        with patch("board.experiments.experiment_darvin.index",side_effect=OSError("secret")):
            _,d=self.query()
            self.assertEqual(len(d["targets"]),2)
            self.assertNotIn("secret",str(d))
            self.assertTrue(d["warnings"])
        with patch("board.experiments._index",side_effect=RuntimeError):
            self.assertEqual(self.index.query(self.cfg,False,{"offset":["1"]})[1]["items"],[])
        self.assertEqual(self.index.query(self.cfg,False,{"limit":["501"]})[0],400)
        self.index.expires=0
        with patch("board.experiments._index", side_effect=OSError("secret")):
            _,cached=self.query()
            self.assertEqual(d["items"],cached["items"])
            self.assertIn("上次快照",str(cached["warnings"]))

    def test_mixed_scales_attempts_ties(self):
        events=[dict(stage="dev",status="completed",score=value,metric="loss",direction="min",
                     version=version,baseline=0,at=i+1,attempt="first")
                for i,(value,version) in enumerate([(0,"a"),(-1,"a"),(-1,"a"),(9,"b")])]
        curves(events)
        self.assertEqual([e.get("gain") for e in events],[None,1,None,None])
        self.assertEqual([e["best"] for e in events],[0,-1,-1,9])

    def test_gain_uses_stronger_of_baseline_and_candidate_best(self):
        for direction, sign in (("max", 1), ("min", -1)):
            with self.subTest(direction=direction):
                events = [dict(stage="acceptance", status="completed", metric="score",
                               version="v1", direction=direction, baseline=0, at=i+1, score=sign*x)
                          for i, x in enumerate((-4, -1, 0, 2, 2, 1, 5))]
                curves(events)
                self.assertEqual([e.get("gain") for e in events], [None, None, None, 2, None, None, 3])
                self.assertEqual([e["best"]*sign for e in events], [-4, -1, 0, 2, 2, 2, 5])
                self.assertEqual([e["delta"] for e in events], [-4, -1, 0, 2, 2, 1, 5])

    def test_no_reference_or_timestamp(self):
        events = [dict(stage="dev", status="completed", direction="max", metric="score",
                       version="v1", at=at, score=value)
                  for at, value in ((1, -3), (2, -2), (3, None), (None, 4))]
        curves(events)
        self.assertTrue(all("delta" not in e for e in events))
        self.assertEqual([e.get("gain") for e in events], [None, 1, None, None])
        self.assertEqual([e.get("best") for e in events], [-3, -2, None, None])

    def test_gain_isolated_by_scale_and_attempt(self):
        first = dict(stage="dev", metric="score", status="completed", version="v1",
                     direction="max", baseline=-4, attempt="a", at=1, score=9)
        for change in (dict(stage="acceptance"), dict(version="v2"), dict(direction="min"),
                       dict(baseline=-5), dict(attempt="b"), dict(attempt=None), dict(scale_id="new")):
            with self.subTest(change=change):
                second = dict(first, at=2, score=-2, **change)
                events = [first.copy(), second]
                curves(events)
                self.assertNotEqual(events[0]["series"], second["series"])
                self.assertEqual(second["best"], -2)
                self.assertEqual(second.get("gain"), None if second["direction"]=="min"
                                 else -2-second["baseline"])

    def test_job_resume_and_bad_binding(self):
        steps=[dict(id="part",attempt="1",last_status="failed",as_of=1),
               dict(id="part",attempt="2",last_status="waiting_gpu",as_of=2,
                    receipt="resume/status.json",name="new")]
        spec=[dict(root="local",run_id="project",target="old",steps=steps)]
        def lookup():
            return next(jobs(spec,set(),self.root))
        (self.root/"local").mkdir()
        self.assertEqual(lookup()["status"],"waiting_gpu")
        path=self.root/"local/resume/status.json"
        self.write(path,dict(name="unrelated",ended=4,exit=0,docker_exit=0))
        self.assertEqual(lookup()["status"],"unknown")
        self.write(path,dict(name="new",started=3,ended=4,exit=0,docker_exit=0))
        self.assertEqual([e["status"] for e in lookup()["_events"]],["failed","waiting_gpu","completed"])

    def test_attempt_history_excludes_other_run(self):
        ledger = self.folder/"trajectory/eval-ledger.jsonl"
        ledger.parent.mkdir()
        rows = [dict(id="e1",state="error",attempt_id="first",queued_at=2,finished_at=3),
                dict(id="e1",state="queued",attempt_id="second",queued_at=5),
                dict(id="other",state="scored",run_id="gen2-foreign",dev_score=500)]
        ledger.write_text("".join(json.dumps(r)+"\n" for r in rows))
        events=self.query(self.key)[1]["events"]
        self.assertEqual([(e["attempt"],e["status"]) for e in events if e["stage"]=="acceptance"],
                         [("first","failed"),("second","completed")])

    def test_missing_cost_and_attempts(self):
        self.write(self.root/"jobs.json",dict(jobs=[dict(line="kaggle",target_id="kaggle:old",
                   attempt_id=i,run_id="gen2-test",created_at=1) for i in ("a1","a2")]))
        d=self.query(self.key)[1]
        self.assertIsNone(d["resources"]["tokens"])
        self.assertIsNone(d["resources"]["cost_usd"])
        self.assertEqual([e["attempt"] for e in d["events"] if e.get("attempt")],["a1","a2"])
        self.assertTrue(all(not e.get("attempt") for e in d["events"] if e.get("eval_id")))
