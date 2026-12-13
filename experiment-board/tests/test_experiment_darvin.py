import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

from board import experiment_darvin as e


class Projection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = SimpleNamespace(darvin_runs_dirs=[self.root])
        self.run_dir = self.root / "darvin-word329-token-secret"
        self.write("BOARD_SUMMARY.json", {"phase":"waiting_gpu", "direction":-1,
                   "eval_queue":{"waiting_gpu":2, "error":1}, "notes":"secret"})
        self.eid = "e-" + "1"*64

    def write(self, name, data):
        f = self.run_dir / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(data))

    def get(self):
        row, = (x for x in e.index(self.cfg) if x.get("run_id"))
        result = e.detail(self.cfg, row["target"], row["run_id"])
        self.assertNotIn("secret", json.dumps(result))
        return result

    def test_wait_fail_new_receipt_zero_min(self):
        d = self.get()
        self.assertEqual(d["run"]["status"], "waiting_gpu")
        self.assertEqual({x["status"] for x in d["events"]}, {"failed","waiting_gpu"})
        self.write("eval_receipts/" + self.eid + ".json",
                   {"case_mean_score":0, "cases_total":18, "dataset":"word-329-dev-18",
                    "cases":["secret"], "delivery_ready":False, "batch_elapsed_s":4})
        self.write("FINAL_SELECTION_RECEIPT.json", {"t0_dev_score":1,"refs":[self.eid]})
        self.write("COST_SUMMARY.json", {"input_tokens":20,"output_tokens":10,"usd_spent":0})
        d = self.get()
        x, = (x for x in d["events"] if x["stage"] == "dev")
        self.assertEqual((x["direction"], x["score"], x["baseline"]), ("min",0,1))
        self.assertEqual(x["resources"], {"elapsed_s":4})
        self.assertEqual(d["resources"]["tokens"],30)
        self.assertEqual(d["resources"]["cost_usd"],0)
        self.assertIsNone(d["resources"]["elapsed_s"])

    def test_no_cross_target_no_symlink(self):
        self.write("private.json", {"case_mean_score":1})
        path = self.run_dir / "eval_receipts"
        path.mkdir()
        (path / (self.eid+".json")).symlink_to(self.run_dir / "private.json")
        row = self.get()["run"]
        with self.assertRaises(KeyError):
            e.detail(self.cfg,"darvin:ppt322",row["run_id"])
        with self.assertRaises(KeyError):
            e.detail(self.cfg,row["target"],"../../private")
        self.assertFalse(any(x.get("score") is not None for x in self.get()["events"]))

    def test_paused_manual_and_platform(self):
        self.write("LIVE_STATUS.json",{"phase":"paused","public_lb_verified":{"score":0,"account":"secret"}})
        self.write("eval_receipts/"+self.eid+".json",{"host_scorer_enabled":False,"case_mean_score":0})
        d = self.get()
        self.assertEqual(d["run"]["status"],"paused")
        self.assertEqual([x["stage"] for x in d["events"] if x.get("score")==0],["platform"])

    def test_old_missing(self):
        self.run_dir = self.root / "20261201-face255-sample/launch/run"
        self.write("STATE.json",{"status":"completed"})
        self.write("evaluations/secret/REQUEST.json", {"secret":"secret"})
        r, = (r for r in e.index(self.cfg) if r["target"]=="darvin:face255")
        d = e.detail(self.cfg,r["target"],r["run_id"])
        self.assertEqual(d["events"][0]["status"],"missing")
        self.assertNotIn("secret",json.dumps(d))

    def test_denied(self):
        self.write("eval_receipts/"+self.eid+".json",{"case_mean_score":1})
        original = e.os.open
        def denied(path, flags, *args, **kw):
            if self.eid in str(path):
                raise PermissionError
            return original(path, flags, *args, **kw)
        with patch.object(e.os, "open", denied):
            rows = self.get()["events"]
        assert any(x["status"]=="denied" for x in rows)
        assert all(x.get("score") is None for x in rows)

    def test_wrong_ruler(self):
        self.write("FINAL_SELECTION_RECEIPT.json", {"t0_dev_score":0.4})
        self.write("eval_receipts/"+self.eid+".json",
                   {"case_mean_score":0.8,"dataset":"word-docx-dev-7","cases_total":7})
        x, = (x for x in self.get()["events"] if x["stage"]=="dev")
        self.assertEqual(x["score"],0.8)
        self.assertIsNone(x["version"])
        self.assertIsNone(x["baseline"])

    def test_stale(self):
        self.write("LIVE_STATUS.json",{"phase":"research","updated_at":1000})
        self.assertEqual(self.get()["run"]["status"],"unknown")


if __name__ == "__main__":
    unittest.main()
