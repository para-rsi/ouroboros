import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

from board import experiment_darvin as e
from board import experiments as exp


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

    def test_no_hardcoded_dataset_whitelist_and_legacy_compat(self):
        self.assertFalse(hasattr(e, "SETS"))
        # Word-329 v2 (18 cases)
        self.write("FINAL_SELECTION_RECEIPT.json", {"t0_dev_score": 0.45})
        self.write("eval_receipts/" + self.eid + ".json",
                   {"case_mean_score": 0.61, "cases_total": 18, "dataset": "word-329-dev-18"})
        dev_w329, = (x for x in self.get()["events"] if x["stage"] == "dev")
        self.assertEqual(dev_w329["version"], "word-329-dev-18")
        self.assertEqual(dev_w329["baseline"], 0.45)

        # Word delivery (7 cases)
        wd = self.root / "darvin-word-delivery-gen2-20261208-040000-r4champ"
        (wd / "eval_receipts").mkdir(parents=True)
        (wd / "BOARD_SUMMARY.json").write_text(json.dumps({"run_id": wd.name, "phase": "sealed", "direction": 1}))
        (wd / "FINAL_SELECTION_RECEIPT.json").write_text(json.dumps({"t0_dev_score": 0.5}))
        (wd / "eval_receipts" / (self.eid + ".json")).write_text(json.dumps(
            {"case_mean_score": 0.7, "cases_total": 7, "dataset": "word-docx-dev-7"}))
        row_wd, = (r for r in e.index(self.cfg) if r["target"] == "darvin:word_delivery" and r.get("run_id"))
        dev_wd, = (x for x in e.detail(self.cfg, row_wd["target"], row_wd["run_id"])["events"] if x["stage"] == "dev")
        self.assertEqual((dev_wd["version"], dev_wd["baseline"]), ("word-docx-dev-7", 0.5))

        # PPT protocol compatibility (6, 8, and arbitrary new count 12)
        ppt = self.root / "darvin-ppt322-gen2-v011-20261207-r1"
        (ppt / "eval_receipts").mkdir(parents=True)
        (ppt / "BOARD_SUMMARY.json").write_text(json.dumps({"run_id": ppt.name, "phase": "sealed", "direction": 1}))
        (ppt / "FINAL_SELECTION_RECEIPT.json").write_text(json.dumps({"t0_dev_score": 0.3}))
        for idx, count in enumerate((6, 8, 12), 1):
            eid = f"e-{idx:064x}"
            (ppt / "eval_receipts" / (eid + ".json")).write_text(json.dumps(
                {"case_mean_score": 0.5 + idx * 0.05, "cases_total": count, "protocol": "darvin_ppt_v5_gsb"}))
        row_ppt, = (r for r in e.index(self.cfg) if r["target"] == "darvin:ppt322" and r.get("run_id"))
        ppt_devs = [x for x in e.detail(self.cfg, row_ppt["target"], row_ppt["run_id"])["events"] if x["stage"] == "dev"]
        self.assertEqual({x["version"] for x in ppt_devs}, {"PPT-v5-6", "PPT-v5-8", "PPT-v5-12"})
        self.assertTrue(all(x["baseline"] == 0.3 for x in ppt_devs))

        # Legacy embodied and legacy PPT receipts
        legacy_cases = [
            ("20261201-action314-sota68-r01", "darvin:action314", "dev_stream_macro_f1",
             {"cases": 235, "dataset": "action314-sota68-dev", "protocol": "stream_peak_macro_f1"},
             "action314-sota68-dev:n235"),
            ("20261130-action314-ab-r01", "darvin:action314", "dev_stream_macro_f1",
             {"cases": 120, "dataset": "action314-ab-tune120", "protocol": "stream_peak_macro_f1"},
             "action314-ab-tune120"),
            ("20261201-face255-v2-r01", "darvin:face255", "dev_face_v2_known_f1",
             {"cases": 437, "dataset": "face255-v2-dev", "protocol": "face_v2_5phase_known_f1"},
             "face255-v2-dev:n437"),
            ("20261202-asr277-sota35-r02", "darvin:asr277", "dev_asr_known238_score",
             {"cases": 554, "dataset": "asr277-sota35-dev", "protocol": "asr_8lang_mean_standard"},
             "asr277-sota35-dev:n554"),
            ("20261201-obstacle270-sota4-r01", "darvin:obstacle270", "dev_obstacle_f1_1m",
             {"cases": 46, "dataset": "obstacle270-sota4-dev", "protocol": "obstacle_f1_at_1m"},
             "obstacle270-sota4-dev:n46"),
            ("20261202-vop294-sota51-r02", "darvin:vop294", "dev_vop_macro_f1",
             {"cases": 107, "dataset": "vop294-sota51-dev", "protocol": "vop_macro_f1_iou70"},
             "vop294-sota51-dev:n107"),
            ("20261204-ppt322-r21-r03", "darvin:ppt322", "case_mean_score",
             {"cases_total": 8, "protocol": "darvin_ppt_v5_gsb"},
             "PPT-v5-8"),
        ]
        for folder_name, target, metric, res, expected_ver in legacy_cases:
            run_p = self.root / folder_name / "launch/run"
            (run_p / "evaluations/ev1").mkdir(parents=True)
            (run_p / "STATE.json").write_text(json.dumps({"status": "completed"}))
            (run_p / "evaluations/ev1/RECEIPT.json").write_text(json.dumps(
                {"valid": True, "value": 0.77, "metric": metric, "mode": "max", "results": res}))
            matches = [r for r in e.index(self.cfg) if r["target"] == target and r.get("kind") == "archive"]
            found = []
            for m in matches:
                for ev in e.detail(self.cfg, m["target"], m["run_id"])["events"]:
                    if ev["stage"] == "dev" and ev.get("version") == expected_ver:
                        found.append(ev)
            self.assertEqual(len(found), 1, f"expected {expected_ver} for {folder_name}")
            self.assertEqual(found[0]["score"], 0.77)

    def test_word329_v3_auto_recognized_with_baseline(self):
        self.write("BOARD_SUMMARY.json", {"phase": "sealed", "direction": 1})
        self.write("FINAL_SELECTION_RECEIPT.json", {"t0_dev_score": 0.58, "refs": [self.eid]})
        self.write("eval_receipts/" + self.eid + ".json", {
            "schema": "word-docx-public-eval-receipt-v2",
            "is_online_score": False,
            "dataset": "word-329-dev-24",
            "ruler_id": "word-329-v3",
            "semantic_ruler_id": "word-329-v3",
            "metric": "case_mean_score",
            "case_mean_score": 0.72,
            "cases_total": 24,
            "delivery_ready": True,
            "recorded_at_utc": "2026-12-14T10:00:00Z",
        })
        eid2 = "e-" + "2" * 64
        self.write("eval_receipts/" + eid2 + ".json", {
            "semantic_ruler_id": "word-329-v3",
            "case_mean_score": 0.66,
            "cases_total": 24,
            "recorded_at_utc": "2026-12-14T10:05:00Z",
        })
        d = self.get()
        devs = {x["eval_id"]: x for x in d["events"] if x["stage"] == "dev"}
        ev1, ev2 = devs[self.eid], devs[eid2]
        self.assertEqual(ev1["version"], "word-329-v3:word-329-dev-24")
        self.assertEqual((ev1["score"], ev1["baseline"], ev1["n"]), (0.72, 0.58, 24))
        self.assertEqual(ev2["version"], "word-329-v3:n24")
        self.assertEqual((ev2["score"], ev2["baseline"], ev2["n"]), (0.66, 0.58, 24))
        self.assertFalse(any("不一致" in w or "不合规" in w for w in d["warnings"]))
        exp.curves(d["events"])
        self.assertIsNotNone(ev1.get("series"))
        self.assertAlmostEqual(ev1["delta"], 0.14)

    def test_future_rulers_and_new_boards_zero_code_change(self):
        # Future ruler on existing word_329 board
        self.write("BOARD_SUMMARY.json", {"phase": "sealed", "direction": 1})
        self.write("FINAL_SELECTION_RECEIPT.json", {"t0_dev_score": 0.62})
        self.write("eval_receipts/" + self.eid + ".json", {
            "ruler_id": "word-329-v4",
            "dataset": "word-329-dev-32",
            "cases_total": 32,
            "case_mean_score": 0.79,
        })
        ev_w4, = (x for x in self.get()["events"] if x["stage"] == "dev")
        self.assertEqual(ev_w4["version"], "word-329-v4:word-329-dev-32")
        self.assertEqual(ev_w4["baseline"], 0.62)

        # Future brand-new board via RUN_MANIFEST task
        ex1 = self.root / "darvin-excel-350-gen2-20261220-120000-abcd"
        (ex1 / "eval_receipts").mkdir(parents=True)
        (ex1 / "RUN_MANIFEST.json").write_text(json.dumps({"run_id": ex1.name, "task": "excel-350"}))
        (ex1 / "BOARD_SUMMARY.json").write_text(json.dumps({"run_id": ex1.name, "phase": "sealed", "direction": 1}))
        (ex1 / "FINAL_SELECTION_RECEIPT.json").write_text(json.dumps({"t0_dev_score": 0.55}))
        (ex1 / "eval_receipts" / (self.eid + ".json")).write_text(json.dumps({
            "dataset": "excel-350-dev-30",
            "cases_total": 30,
            "case_mean_score": 0.81,
        }))
        row_ex1, = (r for r in e.index(self.cfg) if r["target"] == "darvin:excel_350")
        ev_ex1, = (x for x in e.detail(self.cfg, row_ex1["target"], row_ex1["run_id"])["events"] if x["stage"] == "dev")
        self.assertEqual((ev_ex1["version"], ev_ex1["score"], ev_ex1["baseline"]), ("excel-350-dev-30", 0.81, 0.55))

        # Future brand-new board discovered from run dir name without RUN_MANIFEST
        ex2 = self.root / "darvin-slides401-gen2-20261221-120000-ef01"
        (ex2 / "eval_receipts").mkdir(parents=True)
        (ex2 / "BOARD_SUMMARY.json").write_text(json.dumps({"run_id": ex2.name, "phase": "sealed", "direction": 1}))
        (ex2 / "FINAL_SELECTION_RECEIPT.json").write_text(json.dumps({"t0_dev_score": 0.40}))
        (ex2 / "eval_receipts" / (self.eid + ".json")).write_text(json.dumps({
            "ruler_id": "slides-401-v1",
            "dataset": "slides-401-dev-20",
            "cases_total": 20,
            "case_mean_score": 0.68,
        }))
        row_ex2, = (r for r in e.index(self.cfg) if r["target"] == "darvin:slides401")
        ev_ex2, = (x for x in e.detail(self.cfg, row_ex2["target"], row_ex2["run_id"])["events"] if x["stage"] == "dev")
        self.assertEqual(ev_ex2["version"], "slides-401-v1:slides-401-dev-20")
        self.assertEqual(ev_ex2["baseline"], 0.40)

    def test_different_rulers_and_sample_counts_never_mix(self):
        self.write("BOARD_SUMMARY.json", {"phase": "sealed", "direction": 1})
        self.write("FINAL_SELECTION_RECEIPT.json", {"t0_dev_score": 0.5})
        variants = [
            {"dataset": "word-329-dev-18", "cases_total": 18, "case_mean_score": 0.60},
            {"dataset": "word-329-dev-18", "cases_total": 24, "case_mean_score": 0.61},
            {"dataset": "word-329-dev-24", "cases_total": 24, "case_mean_score": 0.62},
            {"ruler_id": "word-329-v3", "dataset": "word-329-dev-24", "cases_total": 24, "case_mean_score": 0.63},
            {"ruler_id": "word-329-v3", "dataset": "word-329-dev-24", "cases_total": 18, "case_mean_score": 0.64},
            {"ruler_id": "word-329-v3", "cases_total": 18, "case_mean_score": 0.65},
            {"ruler_id": "word-329-v3", "cases_total": 24, "case_mean_score": 0.66},
        ]
        for i, payload in enumerate(variants, 1):
            payload = dict(payload, recorded_at_utc=f"2026-12-14T10:0{i}:00Z")
            self.write(f"eval_receipts/e-{i:064x}.json", payload)
        d = self.get()
        exp.curves(d["events"])
        devs = [x for x in d["events"] if x["stage"] == "dev"]
        self.assertEqual(len(devs), len(variants))
        versions = [x["version"] for x in devs]
        series = [x.get("series") for x in devs]
        self.assertTrue(all(versions))
        self.assertTrue(all(series))
        self.assertEqual(len(set(versions)), len(variants), f"versions collided: {versions}")
        self.assertEqual(len(set(series)), len(variants), f"series collided: {series}")

    def test_malformed_identifiers_and_cross_pack_mismatches_rejected(self):
        self.write("BOARD_SUMMARY.json", {"phase": "sealed", "direction": 1})
        self.write("FINAL_SELECTION_RECEIPT.json", {"t0_dev_score": 0.5})
        bad_payloads = [
            {"dataset": "../etc/passwd", "cases_total": 18, "case_mean_score": 0.7},
            {"dataset": "word-329/../secret", "cases_total": 18, "case_mean_score": 0.7},
            {"dataset": "word..329", "cases_total": 18, "case_mean_score": 0.7},
            {"dataset": "word-329-dev-24\nINJECT", "cases_total": 24, "case_mean_score": 0.7},
            {"dataset": "word-329-dev-24\x00", "cases_total": 24, "case_mean_score": 0.7},
            {"dataset": "word 329 dev 24", "cases_total": 24, "case_mean_score": 0.7},
            {"dataset": "a" * 81, "cases_total": 24, "case_mean_score": 0.7},
            {"ruler_id": "../evil", "dataset": "word-329-dev-24", "cases_total": 24, "case_mean_score": 0.7},
            {"semantic_ruler_id": "word-329-v3\n", "dataset": "word-329-dev-24", "cases_total": 24, "case_mean_score": 0.7},
            # Cross-pack / cross-protocol mismatches on darvin:word_329
            {"protocol": "darvin_ppt_v5_gsb", "cases_total": 8, "case_mean_score": 0.7},
            {"dataset": "ppt322-dev-8", "cases_total": 8, "case_mean_score": 0.7},
            {"dataset": "word-docx-dev-7", "cases_total": 7, "case_mean_score": 0.7},
            {"dataset": "excel-350-dev-30", "cases_total": 30, "case_mean_score": 0.7},
            {"dataset": "word-329-dev-24", "pack": "ppt322", "cases_total": 24, "case_mean_score": 0.7},
        ]
        for i, payload in enumerate(bad_payloads, 1):
            self.write(f"eval_receipts/e-{i:064x}.json", payload)
        # Boundary: 80-char valid token is accepted
        ok_eid = f"e-{99:064x}"
        self.write(f"eval_receipts/{ok_eid}.json", {
            "dataset": "word-329-" + "a" * 71, "cases_total": 24, "case_mean_score": 0.75,
        })
        # Guardrails: is_online_score=True and valid=False clear dev score
        online_eid = f"e-{100:064x}"
        invalid_eid = f"e-{101:064x}"
        self.write(f"eval_receipts/{online_eid}.json", {
            "ruler_id": "word-329-v3", "dataset": "word-329-dev-24", "cases_total": 24,
            "case_mean_score": 0.99, "is_online_score": True,
        })
        self.write(f"eval_receipts/{invalid_eid}.json", {
            "ruler_id": "word-329-v3", "dataset": "word-329-dev-24", "cases_total": 24,
            "case_mean_score": 0.98, "valid": False,
        })
        d = self.get()
        devs = {x["eval_id"]: x for x in d["events"] if x["stage"] == "dev"}
        for i in range(1, len(bad_payloads) + 1):
            ev = devs[f"e-{i:064x}"]
            self.assertIsNone(ev["version"], f"bad payload #{i} unexpectedly accepted: {bad_payloads[i-1]}")
            self.assertIsNone(ev["baseline"])
        self.assertEqual(devs[ok_eid]["version"], "word-329-" + "a" * 71 + ":n24")
        self.assertEqual(devs[ok_eid]["baseline"], 0.5)
        self.assertIsNone(devs[online_eid]["score"])
        self.assertEqual(devs[online_eid]["status"], "missing")
        self.assertIsNone(devs[invalid_eid]["score"])
        self.assertEqual(devs[invalid_eid]["status"], "missing")
        self.assertTrue(any("不一致" in w for w in d["warnings"]))
        self.assertTrue(any("不合规" in w for w in d["warnings"]))

        # Reverse direction: Word receipt under PPT target rejected
        ppt = self.root / "darvin-ppt322-gen2-v011-20261207-r1"
        (ppt / "eval_receipts").mkdir(parents=True)
        (ppt / "BOARD_SUMMARY.json").write_text(json.dumps({"run_id": ppt.name, "phase": "sealed", "direction": 1}))
        (ppt / "FINAL_SELECTION_RECEIPT.json").write_text(json.dumps({"t0_dev_score": 0.4}))
        (ppt / "eval_receipts" / (self.eid + ".json")).write_text(json.dumps({
            "schema": "word-docx-public-eval-receipt-v2",
            "ruler_id": "word-329-v3",
            "dataset": "word-329-dev-24",
            "cases_total": 24,
            "case_mean_score": 0.88,
        }))
        row_ppt, = (r for r in e.index(self.cfg) if r["target"] == "darvin:ppt322" and r.get("run_id"))
        ppt_detail = e.detail(self.cfg, row_ppt["target"], row_ppt["run_id"])
        ppt_ev, = (x for x in ppt_detail["events"] if x["stage"] == "dev")
        self.assertIsNone(ppt_ev["version"])
        self.assertIsNone(ppt_ev["baseline"])
        self.assertTrue(any("不一致" in w for w in ppt_detail["warnings"]))

        # Legacy cross-pack mismatch: action314 dataset under face255 archive rejected
        face_run = self.root / "20261201-face255-mismatch-r01/launch/run"
        (face_run / "evaluations/ev1").mkdir(parents=True)
        (face_run / "STATE.json").write_text(json.dumps({"status": "completed"}))
        (face_run / "evaluations/ev1/RECEIPT.json").write_text(json.dumps({
            "valid": True, "value": 0.75, "metric": "dev_face_v2_known_f1", "mode": "max",
            "results": {"cases": 235, "dataset": "action314-sota68-dev", "protocol": "stream_peak_macro_f1"},
        }))
        row_face, = (r for r in e.index(self.cfg) if r["target"] == "darvin:face255" and r.get("kind") == "archive")
        face_detail = e.detail(self.cfg, row_face["target"], row_face["run_id"])
        face_ev, = (x for x in face_detail["events"] if x["stage"] == "dev")
        self.assertIsNone(face_ev["version"])
        self.assertTrue(any("不一致" in w for w in face_detail["warnings"]))


if __name__ == "__main__":
    unittest.main()
