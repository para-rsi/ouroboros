"""Offline ownership, stale standings and post-seal association tests."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from board import benchmarks as bm
from board.config import BoardConfig
from board.experiments import ExperimentIndex


class Owned(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = BoardConfig(
            roots=[], gen2_roots=[str(self.root)], gen2_state_dir=self.root/"state",
            bench_ledger_path=None, egguo_registry_path=None, darvin_runs_dirs=[],
            launcher_jobs_path=None, benchmark_cache_path=self.root/"cache.json")
        self.folder = self.root/"owned-submission-receipts"
        self.ref = "12345678"
        self.path = self.folder/(self.ref+"_receipt.json")
        self.receipt = dict(competition="demo", account="user", submission_ref=self.ref,
                            status="COMPLETE", source="kaggle.competition_submissions",
                            public_score=0, submitted_at="2026-12-12T01:00:00Z",
                            observed_at="2026-12-12T02:00:00Z", description="model "+"a"*64,
                            file_name="s.zip", total_bytes=30, artifact_sha="a"*64,
                            artifact_kind="independent", entry_sha256="b"*64)
        self.sub = dict(ref=self.ref, status="complete", publicScore="0", submittedBy="user",
                        description=self.receipt["description"], fileName="s.zip",totalBytes=30,
                        date=self.receipt["submitted_at"],privateScore=500)
        self.write(self.path, self.receipt)

    def write(self, path, data):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(data))
        path.chmod(0o600)

    def fetch(self, sub=None, slug="demo", owner="user", direction="max", previous=None):
        def get(opener, req, timeout):
            if "leaderboard/download" in req.full_url:
                raise OSError
            return json.dumps([sub or self.sub]).encode()
        pool = [dict(owner=owner, priority=0, auth_header="unused",exclude_competitions=[])]
        claims = bm._scan_owned(self.cfg.gen2_roots, self.cfg.gen2_state_dir, None)
        with patch.object(bm,"_load_kaggle_auth_header",return_value=None), \
                patch.object(bm,"_load_kaggle_pool_accounts",return_value=pool), \
                patch.object(bm,"_open_bytes_with_retry",side_effect=get):
            return bm.fetch_kaggle_live_standings(slug,direction,owned_refs=claims,previous_confirmed=previous)

    def test_untrusted_files_and_wrong_receipts(self):
        for key,value in [("status","error"),("source","local"),("public_score",4),("public_score",True),
                          ("submission_ref","999999"),("artifact_sha","c"*64),("competition","other")]:
            with self.subTest(key=key):
                self.write(self.path,dict(self.receipt,**{key:value}))
                self.assertIsNone(self.fetch()["pool_public"])
        self.write(self.root/"other/foo_receipt.json", self.receipt)
        self.path.unlink()
        self.assertIsNone(self.fetch()["pool_public"])
        self.assertIsNone(self.fetch(dict(self.sub,description="gen2-confusing"))["pool_public"])

    def test_requires_scoped_live_confirmation(self):
        self.assertIsNone(self.fetch(slug="wrong")["pool_public"])
        self.assertIsNone(self.fetch(owner="wrong")["pool_public"])
        for key,value in [("ref","987654"),("status","pending"),("status","incomplete"),("status",None),
                          ("publicScore",""),("publicScore","nan"),("publicScore","-3"),
                          ("date","2025-01-01T00:00:00Z"),("description","other"),("totalBytes",31),("fileName","other"),
                          ("submittedBy","someone_else")]:
            with self.subTest(key=key):
                self.assertIsNone(self.fetch(dict(self.sub,**{key:value}))["pool_public"])
        rec=self.fetch()
        self.assertEqual(rec["pool_public"],0)
        self.assertNotIn("privateScore",str(rec))
        self.assertNotIn("s.zip",str(rec))

    def test_confirmation_cache_and_independent_submission(self):
        index=ExperimentIndex()
        params={"line":["kaggle"], "target":["demo"],"run_id":["submission-"+self.ref]}
        self.assertEqual(index.query(self.cfg,True,params)[0],404)
        self.write(self.cfg.benchmark_cache_path,dict(standings={"demo":self.fetch()}))
        index.expires=0
        code,detail=index.query(self.cfg,True,params)
        self.assertEqual(code,200)
        self.assertEqual(detail["run"]["kind"],"job")
        self.assertEqual([e.get("score") for e in detail["events"]],[0])
        self.assertNotIn("user",json.dumps(detail))
        self.write(self.path,dict(self.receipt,public_score=23))
        index.expires=0
        self.assertEqual(index.query(self.cfg,True,params)[0],404)

    def test_sealed_identity_and_dedup(self):
        rid="gen2-test"
        eid="e-"+"a"*64
        state=self.cfg.gen2_state_dir/rid
        run=self.root/rid
        self.write(run/"RUN_MANIFEST.json",dict(run_id=rid,competition="demo",task="kaggle",created_at=1))
        self.write(state/"JUDGE.json",dict(kaggle={"competition":"demo"}))
        self.write(state/"RUN.json",dict(run_id=rid,run_path=str(run),direction=1,phase="sealed"))
        seat=dict(sha256="c"*64,entry_sha256="b"*64)
        self.write(state/"host/FINAL_SELECTION_RECEIPT.json",dict(artifact_sha256s={eid:"a"*64}, seats={eid:seat}))
        self.write(state/("host/eval/"+eid+".json"),dict(id=eid,state="scored",identity=seat))
        receipt=dict(self.receipt,run_id=rid,eval_id=eid,directory_sha256="c"*64)
        for field in ["run_id","eval_id","directory_sha256","entry_sha256"]:
            self.write(self.path,dict(receipt,**{field:"d"*64}))
            self.assertIsNone(self.fetch()["pool_public"])
        self.write(self.path,receipt)
        self.write(self.cfg.benchmark_cache_path,dict(standings={"demo":self.fetch()}))
        params={"line":["kaggle"], "target":["demo"],"run_id":[rid]}
        def platforms():
            code,d=ExperimentIndex().query(self.cfg,True,params)
            self.assertEqual(code,200)
            return [x for x in d["events"] if x["stage"]=="platform"]
        self.assertEqual([e["eval_id"] for e in platforms()],[eid])
        self.write(state/"host/PUBLIC_LB.json",{eid:dict(public_lb_verified=dict(ref=self.ref,score=0))})
        self.assertEqual(len(platforms()),1)

    def test_partial_failure_min_ties_and_negative(self):
        old=self.fetch(direction="min")
        newer=self.fetch(sub=dict(self.sub, status="pending"), direction="min",
                         previous=old["owned_confirmed"])
        self.assertEqual(newer["pool_public"],0)
        newer["pool_accounts"]["new"]={"score":0.5,"rank":9}
        merged=bm._merge_lb(old,newer)
        self.assertEqual(merged["pool_public"],0)
        self.assertIsNone(merged["pool_rank"])
        self.assertIn(self.ref,merged["owned_confirmed"])
        bm._merge_pool(merged,{"new":{"score":-1,"rank":5}},"min")
        self.assertEqual((merged["pool_public"],merged["pool_rank"]),(-1,5))
        bm._merge_pool(merged,{"tie":{"score":-1,"rank":4}},"min")
        self.assertEqual((merged["pool_account"],merged["pool_rank"]),("tie",4))
        bm._merge_pool(merged,{"new":{"score":-2}},"min")
        self.assertIsNone(merged["pool_rank"])

    def test_rescan_marks_only_changed_competition_due(self):
        store=bm.BenchmarkStore(roots=self.cfg.gen2_roots, gen2_state_dir=self.cfg.gen2_state_dir,
                                enable_live_kaggle=False)
        self.path.unlink()
        store._lb_cache={"demo":{"fetched_at":100},"other":{"fetched_at":100}}
        store._refresh_local_locked(100)
        self.write(self.path,self.receipt)
        store._refresh_local_locked(159)
        self.assertEqual(store._lb_cache["demo"]["fetched_at"],100)
        store._refresh_local_locked(160)
        self.assertEqual(store._lb_cache["demo"]["fetched_at"],0)
        self.assertEqual(store._lb_cache["other"]["fetched_at"],100)
        self.assertNotIn("pool_public",store._lb_cache["demo"])

    def test_legacy_error_beats_ledger_complete_and_attempted_fallback(self):
        store=bm.BenchmarkStore(roots=self.cfg.gen2_roots,enable_live_kaggle=False)
        store._lb_cache={"demo":dict(direction="min",my_public=1,rank=2,owned_confirmed={
            self.ref:{"account":"user","status":"failed"}})}
        runs=[dict(competition="demo",best_public_score=0,metric_mode="min",best_public_submission={
            "submission_ref":self.ref,"kaggle_owner":"user","phase":"scored","submission_status":"complete"})]
        item=store.build_benchmarks(runs,set())[0]["demo"]
        self.assertEqual((item["my_public"],item["primary_public"],item["rank"]),(1,1,2))

    def test_cache_roundtrip_and_official_failure(self):
        old=self.fetch()
        store=bm.BenchmarkStore(cache_path=self.cfg.benchmark_cache_path,enable_live_kaggle=False)
        store._lb_cache={"demo":old}
        store._save_disk_cache()
        loaded=bm.BenchmarkStore(cache_path=self.cfg.benchmark_cache_path,enable_live_kaggle=False)
        proof=loaded._lb_cache["demo"]["owned_confirmed"]
        self.assertEqual(proof[self.ref]["score"],0)
        fresh=self.fetch(sub=dict(self.sub,status="error"),previous=proof)
        self.assertIsNone(bm._merge_lb(old,fresh)["pool_public"])

    def test_ownerless_ledger_can_only_bind_to_primary(self):
        def request(opener, req, timeout):
            if "leaderboard/download" in req.full_url:
                raise OSError
            return json.dumps([dict(self.sub,submittedBy=req.get_header("Authorization"))]).encode()
        pool = [dict(owner="user", priority=0, auth_header="user",exclude_competitions=[])]
        with patch.object(bm,"_load_kaggle_auth_header",return_value="primary"), \
                patch.object(bm,"_load_kaggle_pool_accounts",return_value=pool), \
                patch.object(bm,"_open_bytes_with_retry",side_effect=request):
            got=bm.fetch_kaggle_live_standings("demo","max",primary_owner="primary",
                                                owned_refs={("demo","",self.ref):None})
        self.assertEqual(got["owned_confirmed"][self.ref]["account"],"primary")
        self.assertIsNone(got["pool_public"])

    def test_unfiltered_cache_is_not_personal(self):
        self.write(self.cfg.benchmark_cache_path,dict(standings={"demo":dict(fetched_at=1,
                   my_public=0,pool_ownership_v=1,pool_public=10,pool_account="shared")}))
        store=bm.BenchmarkStore(cache_path=self.cfg.benchmark_cache_path,enable_live_kaggle=False)
        self.assertEqual(store.build_benchmarks([],set())[0]["demo"]["my_public"],0)
