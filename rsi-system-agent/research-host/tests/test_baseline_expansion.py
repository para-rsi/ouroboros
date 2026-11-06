import importlib.util,json,subprocess,sys,tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
C=ROOT/'control/baseline-completion-20261026'
sys.path.insert(0,str(C))
import code_notebooks
from delivery_formats import validate


class ExpansionTests(unittest.TestCase):
    def test_cpu_notebook_rejects_accelerators_before_upload(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'control').mkdir();(p/'platform-kernel').mkdir()
            (p/'control/SCORING_ENV.json').write_text('{"status":"defined"}')
            (p/'platform-kernel/kernel-metadata.json').write_text('{"enable_gpu":true}')
            with patch.object(code_notebooks,'host_kaggle_api',return_value=SimpleNamespace()):
                with self.assertRaisesRegex(ValueError,'CPU-only'):
                    code_notebooks.publish_code({'kaggle_owner':'test-owner','workspace':str(p),'task':'cpu','gpu_mib':0},p,{},
                        {'score_deadline_epoch':time.time()+30},lambda *a,**k:None,None,None)

    def test_model_preparation_resume_never_restages_a_started_study(self):
        import model_runtime_prepare as prep
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'jobs/arc3').mkdir(parents=True);(p/'jobs/arc3/CLOCK.json').write_text('{}')
            with patch.object(prep,'C',p),patch.object(prep,'stage',side_effect=AssertionError('live workspace must not be staged again')):
                self.assertTrue(prep.activate('arc3','model'))

    def test_data_preparation_resume_never_overwrites_live_inputs(self):
        import after_download_cooldown as prep
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'jobs/memecoins').mkdir(parents=True);(p/'jobs/memecoins/CLOCK.json').write_text('{}')
            with patch.object(prep,'C',p):prep.guarded('memecoins',lambda:self.fail('do not refresh a running study'))

    def test_new_meme_test_ids_reject_old_submission(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'sample_submission.csv').write_text('mint,tp\na,0\nb,0\n')
            out=p/'out.csv';out.write_text('mint,tp\na,3\nc,4\n')
            with self.assertRaisesRegex(ValueError,'IDs'):validate('memecoins',out,p)
            out.write_text('mint,tp\na,3\nb,4\n');self.assertTrue(validate('memecoins',out,p)['valid'])

    def test_soil_rejects_decreasing_cumulative_curve(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'sample_submission.csv').write_text('sample_id,0.002,200\na,0,100\n')
            out=p/'out.csv';out.write_text('sample_id,0.002,200\na,105,100\n')
            with self.assertRaisesRegex(ValueError,'cumulative'):validate('soil',out,p)

    def test_asset_download_child_can_reuse_existing_public_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'SOURCE.json').write_text(json.dumps({'status':'ready','ref':'owner/data'}))
            subprocess.run([sys.executable,str(ROOT/'src/rsi_ml/baseline_assets.py'),'dataset','owner/data',str(p),str(p/'result.json')],check=True)
            self.assertEqual(json.loads((p/'result.json').read_text())['status'],'ready')

    def test_notebook_uses_frozen_version_and_stays_private(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);ws=p/'ws';nb=ws/'artifacts/notebook';nb.mkdir(parents=True);folder=p/'job';folder.mkdir()
            (ws/'control').mkdir()
            (ws/'control/SCORING_ENV.json').write_text('{"status":"not_applicable"}')
            (nb/'kernel-metadata.json').write_text(json.dumps({'id':'other/old','id_no':123456,'is_private':False,'code_file':'main.py','competition_sources':[]}));(nb/'main.py').write_text('print(1)')
            calls=[]
            api=SimpleNamespace(kernels_push=lambda *a,**k:SimpleNamespace(version_number=7,error=None,ref='/code/test-owner/test'),
                kernels_status=lambda *a:SimpleNamespace(status='COMPLETE'),competition_submit_code=lambda *a,**k:(calls.append(a) or SimpleNamespace(ref=77,error=None)))
            spec={'kaggle_owner':'test-owner','task':'arc2','workspace':str(ws),'competition':'arc-prize-2026-arc-agi-2','output_filename':'submission.json'}
            final={'notebook_dir':'artifacts/notebook'};clock={'delivery_deadline_epoch':time.time()+60,'score_deadline_epoch':time.time()+60}
            with patch.object(code_notebooks,'host_kaggle_api',return_value=api):
                code_notebooks.publish_code(spec,folder,final,clock,lambda *a,**k:None,lambda *a:(True,{}),lambda *a:None)
                code_notebooks.publish_code(spec,folder,final,clock,lambda *a,**k:None,lambda *a:(True,{}),lambda *a:None)
            self.assertEqual(len(calls),1);self.assertEqual(calls[0][-1],7)
            self.assertEqual(calls[0][-2],'test-owner/test')
            self.assertNotIn('id_no',json.loads((folder/'platform-kernel/kernel-metadata.json').read_text()))
            self.assertTrue(json.loads((folder/'platform-kernel/kernel-metadata.json').read_text())['is_private'])
            self.assertFalse(json.loads((nb/'kernel-metadata.json').read_text())['is_private'])

    def test_unknown_notebook_write_is_not_replayed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);snap=p/'platform-kernel';snap.mkdir();(p/'control').mkdir();(p/'control/SCORING_ENV.json').write_text('{"status":"not_applicable"}');(p/'KERNEL_PUSH_INTENT.json').write_text('{}');(p/'KERNEL_PUSH_RESPONSE.json').write_text('{"error_type":"ConnectionError"}')
            api=SimpleNamespace(kernels_push=lambda *a,**k:self.fail('must not repeat unknown write'))
            with patch.object(code_notebooks,'host_kaggle_api',return_value=api):
                with self.assertRaisesRegex(RuntimeError,'no valid version'):
                    code_notebooks.publish_code({'kaggle_owner':'test-owner','workspace':str(p),'task':'arc2'},p,{}, {'score_deadline_epoch':time.time()+30},None,None,None)

    def test_transient_quota_read_is_retried_without_an_extra_submission(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'platform-kernel').mkdir();(p/'control').mkdir();(p/'control/SCORING_ENV.json').write_text('{"status":"not_applicable"}');(p/'KERNEL_PUSH_INTENT.json').write_text('{}')
            (p/'KERNEL_PUSH_RESPONSE.json').write_text('{"version_number":7,"ref":"/code/test-owner/actual"}')
            calls=[]
            api=SimpleNamespace(kernels_status=lambda *a:SimpleNamespace(status='COMPLETE'),
                competition_submit_code=lambda *a,**k:(calls.append(a) or SimpleNamespace(ref=77,error=None)))
            quota=unittest.mock.Mock(side_effect=[ConnectionError('temporary read'),(True,{})])
            with patch.object(code_notebooks,'host_kaggle_api',return_value=api),patch.object(code_notebooks.time,'sleep'):
                code_notebooks.publish_code({'kaggle_owner':'test-owner','task':'arc2','workspace':str(p),'competition':'arc2','output_filename':'submission.json'},p,{},
                    {'score_deadline_epoch':time.time()+30},lambda *a,**k:None,quota,lambda *a:None)
            self.assertEqual(quota.call_count,2);self.assertEqual(len(calls),1)

    def test_lost_push_response_is_reconciled_not_reuploaded(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);ws=p/'ws';(ws/'control').mkdir(parents=True);(ws/'control/SCORING_ENV.json').write_text('{"status":"not_applicable"}')
            snap=p/'platform-kernel';snap.mkdir();(snap/'kernel-metadata.json').write_text('{}')
            pushes=[];submits=[]
            def push(*a,**k):
                pushes.append(1);raise ConnectionError('response lost')
            api=SimpleNamespace(kernels_push=push,kernels_status=lambda *a:SimpleNamespace(status='COMPLETE'),
                competition_submit_code=lambda *a,**k:(submits.append(a) or SimpleNamespace(ref=77,error=None)))
            with patch.object(code_notebooks,'host_kaggle_api',return_value=api), \
                    patch.object(code_notebooks,'_kernel_version_state',side_effect=[('absent',None),('present',8)]), \
                    patch.object(code_notebooks.time,'sleep'):
                code_notebooks.publish_code({'kaggle_owner':'test-owner','task':'arc2','workspace':str(ws),'competition':'arc2','output_filename':'submission.json'},p,{},
                    {'score_deadline_epoch':time.time()+30},lambda *a,**k:None,lambda *a:(True,{}),lambda *a:None)
            self.assertEqual(len(pushes),1)
            self.assertEqual(len(submits),1)
            self.assertEqual(submits[0][-1],8)

    def test_unknown_baseline_version_is_not_adopted(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);ws=p/'ws';(ws/'control').mkdir(parents=True);(ws/'control/SCORING_ENV.json').write_text('{"status":"not_applicable"}')
            snap=p/'platform-kernel';snap.mkdir();(snap/'kernel-metadata.json').write_text('{}')
            pushes=[];submits=[]
            def push(*a,**k):
                pushes.append(1);raise ConnectionError('response lost')
            api=SimpleNamespace(kernels_push=push,kernels_status=lambda *a:SimpleNamespace(status='COMPLETE'),
                competition_submit_code=lambda *a,**k:(submits.append(a) or SimpleNamespace(ref=77,error=None)))
            with patch.object(code_notebooks,'host_kaggle_api',return_value=api), \
                    patch.object(code_notebooks,'_kernel_version_state',side_effect=[('unknown',None),('present',7),('present',7)]), \
                    patch.object(code_notebooks.time,'sleep'):
                with self.assertRaisesRegex(RuntimeError,'no valid version'):
                    code_notebooks.publish_code({'kaggle_owner':'test-owner','task':'arc2','workspace':str(ws),'competition':'arc2','output_filename':'submission.json'},p,{},
                        {'score_deadline_epoch':time.time()+30},lambda *a,**k:None,lambda *a:(True,{}),lambda *a:None)
            self.assertEqual(len(pushes),1)
            self.assertEqual(len(submits),0)

    def test_passed_smoke_wins_over_stale_pending_record(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'control').mkdir();(p/'control/SMOKE.json').write_text('{"status":"pending"}')
            (p/'SMOKE_RESULT.json').write_text('{"status":"passed","peak_gpu_mib":1024}')
            self.assertEqual(code_notebooks._smoke_record(p)['status'],'passed')
