import importlib.util
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from rsi_ml.threelc_job import prepare_candidate, owned_url, training_parameters, plugin_job_id
from rsi_ml.baseline_3lc import process_3lc, process_3lc_control, stop_running, unit_state


class ThreeLCTest(unittest.TestCase):
    def test_label_edits_preserve_original_and_validation(self):
        with tempfile.TemporaryDirectory() as root:
            ws=Path(root)/'workspace';kit=ws/'data/starter_kit'
            for split in ['train','val','test']:
                (kit/'images'/split).mkdir(parents=True)
                (kit/'images'/split/'a.jpg').write_bytes(b'image')
                if split!='test':
                    (kit/'labels'/split).mkdir(parents=True)
                    (kit/'labels'/split/'a.txt').write_text('0 0.5 0.5 0.2 0.2\n')
            (kit/'dataset.yaml').write_text('path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames: [A]\n')
            (ws/'artifacts').mkdir();(ws/'artifacts/edits.json').write_text(json.dumps([{'image_id':'a','boxes':[]}]))
            target=Path(root)/'host/candidate';target.mkdir(parents=True)
            result=prepare_candidate(ws,{'id':'edited','edits_file':'artifacts/edits.json'},{},target)
            actual=Path(result)
            self.assertEqual(actual.parent/'labels/train/a.txt',target/'starter_kit/labels/train/a.txt')
            self.assertEqual((actual.parent/'labels/train/a.txt').read_text(),'')
            self.assertEqual((kit/'labels/train/a.txt').read_text(),'0 0.5 0.5 0.2 0.2\n')
            self.assertEqual((actual.parent/'labels/val/a.txt').read_text(),(kit/'labels/val/a.txt').read_text())
            (ws/'artifacts/edits.json').write_text(json.dumps([{'split':'val','image_id':'a','boxes':[]}]))
            with self.assertRaises(ValueError):prepare_candidate(ws,{'id':'bad','edits_file':'artifacts/edits.json'},{},Path(root)/'bad')

    def test_owned_url_rejects_setup_history(self):
        binding={'project_root':'/study/projects','project_name':'m0p002-3lc'}
        self.assertEqual(owned_url('/study/projects/m0p002-3lc/runs/r1',binding,'runs'),'/study/projects/m0p002-3lc/runs/r1')
        with self.assertRaises(ValueError):owned_url('/setup/projects/acceptance/runs/r1',binding,'runs')

    def test_training_uses_allocated_physical_device(self):
        binding={'project_root':'/study/projects','project_name':'m0p002-3lc'}
        params=training_parameters({'id':'train1','parameters':{'epochs':2,'device':'0','project_name':'another'}},binding,{'index':6},Path('/study/jobs/t1'))
        self.assertEqual(params['device'],'6')
        self.assertEqual(params['project_name'],'m0p002-3lc')
        self.assertEqual(params['run_name'],'train1')
        self.assertEqual(params['epochs'],2)

    def test_extra_args_cannot_override_host_device(self):
        with self.assertRaises(ValueError):
            training_parameters({'id':'t','parameters':{'extra_args':'device=0'}},{'project_root':'/p','project_name':'s'},{'index':6},Path('/job'))

    def test_no_duplicate_dispatch(self):
        with tempfile.TemporaryDirectory() as root:
            ws=Path(root);(ws/'control').mkdir()
            (ws/'control/BASELINE_SUPPORT.json').write_text(json.dumps({'competition':'the-3lc-low-light-detection-challenge','direction':'higher','deadline_epoch':time.time()+60,'gpu_mib':12288,'threelc':{'project_root':str(ws/'projects'),'project_name':'study','job_root':str(ws/'jobs')}}))
            (ws/'THREELC_REQUEST.json').write_text(json.dumps({'id':'same','operation':'import'}))
            with patch('rsi_ml.baseline_3lc.run_child',return_value={'status':'completed','result':{}}) as child:
                self.assertEqual(process_3lc(ws)['status'],'completed')
                process_3lc(ws)
                self.assertEqual(child.call_count,1)

    def test_expired_support_never_dispatches(self):
        with tempfile.TemporaryDirectory() as root:
            ws=Path(root);(ws/'control').mkdir();(ws/'control/BASELINE_SUPPORT.json').write_text(json.dumps({'deadline_epoch':time.time()-1}))
            with patch('rsi_ml.baseline_3lc.run_child') as child:
                with self.assertRaises(TimeoutError):process_3lc(ws)
                child.assert_not_called()

    def test_unknown_control_target_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            ws=Path(root);(ws/'control').mkdir()
            (ws/'control/BASELINE_SUPPORT.json').write_text(json.dumps({'competition':'the-3lc-low-light-detection-challenge','deadline_epoch':time.time()+60,'threelc':{}}))
            (ws/'THREELC_CONTROL_REQUEST.json').write_text(json.dumps({'id':'stop1','operation':'stop','request_id':'someone-else'}))
            result=process_3lc_control(ws)
            self.assertEqual(result['status'],'failed')

    def test_failed_child_keeps_durable_control_handle(self):
        with tempfile.TemporaryDirectory() as root:
            ws=Path(root);(ws/'control').mkdir()
            support={'deadline_epoch':time.time()+60,'gpu_mib':12288,'threelc':{'job_root':str(ws/'jobs')}}
            (ws/'control/BASELINE_SUPPORT.json').write_text(json.dumps(support))
            (ws/'THREELC_REQUEST.json').write_text(json.dumps({'id':'failed1','operation':'import'}))
            def fail(*args):
                record=args[-2];j=json.loads(record.read_text());j.update(unit='rsi-3lc-owned.service',job_folder=str(ws/'jobs/failed1'));record.write_text(json.dumps(j))
                raise RuntimeError('child failed')
            with patch('rsi_ml.baseline_3lc.run_child',side_effect=fail):result=process_3lc(ws)
            self.assertEqual(result['unit'],'rsi-3lc-owned.service')
            self.assertEqual(result['job_folder'],str(ws/'jobs/failed1'))

    def test_completed_child_receipt_reconciled_without_rerun(self):
        with tempfile.TemporaryDirectory() as root:
            ws=Path(root);folder=ws/'jobs/late';folder.mkdir(parents=True);records=ws/'control/support-receipts/threelc';records.mkdir(parents=True)
            (ws/'control/BASELINE_SUPPORT.json').write_text(json.dumps({'deadline_epoch':time.time()+60,'gpu_mib':12288,'threelc':{'job_root':str(ws/'jobs')}}))
            request={'id':'late','operation':'train'};(ws/'THREELC_REQUEST.json').write_text(json.dumps(request))
            receipt={'id':'late','status':'running','request':request,'unit':'rsi-3lc-owned.service','job_folder':str(folder)}
            (records/'late.json').write_text(json.dumps(receipt))
            (folder/'INTENT.json').write_text(json.dumps({'workspace':str(ws),'unit':receipt['unit'],'request_id':'late'}))
            (folder/'RESULT.json').write_text(json.dumps({'status':'completed','operation':'train','run_url':'own-result'}))
            with patch('rsi_ml.baseline_3lc.run_child') as child:result=process_3lc(ws)
            self.assertEqual(result['status'],'completed');child.assert_not_called()

    def test_delivery_job_id_cannot_overwrite_training(self):
        binding={'project_name':'study'}
        a=plugin_job_id(binding,{'id':'delivery-final','operation':'train'})
        b=plugin_job_id(binding,{'id':'delivery-final','operation':'predict'})
        self.assertNotEqual(a,b)

    def test_unit_read_error_is_unknown(self):
        with patch('rsi_ml.baseline_3lc.subprocess.run',return_value=type('Result',(),{'returncode':1,'stdout':''})()):
            self.assertIsNone(unit_state('own.service'))
        import subprocess
        with patch('rsi_ml.baseline_3lc.subprocess.run',side_effect=subprocess.TimeoutExpired('systemctl',15)):
            self.assertIsNone(unit_state('own.service'))

    def test_shutdown_stops_only_recorded_own_service_even_after_deadline(self):
        with tempfile.TemporaryDirectory() as root:
            ws=Path(root);folder=ws/'jobs/running';folder.mkdir(parents=True);records=ws/'control/support-receipts/threelc';records.mkdir(parents=True)
            (ws/'control/BASELINE_SUPPORT.json').write_text(json.dumps({'deadline_epoch':time.time()-1,'threelc':{'job_root':str(ws/'jobs')}}))
            request={'id':'running','operation':'train'};(ws/'THREELC_REQUEST.json').write_text(json.dumps(request))
            receipt={'id':'running','status':'running','request':request,'unit':'rsi-3lc-owned.service','job_folder':str(folder)}
            (records/'running.json').write_text(json.dumps(receipt));(folder/'INTENT.json').write_text(json.dumps({'workspace':str(ws),'unit':receipt['unit'],'request_id':'running'}))
            with patch('rsi_ml.baseline_3lc.unit_state',side_effect=['active','inactive']),patch('rsi_ml.baseline_3lc.subprocess.run') as command:
                stop_running(ws)
                command.assert_called_once_with(['systemctl','--user','stop',receipt['unit']],check=True,timeout=30)
            self.assertTrue((folder/'STOP_REQUEST.json').exists())
            self.assertEqual(json.loads((records/'running.json').read_text())['status'],'stopped')


if __name__=='__main__':unittest.main()
