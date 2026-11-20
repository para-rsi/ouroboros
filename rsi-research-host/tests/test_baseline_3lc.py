import importlib.util
import json
import os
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

    def test_uuid_allocation_uses_auto_device_and_parses_final_val_metrics(self):
        from rsi_ml.threelc_job import _parse_final_val_metrics, _resolve_api_key_file, _link_or_symlink
        import errno
        binding={'project_root':'/study/projects','project_name':'m0p002-3lc'}
        params=training_parameters({'id':'train1','parameters':{'epochs':2}},binding,{'index':2,'uuid':'GPU-abc'},Path('/study/jobs/t1'))
        self.assertEqual(params['device'],'')
        metrics=_parse_final_val_metrics({'log':[
            'epoch 1/2 — metrics/mAP50(B)=0.3',
            'final validation (best.pt) — metrics/precision(B)=0.78458, metrics/recall(B)=0.61283, metrics/mAP50(B)=0.70947, metrics/mAP50-95(B)=0.45863',
        ]})
        self.assertAlmostEqual(metrics['metrics/mAP50(B)'],0.70947)
        with tempfile.TemporaryDirectory() as root:
            key=Path(root)/'k.txt';key.write_text('secret-key')
            with patch.dict('os.environ',{'RSI_3LC_API_KEY_FILE':str(key)}):
                self.assertEqual(_resolve_api_key_file(lambda:[]),str(key))
            src=Path(root)/'src.jpg';src.write_bytes(b'img');dst=Path(root)/'dst.jpg'
            with patch('os.link',side_effect=OSError(errno.EXDEV,'cross-device')):
                _link_or_symlink(src,dst)
            self.assertTrue(dst.is_symlink())
            self.assertEqual(dst.read_bytes(),b'img')

    def test_workers_default_and_stop_releases_allocation(self):
        binding={'project_root':'/study/projects','project_name':'m0p002-3lc'}
        params_default=training_parameters({'id':'train1','parameters':{'epochs':2}},binding,{'index':1},Path('/study/jobs/t1'))
        params_zero=training_parameters({'id':'train2','parameters':{'epochs':2,'workers':0}},binding,{'index':1},Path('/study/jobs/t2'))
        self.assertEqual(params_default['workers'],4)
        self.assertEqual(params_zero['workers'],0)
        with tempfile.TemporaryDirectory() as root:
            ws=Path(root);folder=ws/'jobs/run1';folder.mkdir(parents=True);records=ws/'control/support-receipts/threelc';records.mkdir(parents=True)
            (ws/'control/BASELINE_SUPPORT.json').write_text(json.dumps({'deadline_epoch':time.time()+60,'threelc':{'job_root':str(ws/'jobs')}}))
            request={'id':'run1','operation':'train'};(ws/'THREELC_REQUEST.json').write_text(json.dumps(request))
            receipt={'id':'run1','status':'running','request':request,'unit':'rsi-3lc-owned.service','job_folder':str(folder)}
            (records/'run1.json').write_text(json.dumps(receipt))
            (folder/'INTENT.json').write_text(json.dumps({'workspace':str(ws),'unit':receipt['unit'],'request_id':'run1'}))
            (folder/'ALLOCATION.json').write_text(json.dumps({'job_id':'3lc-deadbeef','host':'gpu52','unit':'rsi-g52-u.service'}))
            (ws/'THREELC_CONTROL_REQUEST.json').write_text(json.dumps({'id':'ctrl1','operation':'stop','request_id':'run1'}))
            import sys
            sched_mod=type('Sched',(),{})()
            calls=[]
            sched_mod.release=lambda job_id,ended=None: calls.append((job_id,ended)) or {'status':'released'}
            with patch.dict(sys.modules,{'gpu_sched':sched_mod}),patch('rsi_ml.baseline_3lc.subprocess.run'),patch('rsi_ml.baseline_3lc.stop_remote_unit'):
                ctrl=process_3lc_control(ws)
            self.assertEqual(ctrl['status'],'completed')
            self.assertEqual(calls,[('3lc-deadbeef',{'kind':'gpu52','rc':1})])

    def test_extended_edits_weights_aux_classes_noop_guard_and_peak_gap(self):
        from rsi_ml.threelc_job import _parse_epoch_peak_metrics
        with tempfile.TemporaryDirectory() as root:
            ws = Path(root) / 'workspace'
            kit = ws / 'data/starter_kit'
            for split in ['train', 'val', 'test']:
                (kit / 'images' / split).mkdir(parents=True)
                for stem in ('a', 'b'):
                    (kit / 'images' / split / f'{stem}.jpg').write_bytes(b'image')
                if split != 'test':
                    (kit / 'labels' / split).mkdir(parents=True)
                    for stem in ('a', 'b'):
                        (kit / 'labels' / split / f'{stem}.txt').write_text('0 0.5 0.5 0.2 0.2\n')
            (kit / 'dataset.yaml').write_text(
                'path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 12\n'
                'names: [Bicycle, Boat, Bottle, Bus, Car, Cat, Chair, Cup, Dog, Motorbike, People, Table]\n'
            )
            (ws / 'artifacts').mkdir()
            payload = {
                'auxiliary_classes': {'12': 'bench_sofa', '13': 'statue_doll'},
                'row_weights': {'b': 0.0},
                'edits': [
                    {
                        'image_id': 'a',
                        'weight': 2.5,
                        'boxes': [[0, 0.5, 0.5, 0.2, 0.2], [12, 0.3, 0.3, 0.1, 0.1]],
                    }
                ],
            }
            (ws / 'artifacts/edits_ext.json').write_text(json.dumps(payload))
            folder = Path(root) / 'host/imp1'
            folder.mkdir(parents=True)
            yaml_out = prepare_candidate(ws, {'id': 'imp1', 'edits_file': 'artifacts/edits_ext.json'}, {}, folder)
            # Base .txt gets only canonical 0..11 boxes so importer.py passes 12-class checks
            self.assertEqual(
                (Path(yaml_out).parent / 'labels/train/a.txt').read_text(),
                '0 0.5 0.5 0.2 0.2\n',
            )
            meta = json.loads((folder / 'DATA_EDITS.json').read_text())
            self.assertTrue(meta['validation_labels_unchanged'])
            self.assertTrue(meta['has_table_revision'])
            self.assertEqual(meta['row_weights'], {'a': 2.5, 'b': 0.0})
            self.assertEqual(meta['auxiliary_classes'], {'12': 'bench_sofa', '13': 'statue_doll'})
            self.assertEqual(len(meta['aux_box_edits']['a']), 2)

            # Reject non-contiguous auxiliary class IDs and val row_weights
            bad_aux = {'auxiliary_classes': {'13': 'skip12'}, 'edits': []}
            (ws / 'artifacts/bad_aux.json').write_text(json.dumps(bad_aux))
            with self.assertRaises(ValueError):
                prepare_candidate(ws, {'id': 'bad1', 'edits_file': 'artifacts/bad_aux.json'}, {}, Path(root) / 'b1')

            bad_w = {'row_weights': {'not_in_train': 1.5}}
            (ws / 'artifacts/bad_w.json').write_text(json.dumps(bad_w))
            with self.assertRaises(ValueError):
                prepare_candidate(ws, {'id': 'bad2', 'edits_file': 'artifacts/bad_w.json'}, {}, Path(root) / 'b2')

        # Auto sampling_weights + exclude_zero_weight_training + no-op extra_args rejection
        binding = {'project_root': '/study/projects', 'project_name': 'm0p002-3lc'}
        imp_res = {'table_revision': {'weighted_rows': 2, 'non_unit_weight_rows': 1, 'zero_weight_rows': 1}}
        p = training_parameters({'id': 'tr1', 'data_id': 'imp1', 'parameters': {'epochs': 30}}, binding, {'index': 0}, Path('/job'), import_result=imp_res)
        self.assertTrue(p['use_latest'])
        self.assertTrue(p['sampling_weights'])
        self.assertTrue(p['exclude_zero_weight_training'])

        for noop_arg in ('erasing=0.1', 'hsv_v=0.6 copy_paste=0.2'):
            with self.assertRaises(ValueError):
                training_parameters({'id': 'tr_bad', 'parameters': {'extra_args': noop_arg}}, binding, {'index': 0}, Path('/job'))

        peaks = _parse_epoch_peak_metrics(
            {'progress': {'history': [{'e': 28, 'm50': 0.72547, 'm95': 0.46768}, {'e': 30, 'm50': 0.73121, 'm95': 0.46610}]}},
            {'metrics/mAP50(B)': 0.72547},
        )
        self.assertEqual(peaks['peak_mAP50_epoch'], 30)
        self.assertAlmostEqual(peaks['peak_mAP50'], 0.73121)
        self.assertAlmostEqual(peaks['best_pt_mAP50_gap'], 0.00574)

    def test_real_tlc_post_import_table_revision(self):
        from rsi_ml.threelc_job import _apply_post_import_revision
        raw_py = os.environ.get('RSI_TEST_3LC_WORKER_PYTHON', '').strip()
        raw_key = os.environ.get('RSI_TEST_3LC_API_KEY_FILE', '').strip()
        worker_py = Path(raw_py) if raw_py else None
        key_file = Path(raw_key) if raw_key else None
        if not (worker_py and key_file and worker_py.is_file() and key_file.is_file()):
            self.skipTest('Set RSI_TEST_3LC_WORKER_PYTHON and RSI_TEST_3LC_API_KEY_FILE for live 3LC runtime check')
        import subprocess
        with tempfile.TemporaryDirectory() as root:
            root_p = Path(root)
            proj_root = root_p / 'projects'
            home = root_p / 'home'
            folder = root_p / 'job_imp'
            kit = root_p / 'kit'
            home.mkdir(); folder.mkdir()
            # Create base tables using worker_py in isolated project_root
            setup_code = f"""
import os
os.environ['TLC_PROJECT_ROOT_URL'] = {str(proj_root)!r}
os.environ['HOME'] = {str(home)!r}
os.environ['TLC_API_KEY'] = {str(key_file)!r}
from pathlib import Path
from PIL import Image
import tlc
from tlc_plugin_kaggle.importer import CANONICAL_CLASSES
kit = Path({str(kit)!r})
for s in ('train', 'val'):
    (kit / 'images' / s).mkdir(parents=True)
    (kit / 'labels' / s).mkdir(parents=True)
    for k in ('x0', 'x1'):
        Image.new('RGB', (120, 90), (15, 15, 15)).save(kit / 'images' / s / f'{{k}}.jpg')
        (kit / 'labels' / s / f'{{k}}.txt').write_text('0 0.5 0.5 0.2 0.2\\n')
cats = {{i: n for i, n in enumerate(CANONICAL_CLASSES)}}
for s in ('train', 'val'):
    tlc.Table.from_yolo_url(
        (kit / 'images' / s).as_posix(), categories=cats, task='detect',
        project_name='proj1', dataset_name=f'exdark_{{s}}', table_name='d_rev', if_exists='overwrite'
    )
"""
            subprocess.run([str(worker_py), '-c', setup_code], check=True, capture_output=True, text=True)
            (folder / 'DATA_EDITS.json').write_text(json.dumps({
                'edits': [],
                'auxiliary_classes': {'12': 'bench_sofa'},
                'row_weights': {'x0': 0.0, 'x1': 3.0},
                'aux_box_edits': {'x1': [[0, 0.5, 0.5, 0.2, 0.2], [12, 0.25, 0.25, 0.1, 0.1]]},
                'has_table_revision': True,
                'validation_labels_unchanged': True,
            }))
            binding = {'project_root': str(proj_root), 'project_name': 'proj1'}
            summary = _apply_post_import_revision(folder, binding, 'd_rev', home, key_file, worker_py)
            self.assertEqual(summary['weighted_rows'], 2)
            self.assertEqual(summary['non_unit_weight_rows'], 1)
            self.assertEqual(summary['zero_weight_rows'], 1)
            self.assertEqual(summary['aux_box_rows'], 1)
            self.assertEqual(summary['train_rows'], 2)
            self.assertEqual(summary['val_rows'], 2)


if __name__=='__main__':unittest.main()
