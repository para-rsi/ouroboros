import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace
from rsi_ml.io import save

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'control/baseline-completion-20261026'))
import publication_support as pub


class PublicationPairTests(unittest.TestCase):
    def test_corrected_transport_receipt_does_not_adopt_old_platform_error(self):
        import runner
        api=SimpleNamespace(competition_submissions=lambda *a,**k:[
            SimpleNamespace(ref=1,description='original',status='ERROR',public_score=None,error_description='archive error'),
            SimpleNamespace(ref=2,description='corrected',status='COMPLETE',public_score='0.8',error_description='')])
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);status=Mock()
            runner.collect_score({'task':'x','competition':'c','submission_description':'corrected','direction':'higher','prior_score':0.7},folder,
                                 {'score_deadline_epoch':time.time()+30},status,api)
            from rsi_ml.io import load
            self.assertEqual(load(folder/'RESULT.json')['submission']['ref'],2)
            self.assertEqual(status.call_args.args[0],'completed')

    def test_cpu_only_study_cannot_bypass_compute_limit_at_delivery(self):
        import runner
        runner.check_delivery_compute({'gpu_mib':0},{'replay_gpu_mib':0})
        with self.assertRaisesRegex(ValueError,'CPU-only'):
            runner.check_delivery_compute({'gpu_mib':0},{'replay_gpu_mib':1024})

    def test_explicit_cpu_sets_preserve_fragmented_free_cores(self):
        import admit_and_launch
        cores=[56,57,58,59,84,85,86,87]
        with patch.object(admit_and_launch.os,'sched_getaffinity',return_value=set(range(128))):
            result=admit_and_launch.cpu_affinity_properties({'cpu_threads':8,'cpu_slot':0,'cpu_affinity':cores})
        self.assertEqual(result,['--property=CPUAffinity=56 57 58 59 84 85 86 87'])
        self.assertEqual(admit_and_launch.cpu_affinity_properties({'cpu_threads':8,'cpu_slot':3}),[])

    def test_explicit_cpu_sets_reject_duplicates_or_double_offset(self):
        import admit_and_launch
        for spec in [{'cpu_threads':2,'cpu_slot':0,'cpu_affinity':[0,0]},
                     {'cpu_threads':2,'cpu_slot':1,'cpu_affinity':[0,1]}]:
            with self.assertRaisesRegex(ValueError,'Explicit CPU affinity'):
                admit_and_launch.cpu_affinity_properties(spec)

    def test_invalid_cpu_slot_is_rejected_before_research(self):
        import runner
        with tempfile.TemporaryDirectory() as d, patch.object(runner.os,'sched_getaffinity',return_value=set(range(128))):
            with self.assertRaisesRegex(ValueError,'CPU slot'):
                runner.preflight({'workspace':d,'cpu_threads':12,'cpu_slot':14})

    def test_transient_auth_read_retries_without_any_write(self):
        api = object()
        factory = Mock(side_effect=[ConnectionError('reset'), api])
        with tempfile.TemporaryDirectory() as d, patch.object(pub.time, 'sleep'):
            self.assertIs(pub.authenticate(factory, Path(d), {'score_deadline_epoch':time.time()+120}, Mock()), api)
            self.assertEqual(factory.call_count, 2)
            self.assertEqual(len(list(Path(d).glob('AUTH_READ_*.json'))), 1)

    def test_bad_credentials_are_not_retried(self):
        factory = Mock(side_effect=ValueError('invalid token'))
        with tempfile.TemporaryDirectory() as d, patch.object(pub.time, 'sleep') as sleep:
            with self.assertRaises(ValueError):
                pub.authenticate(factory, Path(d), {'score_deadline_epoch':time.time()+120}, Mock())
            self.assertEqual(factory.call_count, 1)
            sleep.assert_not_called()

    def test_expired_auth_window_never_calls_api(self):
        factory = Mock()
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(TimeoutError):
                pub.authenticate(factory, Path(d), {'score_deadline_epoch':time.time()-1}, Mock())
        factory.assert_not_called()

    def test_pair_waits_until_both_frozen(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);spec={'task':'a','paired_tasks':['a','b']}
            save(p/'a/RESEARCH_CLOSED.json',{'state':'frozen'});save(p/'a/FROZEN_FINAL.json',{})
            self.assertEqual(pub.pair_states(spec,p)['b'],'awaiting_research_closure')
            def close(_):
                save(p/'b/RESEARCH_CLOSED.json',{'state':'frozen'});save(p/'b/FROZEN_FINAL.json',{})
            with patch.object(pub.time,'sleep',side_effect=close):
                pub.wait_for_pair(spec,p/'a',{'score_deadline_epoch':time.time()+30},Mock())
            self.assertTrue((p/'a/PAIR_PUBLICATION_RELEASE.json').exists())

    def test_failed_peer_does_not_block_valid_delivery(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);spec={'task':'a','paired_tasks':['a','b']}
            save(p/'a/RESEARCH_CLOSED.json',{'state':'frozen'});save(p/'a/FROZEN_FINAL.json',{})
            save(p/'b/RESEARCH_CLOSED.json',{'state':'failed'})
            pub.wait_for_pair(spec,p/'a',{'score_deadline_epoch':time.time()+30},Mock())
            self.assertTrue((p/'a/PAIR_PUBLICATION_RELEASE.json').exists())

    def test_deadline_alone_does_not_close_running_peer(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);spec={'task':'a','paired_tasks':['a','b']}
            save(p/'b/CLOCK.json',{'research_deadline_epoch':time.time()-1})
            save(p/'b/STATUS.json',{'pid':123})
            with patch.object(pub,'_alive',return_value=True):
                self.assertEqual(pub.pair_states(spec,p)['b'],'awaiting_research_closure')
            with patch.object(pub,'_alive',return_value=False):
                self.assertEqual(pub.pair_states(spec,p)['b'],'research_expired_inactive')


if __name__=='__main__':unittest.main()
