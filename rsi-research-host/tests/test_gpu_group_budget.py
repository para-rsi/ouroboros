"""Concurrent Host admission and per-line accounting, no accelerator/model calls."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from rsi_ml import gpu_budget
from rsi_ml.baseline_requests import process_gpu


class GroupBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.shared=self.root/'group/GPU_BUDGET.json'

    def binding(self, owner, limit=100):
        return {'gpu_seconds_budget':100,'gpu_budget_path':str(self.shared),
                'gpu_budget_owner':owner,'gpu_owner_seconds_budget':limit}

    def test_concurrent_lines_cannot_each_spend_the_full_group_budget(self):
        barrier=threading.Barrier(6)
        def submit(index):
            barrier.wait()
            try:
                gpu_budget.reserve(self.root/str(index),self.binding(str(index)),str(index),25)
                return True
            except ValueError:return False
        with ThreadPoolExecutor(max_workers=6) as pool:results=list(pool.map(submit,range(6)))
        self.assertEqual(sum(results),4)
        value=gpu_budget.snapshot(self.root,self.binding('inspect'))
        self.assertEqual(gpu_budget.usage(value),100)
        self.assertEqual(len(value['jobs']),4)

    def test_I_equal_shares_cannot_borrow_and_D_reuses_unspent_group_time(self):
        a=self.binding('i1',50);b=self.binding('i2',50)
        with self.assertRaises(ValueError):gpu_budget.reserve(self.root/'a',a,'over',51)
        gpu_budget.reserve(self.root/'a',a,'a',50)
        gpu_budget.reserve(self.root/'b',b,'b',50)
        gpu_budget.settle(self.root/'a',a,'a','completed',{'allocation':{'host':'gpu52','index':0}})
        # A new D line can use unspent group time, while i2's reservation stays held.
        d=self.binding('d-next',40)
        gpu_budget.reserve(self.root/'d',d,'d',40)
        v=gpu_budget.snapshot(self.root,d)
        self.assertEqual(v['jobs']['a']['allocation']['host'],'gpu52')
        self.assertLessEqual(gpu_budget.usage(v),100)
        self.assertEqual(v['jobs']['b']['reserved_seconds'],50)

    def test_actual_request_recovery_keeps_unknown_job_reserved_and_settles_once(self):
        work=self.root/'line';(work/'control').mkdir(parents=True);(work/'data').mkdir()
        binding={**self.binding('line',60),'gpu_mib':1024,'deadline_epoch':time.time()+30}
        (work/'control/BASELINE_SUPPORT.json').write_text(json.dumps(binding))
        (work/'GPU_REQUEST.json').write_text(json.dumps({'id':'one','seconds':30,'mib':512,'command':['probe']}))
        first=process_gpu(work,route=lambda *a,**k:{'status':'unknown'})
        self.assertEqual(first['status'],'running')
        jobs=gpu_budget.snapshot(work,binding)['jobs'];job=first['job_id']
        self.assertEqual(jobs[job]['reserved_seconds'],30)
        self.assertEqual(gpu_budget.reserve(work,binding,job,30),30)
        gpu_budget.settle(work,binding,job,'completed',{'allocation':{'host':'gpu3','index':1}})
        value=gpu_budget.snapshot(work,binding)
        self.assertEqual(value['jobs'][job]['reserved_seconds'],0)
        self.assertEqual(value['jobs'][job]['allocation']['host'],'gpu3')

    def test_CPU_RAM_reservations_are_shared_until_a_job_is_settled(self):
        a={**self.binding('a'),'gpu_job_threads_budget':8,'gpu_job_memory_gib_budget':96}
        b={**self.binding('b'),'gpu_job_threads_budget':8,'gpu_job_memory_gib_budget':96}
        gpu_budget.reserve(self.root/'a',a,'a',10,resources={'threads':4,'memory_gib':64})
        with self.assertRaisesRegex(ValueError,'memory_gib'):
            gpu_budget.reserve(self.root/'b',b,'b',10,resources={'threads':1,'memory_gib':64})
        gpu_budget.settle(self.root/'a',a,'a','completed')
        gpu_budget.reserve(self.root/'b',b,'b',10,resources={'threads':1,'memory_gib':64})
        self.assertEqual(gpu_budget.snapshot(self.root,b)['jobs']['a']['reserved_resources'],{})


if __name__=='__main__':unittest.main()
