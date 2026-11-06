from pathlib import Path
import json,os,subprocess,shutil,fcntl
ROOT=Path(__file__).resolve().parents[2];C=Path(__file__).resolve().parent
store=Path(os.environ.get('RSI_WORKSPACE_STORE', str(ROOT / 'var')))
registry={r['task']:r for r in json.loads((C/'M0_WORKSPACES.json').read_text())['workspaces']} if (C/'M0_WORKSPACES.json').is_file() else {}
budgets={r['task']:r for r in json.loads((C/'BUDGETS.json').read_text())['tasks']} if (C/'BUDGETS.json').is_file() else {}
shared=store.parent/'baseline-rerun-20261026/dependencies'
def linktree(source,target):
 if source.is_dir():
  target.mkdir(parents=True,exist_ok=True)
  for p in source.iterdir():linktree(p,target/p.name)
 else:
  target.parent.mkdir(parents=True,exist_ok=True)
  if not target.exists():os.link(source,target)
def stage(task):
 row=registry[task];b=budgets[task];ws=Path(row['workspace']);original=Path(os.environ.get('RSI_DATA_ROOT', str(ROOT / 'var/data')))/row['competition']/'prepared-20261024';data=ws/'data';data.mkdir(exist_ok=True)
 for p in original.iterdir():
  if p.name in ['split.csv','public_kernels','discussions','sota_scan_host']:continue
  linktree(p,data/p.name)
 if task=='soil':linktree(store/'public-models/sam-vit-base',data/'public-models/sam-vit-base')
 if not (ws/'artifacts/deps').exists():subprocess.run(['cp','-a','--reflink=auto',str(shared),str(ws/'artifacts/deps')],check=True)
 if not (ws/'artifacts/extra-deps').exists():subprocess.run(['cp','-a','--reflink=auto',str(store/'extra-deps'),str(ws/'artifacts/extra-deps')],check=True)
 (ws/'artifacts/python').write_text('#!/bin/sh\nexec '+__import__('shlex').quote(os.environ.get('RSI_CUDA_PYTHON',__import__('sys').executable))+' \"$@\"\n')
 (ws/'artifacts/python').chmod(0o755)
 (ws/'control/HOST_SUPPORT.md').write_text((ROOT/'control/kaggle19-baseline-20261024/HOST_SUPPORT.md').read_text())
 (ws/'AGENTS.md').write_text('先读control/TASK.md、JOB.json、HOST_SUPPORT.md及冻结rsi-loop Skill。通用p002，独立M空，U关闭。仅官方数据/公开资料/本轮T与H；不得带入私有旧研究。按原截止工作，使用实际GPU和公开网络接口；所有独立任务同时开展，具体GPU作业可能排队。\n')
 spec={'task':task,'competition':row['competition'],'workspace':str(ws),'baseline_mode':'fixed-p-empty-m-v1','direction':b['direction'],'prior_score':b['prior_best_score'],'prior_ref':None,'research_seconds':b['research_seconds'],'delivery_seconds':b['delivery_seconds'],'total_seconds':b['research_seconds']+b['delivery_seconds'],'max_cli_starts':b['max_native_starts'],'cpu_threads':8,'memory_gib':48,'gpu_mib':65536,'cpu_slot':list(registry).index(task),'seed':2026102701,'score_wait_seconds':86400,'official_submission_max':1,'output_filename':'submission.parquet' if task=='climx' else 'submission.csv'}
 (ws/'control/JOB.json').write_text(json.dumps({k:v for k,v in spec.items() if not k.startswith('prior_')},indent=2)+'\n')
 with (C/'COHORT.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  specs=json.loads((C/'WORKSPACES.json').read_text());specs=[r for r in specs if r['task']!=task]+[spec]
  temporary=C/'WORKSPACES.staging.json';temporary.write_text(json.dumps(specs,indent=2)+'\n');temporary.replace(C/'WORKSPACES.json')
 return ws
if __name__=='__main__':
 import sys
 for task in sys.argv[1:]:print(task,stage(task))
