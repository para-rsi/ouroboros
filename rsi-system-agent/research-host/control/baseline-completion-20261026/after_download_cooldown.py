"""One bounded continuation of the already authorized data preparation and MEME first round."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,os,sys,subprocess,time,zipfile,threading,signal,shutil
ROOT=Path(__file__).resolve().parents[2];C=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(C),str(ROOT/'control/housing-v3-ds41-20261023')]
from rsi_ml.io import load,save
from rsi_ml.baseline_sources import host_kaggle_api
from stage_files import stage,linktree
from admit_and_launch import launch
import ds41_runtime as runtime
LIMIT=load(C/'DATA_PREPARATION_CLOCK.json')['deadline_epoch'] if (C/'DATA_PREPARATION_CLOCK.json').exists() else 0

def status(task,phase,**fields):save(C/'prep-status'/f'{task}.json',{'task':task,'phase':phase,'updated_epoch':time.time(),**fields})

def meme():
 task='memecoins';status(task,'refreshing_remaining_files')
 manifest=load(C/'MEME_CURRENT_FILES.json')
 run=subprocess.run([sys.executable,str(C/'refresh_meme_swaps.py')],cwd=ROOT,stdout=(C/'meme-refresh-after-cooldown.log').open('a'),stderr=subprocess.STDOUT,timeout=max(1,LIMIT-time.time()))
 result=load(C/'MEME_REFRESH_RESULT.json')
 if run.returncode or not result['passed']:raise RuntimeError('MEME refresh still incomplete; preserve results, no research launch')
 ws=stage(task);data=ws/'data';old=Path(os.environ.get('RSI_DATA_ROOT', str(ROOT / 'var/data'))) / 'memecoins-pump-or-dump/prepared-20261024';fresh=old.with_name('prepared-20261027')
 # These are our unstarted preparation links. Replace only those links with the
 # same named official file from the checked current packet; never touch source.
 for row in manifest['files']:
  source=fresh/row['name']
  if not source.exists() or source.stat().st_size!=row['bytes']:source=old/row['name']
  if not source.exists() or source.stat().st_size!=row['bytes']:raise ValueError('Current official file missing')
  dest=data/row['name']
  if dest.exists():dest.unlink()
  os.link(source,dest)
 (ws/'control/TASK.md').write_text((C/'TASK_MEME.md').read_text())
 b=load(ws/'control/SKILL_BINDING.json')
 code="""import pandas as pd,numpy as np,pyarrow.parquet as pq
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
train=pd.read_csv('data/train.csv');test=pd.read_csv('data/test.csv');sample=pd.read_csv('data/sample_submission.csv')
assert len(test)==len(sample) and set(test.mint)==set(sample.mint)
p=next(Path('data').glob('*.parquet'));batch=next(pq.ParquetFile(p).iter_batches(batch_size=16));assert batch.num_rows
x=train[['mt']].iloc[:256].to_numpy();y=train.max_x.iloc[:256].to_numpy();m=HistGradientBoostingRegressor(max_iter=2).fit(x,y);assert np.isfinite(m.predict(x)).all()
import json;print(json.dumps({'type':'result','is_error':False,'input_runtime_check':True,'test_rows':len(test)}))
"""
 r=runtime.run_turn(ws,C/'memecoins-namespace-admission','No-model data/runtime acceptance',b['native_session_id'],False,time.time()+120,readonly_extra=[str(ws/'artifacts/deps')],command_override=['bash','artifacts/python','-c',code]);save(C/'MEME_NAMESPACE_ADMISSION.json',r)
 if not r['completed']:raise RuntimeError('MEME input runtime acceptance failed')
 save(C/'admission/memecoins.json',{'task':task,'workspace':str(ws),'status':'passed','checked_epoch':time.time(),'data_manifest':str(C/'MEME_CURRENT_FILES.json'),'quality_claim':False})
 launch(task);status(task,'research_launched',workspace=str(ws))

def misconception():
 task='misconception';status(task,'bulk_download_to_avoid_thousands_of_file_requests')
 slug='misconception-detection-in-k-12-student-math-workings';base=Path(os.environ.get('RSI_DATA_ROOT', str(ROOT / 'var/data')))/slug;raw=base/'raw-20261027';raw.mkdir(exist_ok=True)
 api=host_kaggle_api();api.competition_download_files(slug,str(raw),quiet=True)
 archives=list(raw.glob('*.zip'))
 if not archives:raise RuntimeError('No complete official archive returned')
 dest=base/'prepared-20261027'
 for path in archives:
  with zipfile.ZipFile(path) as archive:
   selected=[n for n in archive.namelist() if n.startswith(('competition_data/images/train/','competition_data/images/test/','competition_data/images/questions/')) or n in ['competition_data/train.csv','competition_data/test.csv','competition_data/sample_submission.csv','competition_data/taxonomy_v1.csv','competition_data/unlabelled.csv']]
   if not selected:raise RuntimeError('Unexpected official archive layout')
   for name in selected:
    member=archive.getinfo(name);target=dest/name
    if member.is_dir():target.mkdir(parents=True,exist_ok=True);continue
    target.parent.mkdir(parents=True,exist_ok=True);temporary=target.with_name(target.name+'.bulk-extracting')
    with archive.open(member) as source,temporary.open('wb') as output:shutil.copyfileobj(source,output)
    temporary.replace(target)  # never overwrite an old-source hardlink in place
 import pandas as pd
 from PIL import Image
 root=dest/'competition_data';count=0
 for filename,split in [('train.csv','train'),('test.csv','test')]:
  df=pd.read_csv(root/filename)
  for name in df.image_file:
   with Image.open(root/'images'/split/name) as image:image.verify()
   count+=1
  for name in df.question_image_file.dropna().unique():
   with Image.open(root/'images/questions'/name) as image:image.verify()
 save(C/'MISCONCEPTION_IMAGE_RESULT.json',{'passed':True,'official_train_test_images':count,'source':'complete official bulk archive after Retry-After','archive_paths':[str(p) for p in archives]})
 status(task,'images_ready_waiting_actual_vlm_backend',image_count=count)


def guarded(task,fn):
 if (C/'jobs'/task/'CLOCK.json').exists():
  status(task,'research_already_started');return
 try:fn()
 except Exception as error:
  response=getattr(error,'response',None);retry=(getattr(response,'headers',{}) or {}).get('Retry-After')
  status(task,'preparation_failed',error_type=type(error).__name__,http_status=getattr(response,'status_code',None),retry_after=retry)
  # A further server limit or other failure is left for inspection, not blindly retried.

if __name__=='__main__':
 timer=threading.Timer(max(0,LIMIT-time.time()),lambda:os.kill(os.getpid(),signal.SIGTERM));timer.daemon=True;timer.start()
 cooldown=load(C/'COMPETITION_DOWNLOAD_COOLDOWN.json')
 for task in ('memecoins','misconception'):status(task,'waiting_server_retry_after',not_before_epoch=cooldown['not_before_epoch'])
 while time.time()<cooldown['not_before_epoch']:time.sleep(min(60,cooldown['not_before_epoch']-time.time()))
 with ThreadPoolExecutor(max_workers=2) as pool:
  a=pool.submit(guarded,'memecoins',meme);b=pool.submit(guarded,'misconception',misconception);a.result();b.result()
