import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import json,sys,threading,time,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from rsi_ml.baseline_sources import host_kaggle_api
from rsi_ml.io import save
import pandas as pd
C=Path(__file__).resolve().parent;ROOT=C.parents[1];info=json.loads((C/'MISCONCEPTION_IMAGES.json').read_text());base=Path(os.environ.get('RSI_DATA_ROOT', str(ROOT / 'var/data'))) / 'misconception-detection-in-k-12-student-math-workings/prepared-20261027';data=base/'competition_data';jobs={}
for filename,split in [('train.csv','train'),('test.csv','test')]:
 df=pd.read_csv(data/filename)
 for n in df.image_file.dropna().astype(str):jobs[n]='competition_data/images/'+split+'/'+n
 for n in df.question_image_file.dropna().astype(str):jobs[n]='competition_data/images/questions/'+n
local=threading.local();progress=[]
def fetch(item):
 name,path=item;target=base/path;target.parent.mkdir(parents=True,exist_ok=True)
 try:
  if target.exists() and target.stat().st_size:return {'file':path,'status':'ready'}
  if name in info['old_paths']:os.link(info['old_paths'][name],target);return {'file':path,'status':'reused'}
  if not hasattr(local,'api'):local.api=host_kaggle_api()
  local.api.competition_download_file('misconception-detection-in-k-12-student-math-workings',path,str(target.parent),quiet=True)
  if not target.exists() or not target.stat().st_size:raise ValueError('Missing image')
  return {'file':path,'status':'downloaded','bytes':target.stat().st_size}
 except Exception as e:return {'file':path,'status':'failed','error_type':type(e).__name__}
with ThreadPoolExecutor(max_workers=8) as pool:
 for f in as_completed([pool.submit(fetch,x) for x in jobs.items()]):
  progress.append(f.result())
  if len(progress)%100==0:
   counts={k:sum(r['status']==k for r in progress) for k in ['ready','reused','downloaded','failed']}
   save(C/'MISCONCEPTION_IMAGE_PROGRESS.json',{'total':len(jobs),'done':len(progress),'counts':counts,'updated_epoch':time.time()});print(json.dumps(counts),flush=True)
save(C/'MISCONCEPTION_IMAGE_RESULT.json',{'passed':all(r['status']!='failed' for r in progress),'rows':progress,'total':len(jobs)})
