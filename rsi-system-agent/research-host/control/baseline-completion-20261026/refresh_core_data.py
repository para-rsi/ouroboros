import sys
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import contextlib,io,json,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from rsi_ml.baseline_sources import host_kaggle_api
from rsi_ml.io import save
C=Path(__file__).resolve().parent
jobs=[('misconception-detection-in-k-12-student-math-workings','competition_data/'+n) for n in ['train.csv','test.csv','taxonomy_v1.csv','sample_submission.csv','unlabelled.csv']]
jobs += [('memecoins-pump-or-dump',n) for n in ['train.csv','test.csv','sample_submission.csv']]
def fetch(job):
 slug,name=job;out=Path(os.environ.get('RSI_DATA_ROOT', str(ROOT / 'var/data')))/slug/'prepared-20261027'/Path(name).parent;out.mkdir(parents=True,exist_ok=True)
 row={'slug':slug,'file':name,'checked_epoch':time.time()}
 try:
  api=host_kaggle_api()
  api.competition_download_file(slug,name,str(out),quiet=True)
  target=out/Path(name).name
  if not target.exists():
   import zipfile
   for z in out.glob('*.zip'):
    with zipfile.ZipFile(z) as archive:archive.extractall(out)
  row.update(status='downloaded',path=str(target),bytes=target.stat().st_size)
 except Exception as e:row.update(status='failed',error_type=type(e).__name__)
 return row
with ThreadPoolExecutor(max_workers=1) as pool:
 rows=list(pool.map(fetch,jobs))
save(C/'CORE_DATA_REFRESH.json',rows)
for r in rows:print(json.dumps(r),flush=True)
