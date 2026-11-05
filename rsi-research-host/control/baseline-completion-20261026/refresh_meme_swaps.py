import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import json,sys,time,threading
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from rsi_ml.baseline_sources import host_kaggle_api
from rsi_ml.io import save
C=Path(__file__).resolve().parent;ROOT=C.parents[1];manifest=json.loads((C/'MEME_CURRENT_FILES.json').read_text());out=Path(os.environ.get('RSI_DATA_ROOT', str(ROOT / 'var/data'))) / 'memecoins-pump-or-dump/prepared-20261027';tmp=out/'.incoming';tmp.mkdir(exist_ok=True);local=threading.local()
def fetch(row):
 name=row['name'];target=out/name
 if target.exists() and target.stat().st_size==row['bytes']:return {**row,'status':'ready_existing'}
 try:
  if not hasattr(local,'api'):local.api=host_kaggle_api()
  local.api.competition_download_file('memecoins-pump-or-dump',name,str(tmp),quiet=True)
  partial=tmp/name
  if partial.stat().st_size!=row['bytes']:raise ValueError('Remote file size changed during refresh')
  partial.replace(target)
  return {**row,'status':'ready_downloaded'}
 except Exception as e:return {**row,'status':'failed','error_type':type(e).__name__}
rows=[]
with ThreadPoolExecutor(max_workers=4) as pool:
 for f in as_completed([pool.submit(fetch,x) for x in manifest['needed']]):
  row=f.result();rows.append(row);save(C/'MEME_REFRESH_PROGRESS.json',{'checked_epoch':time.time(),'results':rows,'expected':len(manifest['needed'])});print(json.dumps(row),flush=True)
save(C/'MEME_REFRESH_RESULT.json',{'passed':all(r['status'].startswith('ready') for r in rows),'results':rows})
