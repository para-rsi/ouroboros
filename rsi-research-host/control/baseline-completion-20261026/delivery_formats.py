"""Frozen outputs for the newly admitted file-submission competitions."""
from pathlib import Path
import re
import numpy as np
import pandas as pd


TASK_ALIASES = {
    'soilcov2':'soil','umudcov2':'umud','trafficcov2':'traffic','climxcov2':'climx',
    'misconceptioncov2':'misconception','3lccov2':'3lc','housingcov2':'housing',
    'sbcov2':'smart-buildings','nllcov2':'nll','onedollarcov2':'onedollar',
    'gemmacov2':'gemma','arc2cov2':'arc2','arc3cov2':'arc3',
    'trafficcov3':'traffic','climxcov3':'climx',
    'umudp005':'umud','umudp004c':'umud',
    'quantump005':'quantum','quantump004c':'quantum',
    'soilp005':'soil','soilp004c':'soil',
    'misconceptionp005':'misconception','misconceptionp004c':'misconception',
    'onedollarp005':'onedollar','onedollarp004c':'onedollar','nllcov3':'nll',
    'envedacov2':'enveda','micov2':'mi','microsscov2':'mi',
    'trafficlearn2':'traffic','trafficlearn0071':'traffic',
}
KNOWN_TASKS = {'soil','memecoins','climx','gemma','misconception','onedollar','enveda','mi',
               '3lc','arc2','arc3','atfeffects','housing','quantum','traffic','umud','filament','nll','smart-buildings'}


_SUFFIXES = ('p0071', 'p007.1', 'p0070', 'p006', 'p0051', 'p005', 'p004c', 'cov3', 'cov2', 'cov')


def normalize_task(task):
    task = re.sub(r'r\d+$', '', task)
    if task in TASK_ALIASES:
        return TASK_ALIASES[task]
    for suffix in _SUFFIXES:
        if task.endswith(suffix):
            base = task[:-len(suffix)]
            if base in KNOWN_TASKS or base in TASK_ALIASES:
                return TASK_ALIASES.get(base, base)
    return task


def known_task(task):
    return normalize_task(task) in KNOWN_TASKS


def validate(task, path, data):
    path,data=Path(path),Path(data)
    # Rerun units keep their own task names; the submission format is the base
    # competition's. The alias table is shared with the launch-time preflight.
    task = normalize_task(task)
    if task in ('soil','memecoins'):
        key='sample_id' if task=='soil' else 'mint'
        template=pd.read_csv(data/'sample_submission.csv',dtype={key:str})
        result=pd.read_csv(path,dtype={key:str})
        if list(result.columns)!=list(template.columns) or len(result)!=len(template):
            raise ValueError('Columns or row count differ from current official template')
        if result[key].duplicated().any() or set(result[key])!=set(template[key]):
            raise ValueError('Prediction IDs differ from current official template')
        values=result.drop(columns=key).to_numpy(float)
        if not np.isfinite(values).all():raise ValueError('Nonfinite predictions')
        if task=='soil' and ((values<0).any() or (values>100).any() or (np.diff(values,axis=1)<-1e-6).any() or not np.allclose(values[:,-1],100)):
            raise ValueError('Soil cumulative percentages must be monotone0..100 and end at100')
        if task=='memecoins' and not ((values==0)|((values>=3)&(values<=100))).all():
            raise ValueError('MEMecoins tp must be0 or within3..100')
        return {'valid':True,'rows':len(result),'template':str(data/'sample_submission.csv')}
    if task=='climx':
        import pyarrow.parquet as pq
        from itertools import zip_longest
        expected=pq.ParquetFile(data/'sample_submission.parquet');actual=pq.ParquetFile(path)
        if expected.schema.names!=actual.schema.names or expected.metadata.num_rows!=actual.metadata.num_rows:
            raise ValueError('ClimX schema or row count differs')
        rows=0
        for a,b in zip_longest(actual.iter_batches(batch_size=131072),expected.iter_batches(batch_size=131072)):
            if a is None or b is None:raise ValueError('ClimX row count differs')
            a,b=a.to_pandas(),b.to_pandas()
            if not np.array_equal(a.row_id.to_numpy(),b.row_id.to_numpy()):raise ValueError('ClimX row IDs differ')
            if not np.isfinite(a.drop(columns='row_id').to_numpy(float)).all():raise ValueError('Nonfinite ClimX index')
            rows+=len(a)
        return {'valid':True,'rows':rows,'format':'parquet'}
    if task=='gemma':
        import zipfile
        with zipfile.ZipFile(path) as archive:
            names=archive.namelist()
            if not any(n in names for n in ['agent.yaml','agent.yml','root_agent.yaml','root_agent.yml']):
                raise ValueError('Gemma root agent YAML missing from ZIP root')
            if sum(x.file_size for x in archive.infolist())>=3*1024**3:
                raise ValueError('Gemma unpacked artifact exceeds official3GiB cap')
            bad=archive.testzip()
            if bad is not None:raise ValueError('Unreadable ZIP member')
        return {'valid':True,'format':'zip','members':len(names),'scope':'archive structure; official model/harness result is separate'}
    if task=='misconception':
        actual=pd.read_csv(path,dtype=str,keep_default_na=False)
        template=pd.read_csv(data/'sample_submission.csv',dtype=str,keep_default_na=False)
        if list(actual.columns)!=['trace_id','root_code'] or actual.trace_id.duplicated().any() or set(actual.trace_id)!=set(template.trace_id):
            raise ValueError('Misconception IDs/columns differ from official template')
        if actual.root_code.str.strip().eq('').any():raise ValueError('Empty misconception ranking')
        if not actual.root_code.str.split().map(len).between(1,3).all():raise ValueError('Expected up to3 ranked codes per trace')
        return {'valid':True,'format':'csv','rows':len(actual)}
    if task=='onedollar':
        template=pd.read_csv(data/'sample_submission.csv',dtype={'id':str})
        result=pd.read_csv(path,dtype={'id':str})
        if list(result.columns)!=list(template.columns) or len(result)!=len(template):
            raise ValueError('OneDollar columns or row count differ from official template')
        if result.id.duplicated().any() or set(result.id)!=set(template.id):
            raise ValueError('OneDollar prediction IDs differ from current official template')
        values=result['Hardness'].to_numpy(float)
        if not np.isfinite(values).all() or (values<1).any() or (values>10).any():
            raise ValueError('OneDollar Hardness must be finite within 1..10')
        return {'valid':True,'rows':len(result),'template':str(data/'sample_submission.csv')}
    if task=='atfeffects':
        template=pd.read_csv(data/'sample_submission.csv',dtype={'id':str})
        result=pd.read_csv(path,dtype={'id':str})
        if list(result.columns)!=list(template.columns) or len(result)!=len(template):
            raise ValueError('ATF columns or row count differ from official template')
        if result.id.duplicated().any() or set(result.id)!=set(template.id):
            raise ValueError('ATF prediction IDs differ from current official template')
        values=result.iloc[:,1].to_numpy(float)
        if not np.isfinite(values).all() or (values<0).any() or (values>10).any():
            raise ValueError('ATF quality must be finite within 0..10')
        return {'valid':True,'rows':len(result),'template':str(data/'sample_submission.csv')}
    if task=='housing':
        key=['Zip','State']
        template=pd.read_csv(data/'sample_submission.csv',dtype={'Zip':str})
        result=pd.read_csv(path,dtype={'Zip':str})
        if list(result.columns)!=list(template.columns) or len(result)!=len(template):
            raise ValueError('Housing columns or row count differ from official template')
        if result.duplicated(key).any() or set(map(tuple,result[key].to_numpy()))!=set(map(tuple,template[key].to_numpy())):
            raise ValueError('Housing Zip/State keys differ from current official template')
        values=result.iloc[:,2].to_numpy(float)
        if not np.isfinite(values).all() or (values<0).any() or (values>100).any():
            raise ValueError('Housing affordability percentage must be finite within 0..100')
        return {'valid':True,'rows':len(result),'template':str(data/'sample_submission.csv')}
    if task=='quantum':
        import zipfile
        sample=data/'sample_submission'
        want={str(p.relative_to(sample)) for p in sample.rglob('*') if p.is_file()}
        with zipfile.ZipFile(path) as archive:
            names=set(archive.namelist())
            if not want <= names:
                raise ValueError('Quantum zip misses sample files: %s' % sorted(want-names)[:5])
            if any('..' in Path(name).parts or name.startswith('/') for name in names):
                raise ValueError('Quantum zip has unsafe member path')
            if archive.testzip() is not None:
                raise ValueError('Unreadable quantum zip member')
            empty=[name for name in want if archive.getinfo(name).file_size==0]
            if empty:
                raise ValueError('Quantum empty required member: %s' % empty[:5])
        return {'valid':True,'format':'zip','members':len(names),
                'required':len(want),'extra':sorted(names-want)[:10]}
    if task=='enveda':
        template=pd.read_csv(data/'sample_submission.csv',dtype={'molecule_id':str})
        result=pd.read_csv(path,dtype={'molecule_id':str})
        if list(result.columns)!=list(template.columns) or len(result)!=len(template):
            raise ValueError('Enveda columns or row count differ from official template')
        if result.molecule_id.duplicated().any() or set(result.molecule_id)!=set(template.molecule_id):
            raise ValueError('Enveda molecule IDs differ from official template')
        if result.smiles.isna().any() or result.smiles.astype(str).str.strip().eq('').any():
            raise ValueError('Enveda empty SMILES prediction')
        return {'valid':True,'rows':len(result),'template':str(data/'sample_submission.csv')}
    if task=='mi':
        result=pd.read_csv(path)
        if list(result.columns)!=['ID','TARGET'] or len(result)==0:
            raise ValueError('MI columns or empty submission')
        if result.ID.duplicated().any():
            raise ValueError('MI duplicate IDs')
        if not result.TARGET.isin(['rest','move']).all():
            raise ValueError('MI TARGET must be rest/move')
        return {'valid':True,'rows':len(result),'labels':['rest','move']}
    from delivery import validate as original
    return original(task,path,data)
