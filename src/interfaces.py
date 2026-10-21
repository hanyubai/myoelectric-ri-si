"""Portable path resolution, explicit CSV schemas and output writers."""
from pathlib import Path
import csv,hashlib,json,re
import numpy as np

PACKAGE=Path(__file__).resolve().parents[1]
DATASETS=('DB6','GRABMyo','UniBo')
RISK_FIELDS=('dataset','unit','subject','target_session','budget_seconds','rho','variant',
             'si_value','ri_mean','lda_error','mean_day_gap','source_windows')

def canonical_dataset(value):
    aliases={'DB6':'DB6','GRABMyo':'GRABMyo','UniBo':'UniBo','UniBo-INAIL':'UniBo','UniBo_INAIL':'UniBo'}
    if value not in aliases:raise ValueError(f'Unknown dataset: {value}')
    return aliases[value]

def load_config(path=None):
    p=Path(path).expanduser().resolve() if path else PACKAGE/'configs/example.json'
    cfg=json.loads(p.read_text(encoding='utf-8'))
    def resolve(value):
        if value is None:return None
        q=Path(value).expanduser()
        return q.resolve() if q.is_absolute() else (p.parent/q).resolve()
    result={'config_file':p}
    for k in ['data_dir','output_dir']:result[k]=resolve(cfg[k])
    result['raw_data']={canonical_dataset(k):resolve(v) for k,v in cfg.get('raw_data',{}).items()}
    return result

def read_csv(path,required=()):
    path=Path(path)
    with path.open(encoding='utf-8-sig',newline='') as h:
        r=csv.DictReader(h)
        if not r.fieldnames or not set(required)<=set(r.fieldnames):
            raise ValueError(f'{path.name}: required columns {list(required)}')
        rows=list(r)
    if not rows:raise ValueError(f'Empty input: {path.name}')
    if any(None in r for r in rows):raise ValueError(f'Extra CSV cells: {path.name}')
    if any(v is None for r in rows for v in r.values()):raise ValueError(f'Missing CSV cells: {path.name}')
    return rows

def validate_risk(rows,matched=False):
    required=set(RISK_FIELDS)-({'rho'} if matched else set())
    keys=set()
    for r in rows:
        if not required<=set(r):raise ValueError(f'Missing risk columns: {sorted(required-set(r))}')
        r['dataset']=canonical_dataset(r['dataset'])
        for key in ['subject','budget_seconds','si_value','ri_mean','lda_error','mean_day_gap','source_windows']:
            if r.get(key) in (None,''):raise ValueError(f'Missing value: {key}')
            v=float(r[key])
            if not np.isfinite(v):raise ValueError(f'Nonfinite value: {key}')
        if float(r['subject'])<1 or not float(r['subject']).is_integer():raise ValueError('Invalid subject')
        r['subject']=str(int(float(r['subject'])))
        budget=float(r['budget_seconds'])
        if budget not in ([1] if r['dataset']=='UniBo' else [1,2]):raise ValueError('Budget outside dataset protocol')
        r['budget_seconds']=str(int(budget))
        if not 0<=float(r['lda_error'])<=1:raise ValueError('lda_error must be a fraction in [0,1]')
        if min(float(r['si_value']),float(r['ri_mean']))<0:raise ValueError('Negative RI/SI')
        if min(float(r['source_windows']),float(r['mean_day_gap']))<=0:raise ValueError('Invalid historical metadata')
        if not float(r['source_windows']).is_integer():raise ValueError('source_windows must be an integer count')
        if r['variant'] not in ['SP','SC','TP','TC']:raise ValueError('Unknown SI variant')
        if not matched and float(r['rho']) not in [.05,.1,.2]:raise ValueError('Unsupported SI rho')
        if not matched:r['rho']=str(float(r['rho']))
        if matched and (r['variant'] not in ['SP','SC'] or not 1<=int(r['draw'])<=20):raise ValueError('Invalid matched source draw')
        if matched:
            for k in ['source_cov_windows_per_class','target_cov_windows_per_class','source_anchor']:
                if k not in r or not np.isfinite(float(r[k])):raise ValueError(f'Missing matched metadata: {k}')
            expected=16 if budget==1 else 36
            if any(float(r[k])!=expected for k in ['source_cov_windows_per_class','target_cov_windows_per_class']):raise ValueError('Source and target covariance counts must match the selected budget')
            if float(r['source_anchor'])<=0:raise ValueError('Nonpositive covariance anchor')
        tag=(r['dataset'],r['unit'],r['variant'],r.get('draw') if matched else r['rho'])
        if tag in keys:raise ValueError(f'Duplicate unit/condition: {tag}')
        keys.add(tag)
        if not r['unit'] or not r['target_session']:raise ValueError('Empty unit/session')
    return rows

def write_csv(path,rows):
    rows=list(rows)
    if not rows:raise ValueError('Cannot write an empty result table')
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)

def jsonable(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,Path):return str(x)
    raise TypeError(type(x).__name__)

def write_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=jsonable)+'\n',encoding='utf-8')

def sha(path):
    with Path(path).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()

def calibration_rep(row):
    if row.get('calibration_rep') not in (None,''):return int(row['calibration_rep'])
    m=re.search(r'_R(\d+)_B',row['unit'])
    if m is None:raise ValueError(f'Cannot identify calibration repetition: {row["unit"]}')
    return int(m[1])

def interval(values):
    a=np.asarray(values,float)
    if a.ndim!=1 or not np.isfinite(a).all() or len(a)<2:raise ValueError('Need participant effects')
    ids=np.random.default_rng(20261017).integers(0,len(a),size=(5000,len(a)))
    lo,hi=np.quantile(a[ids].mean(1),[.025,.975])
    return {'estimate_pp':float(a.mean()),'ci_low':float(lo),'ci_high':float(hi),'n':len(a)}

def source_order(rows):
    return sorted(rows,key=lambda r:(int(r['subject']),r['target_session'],calibration_rep(r),r['unit']))
