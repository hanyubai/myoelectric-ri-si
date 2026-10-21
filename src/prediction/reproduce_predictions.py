"""Eight-model nested prediction from scalar RI/SI and recognition outcomes.

The portable command interface is scripts/run.py predict. This module exposes
the numerical predict(rows) function and does not read waveforms on import.
"""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import csv,json,argparse
import numpy as np

ALPHAS=np.array([.01,.1,1.,10.,100.])
MODELS={'B0':(), 'B1':('H',), 'B2':('H','SI'), 'B3':('H','RI'),
        'B4':('H','SI','RI'), 'B5':('RI',), 'B6':('SI',), 'B7':('SI','RI')}
def read(path):return list(csv.DictReader(Path(path).open(encoding='utf-8-sig')))
def write(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def predict(rows):
    s=np.array([int(r['subject']) for r in rows]);t=np.array([r['target_session'] for r in rows]);y=np.array([float(r['lda_error']) for r in rows])
    ids={p:np.flatnonzero(s==p) for p in sorted(set(s))};people=tuple(ids)
    h=np.column_stack(([float(r['mean_day_gap']) for r in rows],np.log1p([float(r['source_windows']) for r in rows])))
    terms={'H':h,'SI':np.log1p([float(r['si_value']) for r in rows])[:,None],'RI':np.log1p([float(r['ri_mean']) for r in rows])[:,None]}
    xx={m:np.column_stack([terms[v] for v in spec]) for m,spec in MODELS.items() if spec}
    pred={m:np.full(len(rows),np.nan) for m in MODELS};choice=[]
    @lru_cache(None)
    def weights(ex):
        mask=~np.isin(s,ex);ss,tt=s[mask],t[mask];counts=Counter(zip(ss.tolist(),tt.tolist()));ns={p:len(set(tt[ss==p])) for p in set(ss)}
        w=np.array([1/(len(ns)*ns[p]*counts[p,q]) for p,q in zip(ss,tt)])
        return mask,w
    @lru_cache(None)
    def fit(model,excluded):
        mask,w=weights(excluded);x=xx[model][mask];yy=y[mask];mean=w@x
        keep=np.ptp(x,axis=0)>0;scale=np.sqrt(w@((x-mean)**2));z=(x[:,keep]-mean[keep])/scale[keep]
        ym=w@yy;rhs=z.T@(w*(yy-ym));gram=z.T@(w[:,None]*z);zall=(xx[model][:,keep]-mean[keep])/scale[keep]
        out=[]
        for a in ALPHAS:
            c=np.linalg.solve(gram+a*np.eye(z.shape[1]),rhs);intercept=ym-(w@z)@c
            out.append(np.clip(intercept+zall@c,0,1))
        return np.array(out)
    for held in people:
        mask,w=weights((held,));pred['B0'][ids[held]]=w@y[mask]
        for m in xx:
            err=[]
            for valid in people:
                if valid==held:continue
                p=fit(m,tuple(sorted((held,valid))));v=ids[valid]
                pairs=Counter(t[v]);ww=np.array([1/(len(pairs)*pairs[q]) for q in t[v]])
                err.append(abs(p[:,v]-y[v])@ww)
            avg=np.mean(err,axis=0);best=min(range(len(ALPHAS)),key=lambda i:(avg[i],-ALPHAS[i]))
            pred[m][ids[held]]=fit(m,(held,))[best,ids[held]]
            choice.append(dict(test_subject=int(held),model=m,alpha=float(ALPHAS[best])))
    per={m:[] for m in pred}
    for held in people:
        v=ids[held];counts=Counter(t[v]);w=np.array([1/(len(counts)*counts[q]) for q in t[v]])
        for m in pred:per[m].append(float(w@abs(pred[m][v]-y[v]))*100)
    assert all(np.isfinite(p).all() for p in pred.values())
    return per,pred,choice


if __name__ == "__main__":
    from src.pipeline import main
    main(default_stage="predict")
