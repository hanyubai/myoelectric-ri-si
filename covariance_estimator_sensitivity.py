"""Diagonal and Ledoit-Wolf covariance alternatives for RI/SI (recognizers and recognition errors unchanged).

Run after the repository's raw pipeline has produced <work>/{indices,features,models,recognition.csv}:
    python -B covariance_estimator_sensitivity.py --repo REPO --work OUT/DB6/paired --dataset DB6 --out OUT_COV
Estimators: 'reference' (published: shrinkage 0.10 toward a0*I), 'diagonal' (diagonal of each class covariance,
then the same 0.10 shrinkage), 'ledoit_wolf' (data-driven shrinkage of each class covariance toward a scaled identity).
Each alternative is applied to both RI and SI."""
import argparse, sys, csv
from pathlib import Path
from collections import defaultdict
import numpy as np

def lw(x):
    x = x - x.mean(0); n,p = x.shape; S = x.T@x/n; mu = np.trace(S)/p
    d2 = np.sum((S-mu*np.eye(p))**2)
    b2 = sum(np.sum((np.outer(v,v)-S)**2) for v in x)/n**2
    s = 0.0 if d2==0 else min(b2,d2)/d2
    return (1-s)*S + s*mu*np.eye(p), s

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--repo',required=True); ap.add_argument('--work',required=True)
    ap.add_argument('--dataset',required=True,choices=['DB6','GRABMyo','UniBo']); ap.add_argument('--out',required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.repo).resolve())); sys.path.insert(0, str(Path(__file__).resolve().parent))
    from src.raw_pipeline import load_units, inputs, npz_read, LABELS
    from src.core import metric_definitions as metric
    import revision_analyses as R
    work = Path(a.work); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rec = {r['unit']:r for r in R.read(work/'recognition.csv')}
    cache = {}; rows = []; last = None; lam = []
    for u in load_units(work):
        if last != u['subject']: cache.clear(); last = u['subject']
        sx,sy,cx,cy,*_ = inputs(work,u,cache); m = npz_read(work/'models'/f'{u["unit"]}.npz')
        sc = {k:m[k] for k in ['mean','sd','keep']}; z = metric.apply_scaling(sx,sc); t = metric.apply_scaling(cx,sc)
        labels = list(LABELS[a.dataset]); anchor = float(rec[u['unit']]['source_anchor']); I = np.eye(z.shape[1])
        ms = np.array([z[sy==c].mean(0) for c in labels]); mt = np.array([t[cy==c].mean(0) for c in labels])
        raw = {'S':[metric.covariance(z[sy==c]) for c in labels], 'T':[metric.covariance(t[cy==c]) for c in labels]}
        def shrink(c): return .9*(c+c.T)/2 + .1*anchor*I
        est = {'reference':{k:[shrink(c) for c in v] for k,v in raw.items()},
               'diagonal':{k:[shrink(np.diag(np.diag(c))) for c in v] for k,v in raw.items()}}
        L = {}
        for k,(x,y) in {'S':(z,sy),'T':(t,cy)}.items():
            fitted = [lw(x[y==c]) for c in labels]; L[k] = [f[0] for f in fitted]; lam.append(dict(unit=u['unit'],side=k,shrinkage=float(np.mean([f[1] for f in fitted]))))
        est['ledoit_wolf'] = L
        for name,E in est.items():
            ri = np.mean([metric.half_mahalanobis(ms[i]-mt[i], E['S'][i]) for i in range(len(labels))])
            for v in R.VARS:
                cov = E[v[0]]; pooled = sum(cov)/len(cov) if v[1]=='P' else None
                si = np.mean([min(metric.half_mahalanobis(mt[i]-mt[j], pooled if v[1]=='P' else cov[i])
                                  for j in range(len(labels)) if j!=i) for i in range(len(labels))])
                rows.append(dict(estimator=name, unit=u['unit'], subject=u['subject'], target_session=u['target_session'],
                    budget_seconds=u['budget_seconds'], variant=v, si_value=float(si), ri_mean=float(ri),
                    lda_error=rec[u['unit']]['lda_error'], mean_day_gap=rec[u['unit']]['mean_day_gap'], source_windows=rec[u['unit']]['source_windows']))
        print(u['unit'], flush=True)
    R.write(out/f'{a.dataset}_cov_inputs.csv', rows); R.write(out/f'{a.dataset}_lw_shrinkage.csv', lam)
    res = []
    for name in ['reference','diagonal','ledoit_wolf']:
        for b in sorted({r['budget_seconds'] for r in rows}):
            for v in R.VARS:
                c = R.Cond([dict(r) for r in rows if r['estimator']==name and r['variant']==v and r['budget_seconds']==b])
                M = {m:R.per(c, c.nested([R.MODELS[m]])[0]) for m in ['B0','B2','B4','B6','B7']}
                for label,l,r in [('B2-B4','B2','B4'),('B6-B7','B6','B7'),('B0-B4','B0','B4'),('B0-B7','B0','B7')]:
                    e,lo,hi = R.ci(M[l]-M[r])
                    res.append(dict(dataset=a.dataset,budget=b,SI=v,estimator=name,contrast=label,estimate=e,lo=lo,hi=hi,
                                    MAE_left=float(M[l].mean()),MAE_right=float(M[r].mean())))
    R.write(out/f'{a.dataset}_cov_sensitivity.csv', res)
    for r in res: print(r['SI'], r['estimator'], r['contrast'], round(r['estimate'],3), round(r['lo'],3), round(r['hi'],3))
if __name__=='__main__': main()
