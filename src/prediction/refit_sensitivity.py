"""Portable nested LOSO deletion sensitivity for frozen GRABMyo 1-s SC units.

This is a sensitivity analysis, not a bootstrap confidence procedure. Each
deletion refits scaling, ridge coefficients, intercept and inner alpha selection.
Cache entries only share identical training participants. Both linear solvers
are checked on every fitted training set and penalty value.
"""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import argparse, csv, json, hashlib, itertools
import numpy as np

ALPHAS = np.array([.01, .1, 1., 10., 100.])

def read(path):
    return list(csv.DictReader(Path(path).open(encoding='utf-8-sig')))

def write(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def nested_deletions(source, output):
    source = Path(source); output = Path(output); output.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read(source) if float(r['budget_seconds']) == 1 and
            float(r['rho']) == .1 and r['variant'] == 'SC']
    rows.sort(key=lambda r: (int(r['subject']), r['target_session'], int(r['calibration_rep'])))
    assert len(rows) == 258
    people = tuple(sorted({int(r['subject']) for r in rows})); assert len(people) == 43
    s = np.array([int(r['subject']) for r in rows]); t = np.array([r['target_session'] for r in rows])
    y = np.array([float(r['lda_error']) for r in rows])
    h = np.column_stack(([float(r['mean_day_gap']) for r in rows],
                         np.log1p([float(r['source_windows']) for r in rows])))
    si = np.log1p([float(r['si_value']) for r in rows]); ri = np.log1p([float(r['ri_mean']) for r in rows])
    designs = {'B2': np.column_stack((h, si)), 'B4': np.column_stack((h, si, ri))}
    ids = {p: np.flatnonzero(s == p) for p in people}
    count_fits = 0; max_coef = 0.; max_pred = 0.; cache = {}
    def weights(mask):
        ss, tt = s[mask], t[mask]; counts = Counter(zip(ss.tolist(), tt.tolist()))
        ns = {p: len(set(tt[ss == p])) for p in set(ss)}
        return np.array([1/(len(ns)*ns[p]*counts[p,q]) for p,q in zip(ss,tt)])
    @lru_cache(None)
    def train_mask(excluded):
        return ~np.isin(s, excluded)
    def fitted(model, excluded):
        nonlocal count_fits, max_coef, max_pred
        tag = model, tuple(sorted(excluded))
        if tag not in cache:
            mask = train_mask(tag[1]); x = designs[model][mask]; yy = y[mask]; w = weights(mask)
            mean = w@x; keep = np.ptp(x, axis=0)>0; scale = np.sqrt(w@((x-mean)**2))
            z = (x[:,keep]-mean[keep])/scale[keep]; ym = w@yy
            gram = z.T@(w[:,None]*z); rhs = z.T@(w*(yy-ym)); pp=[]; qq=[]
            zall = (designs[model][:,keep]-mean[keep])/scale[keep]
            for alpha in ALPHAS:
                coef = np.linalg.solve(gram+alpha*np.eye(z.shape[1]), rhs)
                intercept = ym-(w@z)@coef
                aug = np.column_stack((np.ones(len(z)),z))
                penalty = np.diag(np.r_[0., np.repeat(np.sqrt(alpha), z.shape[1])])
                beta = np.linalg.lstsq(np.vstack((np.sqrt(w)[:,None]*aug,penalty)),
                                       np.r_[np.sqrt(w)*yy,np.zeros(len(coef)+1)], rcond=None)[0]
                np.testing.assert_allclose(np.r_[intercept,coef],beta,rtol=1e-8,atol=1e-10)
                p = intercept+zall@coef; q = beta[0]+zall@beta[1:]
                np.testing.assert_allclose(p,q,rtol=1e-8,atol=1e-10)
                max_coef=max(max_coef,float(np.max(abs(np.r_[intercept,coef]-beta))))
                max_pred=max(max_pred,float(np.max(abs(p-q)))); count_fits+=1
                pp.append(np.clip(p,0,1)); qq.append(np.clip(q,0,1))
            cache[tag]=np.array(pp),np.array(qq)
        return cache[tag]
    summaries=[]; predictions=[]; folds=[]
    for deleted in (0,)+people:
        active=tuple(p for p in people if p != deleted); pred={m:np.full(len(y),np.nan) for m in ['B0','B2','B4']}
        for held in active:
            outer_ex=tuple(sorted(set((held,deleted))-{0})); mask=train_mask(outer_ex)
            pred['B0'][ids[held]]=weights(mask)@y[mask]
            for model in designs:
                errs=[]; oracle_errs=[]
                for valid in active:
                    if valid==held: continue
                    ex=tuple(sorted(set((held,valid,deleted))-{0})); assert held in ex and valid in ex
                    p,q=fitted(model,ex); vi=ids[valid]
                    # Each validation subject has two sessions and three repetitions per session.
                    assert len(Counter(t[vi]))==2 and set(Counter(t[vi]).values())=={3}
                    errs.append(np.mean(abs(p[:,vi]-y[vi]),axis=1));oracle_errs.append(np.mean(abs(q[:,vi]-y[vi]),axis=1))
                avg=np.mean(errs,axis=0); oa=np.mean(oracle_errs,axis=0)
                choose=lambda a:min(range(len(ALPHAS)),key=lambda k:(a[k],-ALPHAS[k]))
                best=choose(avg); assert best==choose(oa)
                p,q=fitted(model,outer_ex); pred[model][ids[held]]=p[best,ids[held]]
                folds.append(dict(deleted_subject=deleted,test_subject=held,model=model,
                                  selected_alpha=float(ALPHAS[best]),training_subjects=' '.join(map(str,sorted(set(active)-{held}))),
                                  inner_mean_mae=json.dumps(avg.tolist())))
        per={m:np.array([np.mean(abs(pred[m][ids[p]]-y[ids[p]]))*100 for p in active]) for m in pred}
        summaries.append(dict(deleted_subject=deleted,n=len(active),B0_MAE_pp=float(per['B0'].mean()),
                              B2_MAE_pp=float(per['B2'].mean()),B4_MAE_pp=float(per['B4'].mean()),
                              RI_increment_pp=float((per['B2']-per['B4']).mean()),
                              B0_minus_B4_pp=float((per['B0']-per['B4']).mean())))
        for i,r in enumerate(rows):
            if int(r['subject'])!=deleted:
                predictions.append(dict(deleted_subject=deleted,unit=r['unit'],subject=int(s[i]),
                                        observed=float(y[i]),**{m:float(pred[m][i]) for m in pred}))
        print(json.dumps(summaries[-1]),flush=True)
    write(output/'GRABMyo_SC_逐删除重拟合.csv',summaries)
    write(output/'GRABMyo_SC_逐单元预测.csv',predictions)
    write(output/'GRABMyo_SC_逐折选择.csv',folds)
    audit=dict(status='passed',input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
               subjects=43,deletions=43,main_budget_s=1,SI='SC',rho=.1,alphas=ALPHAS.tolist(),
               independent_solver_checks=True,max_coefficient_difference=max_coef,
               max_prediction_difference=max_pred,actual_grid_fits_each_solver=count_fits,
               bootstrap=False,interpretation='deletion sensitivity ranges, not uncertainty intervals')
    (output/'GRABMyo_SC_重拟合核查.json').write_text(json.dumps(audit,indent=2)+'\n')


if __name__ == "__main__":
    from src.pipeline import main
    main(default_stage="deletions", default_dataset="GRABMyo")
