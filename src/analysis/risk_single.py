"""Step1 nested predictor with one explicit SI slot per named covariance variant.

Copied fit_models algorithm from frozen step1; only the SI variant loop is restricted.
No mutation of the source module or global model specification.
"""
import numpy as np
from src.analysis import ablation as a
MODELS=a.MODELS
ALPHAS=a.ALPHAS
old=a.old
design=a.design
oracle_fit=a.oracle_fit

def fit_models(rows,outcome,models,oracle=False):
    subjects=np.array([r['subject'] for r in rows]);sessions=np.array([r['target_session'] for r in rows])
    y=np.array([r[outcome] for r in rows]); specs={}
    for m in models:
        for si in ('source',) if 'SI' in MODELS[m] else ('none',):
            specs[m+'__'+si]=(m,si,*design(rows,m,si))
    pred={k:np.full(len(rows),np.nan) for k in specs};raw={k:np.full(len(rows),np.nan) for k in specs}
    solver=oracle_fit if oracle else old.fit_ridge
    folds=[];fit_count=0
    for held in np.unique(subjects):
        tr=np.flatnonzero(subjects!=held);te=np.flatnonzero(subjects==held)
        fold=dict(test_subject=int(held),training_subjects=np.unique(subjects[tr]).tolist(),
                  training_unit_ids=[rows[i]['unit'] for i in tr],test_unit_ids=[rows[i]['unit'] for i in te],models={})
        for key,(m,si,x,names) in specs.items():
            if m=='B0':
                constant=old.weighted_mean(y[tr],subjects[tr],sessions[tr]);r=np.full(len(te),constant)
                audit=dict(columns=names,selected_alpha=None,constant=constant)
            else:
                inner=[]
                for valid in np.unique(subjects[tr]):
                    it=tr[subjects[tr]!=valid];iv=tr[subjects[tr]==valid]; errors=[];transforms=[]
                    for alpha in ALPHAS:
                        f=solver(x[it],y[it],subjects[it],sessions[it],alpha);fit_count+=1
                        errors.append(old.weighted_mean(abs(np.clip(f.predict(x[iv]),0,1)-y[iv]),subjects[iv],sessions[iv]))
                        if not transforms: transforms.append(dict(mean=f.mean.tolist(),scale=f.scale.tolist(),keep=f.keep.tolist()))
                    inner.append(dict(validation_subject=int(valid),training_subjects=np.unique(subjects[it]).tolist(),errors=errors,transform=transforms[0]))
                avg=np.mean([a['errors'] for a in inner],axis=0);idx=min(range(len(ALPHAS)),key=lambda j:(avg[j],-ALPHAS[j]))
                f=solver(x[tr],y[tr],subjects[tr],sessions[tr],ALPHAS[idx]);fit_count+=1;r=f.predict(x[te])
                audit=dict(columns=names,selected_alpha=ALPHAS[idx],inner=inner,mean_inner_MAE=avg.tolist(),
                           mean=f.mean.tolist(),scale=f.scale.tolist(),keep=f.keep.tolist(),coef=f.coef.tolist(),intercept=f.intercept)
            raw[key][te]=r;pred[key][te]=np.clip(r,0,1);fold['models'][key]=audit
        folds.append(fold)
    assert all(np.isfinite(a).all() for a in pred.values())
    result=[dict(unit=r['unit'],subject=int(subjects[i]),target_session=r['target_session'],observed=float(y[i]),
                 **{k:float(v[i]) for k,v in pred.items()},**{k+'_raw':float(v[i]) for k,v in raw.items()}) for i,r in enumerate(rows)]
    return dict(rows=result,folds=folds,fit_count=fit_count,models=list(specs),outcome=outcome,solver='augmented_lstsq' if oracle else 'weighted_normal_equations')
