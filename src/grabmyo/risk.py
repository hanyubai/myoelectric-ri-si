"""Nested subject LOSO with cached identical training folds; two solvers.

Caching unordered excluded-subject pairs only shares the EXACT same training
rows. No parameters or transforms are shared between different training sets.
"""
from collections import Counter
import numpy as np
from src.grabmyo.common import a

def weights(subjects,sessions):
    # Independent explicit counting; no assumption of balanced folds needed.
    pairs=list(zip(subjects.tolist(),sessions.tolist()));n=len(set(subjects))
    counts=Counter(pairs);ns={s:len({t for x,t in pairs if x==s}) for s in set(subjects)}
    return np.array([1/(n*ns[s]*counts[s,t]) for s,t in pairs])

def fits(x,y,w,alphas):
    mean=w@x;keep=np.ptp(x,axis=0)>0;scale=np.sqrt(w@((x-mean)**2));z=(x[:,keep]-mean[keep])/scale[keep]
    ym=float(w@y);gram=z.T@(w[:,None]*z);rhs=z.T@(w*(y-ym));out=[];maxdiff=0.
    for alpha in alphas:
        coef=np.linalg.solve(gram+alpha*np.eye(z.shape[1]),rhs)
        intercept=ym-float((w@z)@coef)
        # Independent augmented least-squares solution, unpenalized intercept.
        design=np.column_stack([np.ones(len(z)),z]);pen=np.sqrt(alpha)*np.eye(z.shape[1]+1)[1:];pen[:,0]=0
        augmented=np.vstack([np.sqrt(w)[:,None]*design,pen]);response=np.r_[np.sqrt(w)*y,np.zeros(z.shape[1])]
        beta=np.linalg.lstsq(augmented,response,rcond=None)[0]
        np.testing.assert_allclose(np.r_[intercept,coef],beta,rtol=1e-8,atol=1e-10)
        f=a.old.RidgeFit(mean,scale,keep,coef,intercept);o=a.old.RidgeFit(mean,scale,keep,beta[1:],float(beta[0]))
        maxdiff=max(maxdiff,float(abs(np.r_[intercept,coef]-beta).max()))
        out.append((f,o))
    return out,maxdiff

def fit_models(rows,models=None):
    models=list(a.MODELS) if models is None else list(models)
    subjects=np.array([int(r['subject']) for r in rows]);sessions=np.array([r['target_session'] for r in rows]);y=np.array([r['lda_error'] for r in rows])
    people=np.unique(subjects);assert len(people)>=4 and len(set(r['unit'] for r in rows))==len(rows)
    specs={m+'__'+('source' if 'SI' in a.MODELS[m] else 'none'):(m,*a.design(rows,m,'source')) for m in models}
    predictions={k:np.full(len(rows),np.nan) for k in specs};raw={k:np.full(len(rows),np.nan) for k in specs}
    cache={};folds=[];maxdiff=0.;oracle_max=0.;conceptual=0;actual=0
    def get(key,excluded):
        nonlocal maxdiff,actual
        tag=(key,tuple(sorted(excluded)))
        if tag not in cache:
            ids=np.flatnonzero(~np.isin(subjects,excluded));x=specs[key][1]
            w=weights(subjects[ids],sessions[ids]);np.testing.assert_allclose(w,a.old.hierarchical_weights(subjects[ids],sessions[ids]),rtol=0,atol=0)
            ff,d=fits(x[ids],y[ids],w,a.ALPHAS);maxdiff=max(maxdiff,d);actual+=len(a.ALPHAS)
            cache[tag]=ff
        return cache[tag]
    for held in people:
        tr=np.flatnonzero(subjects!=held);te=np.flatnonzero(subjects==held)
        fold=dict(test_subject=int(held),training_subjects=np.unique(subjects[tr]).tolist(),training_unit_ids=[rows[i]['unit'] for i in tr],test_unit_ids=[rows[i]['unit'] for i in te],models={})
        for key,(model,x,names) in specs.items():
            if model=='B0':
                constant=float(weights(subjects[tr],sessions[tr])@y[tr]);r=np.full(len(te),constant)
                audit=dict(columns=names,selected_alpha=None,constant=constant)
            else:
                inner=[]
                for valid in people[people!=held]:
                    iv=np.flatnonzero(subjects==valid);ff=get(key,(held,valid));errs=[];other=[]
                    for f,o in ff:
                        p=f.predict(x[iv]);q=o.predict(x[iv]);np.testing.assert_allclose(p,q,rtol=1e-8,atol=1e-10)
                        oracle_max=max(oracle_max,float(abs(p-q).max()));w=weights(subjects[iv],sessions[iv])
                        errs.append(float(w@abs(np.clip(p,0,1)-y[iv])));other.append(float(w@abs(np.clip(q,0,1)-y[iv])))
                    conceptual+=len(a.ALPHAS)
                    f=ff[0][0]
                    inner.append(dict(validation_subject=int(valid),training_subjects=people[~np.isin(people,[held,valid])].tolist(),errors=errs,oracle_errors=other,transform=dict(mean=f.mean.tolist(),scale=f.scale.tolist(),keep=f.keep.tolist())))
                avg=np.mean([r['errors'] for r in inner],axis=0);oa=np.mean([r['oracle_errors'] for r in inner],axis=0)
                best=min(range(len(a.ALPHAS)),key=lambda i:(avg[i],-a.ALPHAS[i]));obest=min(range(len(a.ALPHAS)),key=lambda i:(oa[i],-a.ALPHAS[i]))
                assert best==obest,('independent risk alpha differs',held,key)
                f,o=get(key,(held,))[best];r=f.predict(x[te]);q=o.predict(x[te]);np.testing.assert_allclose(r,q,rtol=1e-8,atol=1e-10)
                oracle_max=max(oracle_max,float(abs(r-q).max()));conceptual+=1
                audit=dict(columns=names,selected_alpha=a.ALPHAS[best],mean_inner_MAE=avg.tolist(),oracle_mean_inner_MAE=oa.tolist(),inner=inner,mean=f.mean.tolist(),scale=f.scale.tolist(),keep=f.keep.tolist(),coef=f.coef.tolist(),intercept=f.intercept)
            raw[key][te]=r;predictions[key][te]=np.clip(r,0,1);fold['models'][key]=audit
        folds.append(fold)
    assert all(np.isfinite(p).all() for p in predictions.values())
    result=[dict(unit=r['unit'],subject=int(subjects[i]),target_session=r['target_session'],observed=float(y[i]),**{k:float(p[i]) for k,p in predictions.items()},**{k+'_raw':float(p[i]) for k,p in raw.items()}) for i,r in enumerate(rows)]
    return dict(rows=result,folds=folds,models=list(specs),outcome='lda_error',solver='weighted_normal_equations plus independent augmented_lstsq',conceptual_fit_count_each_solver=conceptual,actual_cached_grid_fits_each_solver=actual,independent_verification=dict(status='passed',max_coefficient_difference=maxdiff,max_prediction_difference=oracle_max,all_inner_and_outer_fits_verified=True,alpha_match=True),cache_semantics='only exactly identical excluded-subject sets share fits')
