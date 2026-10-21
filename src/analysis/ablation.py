"""Eight-model nested participant validation and independent ridge solver."""
from collections import Counter
import numpy as np
from src.prediction import risk_prediction as old
ALPHAS=(.01,.1,1.,10.,100.)
SI=('source','target')
SICOL={'source':'si_source','target':'si_target_reg'}
MODELS={'B0':(), 'B1':('H',), 'B2':('H','SI'), 'B3':('H','RI'),
        'B4':('H','SI','RI'), 'B5':('RI',), 'B6':('SI',), 'B7':('SI','RI')}

def design(rows,model,si):
    cols=[]; names=[]
    for term in MODELS[model]:
        if term=='H':
            names+=['mean_day_gap','log1p_source_windows']
            cols += [np.array([r['mean_day_gap'] for r in rows]),np.log1p([r['source_windows'] for r in rows])]
        else:
            key='ri_mean' if term=='RI' else SICOL[si]
            names+=['log1p_'+key]; cols += [np.log1p([r[key] for r in rows])]
    return np.column_stack(cols) if cols else np.empty((len(rows),0)),names

def oracle_fit(x,y,s,t,alpha):
    """Independent augmented weighted least-squares solver, unpenalized intercept."""
    pairs=[(int(a),str(b)) for a,b in zip(s,t)]
    people=set(int(a) for a in s)
    counts=Counter(pairs);session_counts={person:len({b for a,b in pairs if a==person}) for person in people}
    w=np.array([1/(len(people)*session_counts[person]*counts[person,session]) for person,session in pairs])
    mean=np.sum(w[:,None]*x,axis=0); keep=np.max(x,axis=0)!=np.min(x,axis=0)
    scale=np.sqrt(np.sum(w[:,None]*(x-mean)**2,axis=0));z=(x[:,keep]-mean[keep])/scale[keep]
    a=np.column_stack([np.ones(len(y)),z]);pen=np.diag([0.]+[np.sqrt(alpha)]*z.shape[1])
    coef=np.linalg.lstsq(np.vstack([a*np.sqrt(w[:,None]),pen]),np.r_[y*np.sqrt(w),np.zeros(a.shape[1])],rcond=None)[0]
    return old.RidgeFit(mean,scale,keep,coef[1:],float(coef[0]))

def fit_models(rows,outcome,models,oracle=False):
    subjects=np.array([r['subject'] for r in rows]);sessions=np.array([r['target_session'] for r in rows])
    y=np.array([r[outcome] for r in rows]); specs={}
    for m in models:
        for si in SI if 'SI' in MODELS[m] else ('none',):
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
