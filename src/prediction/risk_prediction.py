"""Nested subject LOSO risk prediction. Pure arrays/records, no data IO.

Default real execution is blocked. Synthetic opt-in is for test fixtures only.
Risk-regression weights sum to one: ridge alpha multiplies a weighted MEAN loss.
"""
from dataclasses import dataclass
import numpy as np

ALPHAS = (.01, .1, 1., 10., 100.)
MODELS = ('B0', 'B1', 'B2', 'B3')
BOOTSTRAP_SEED = 20261015

def require(condition, message):
    if not condition:
        raise ValueError(message)

def hierarchical_weights(subjects, sessions):
    """Equal subject, equal session within subject, equal unit within session."""
    subjects, sessions = np.asarray(subjects), np.asarray(sessions)
    require(subjects.ndim == 1 and subjects.shape == sessions.shape and len(subjects)>0, 'Invalid groups')
    unique = np.unique(subjects)
    w = np.zeros(len(subjects))
    for s in unique:
        ss = np.unique(sessions[subjects == s])
        for t in ss:
            mask = (subjects == s) & (sessions == t)
            w[mask] = 1/(len(unique)*len(ss)*mask.sum())
    return w

def weighted_mean(values, subjects, sessions):
    return float(hierarchical_weights(subjects,sessions) @ np.asarray(values))

@dataclass
class RidgeFit:
    mean: np.ndarray
    scale: np.ndarray
    keep: np.ndarray
    coef: np.ndarray
    intercept: float

    def predict(self, x):
        x = np.asarray(x,dtype=float)
        require(x.ndim == 2 and x.shape[1] == len(self.mean) and np.isfinite(x).all(), 'Invalid prediction features')
        return self.intercept + ((x[:,self.keep]-self.mean[self.keep])/self.scale[self.keep]) @ self.coef

def fit_ridge(x,y,subjects,sessions,alpha):
    x,y=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    require(x.ndim==2 and y.shape==(len(x),) and len(x)>0 and np.isfinite(x).all() and np.isfinite(y).all(),'Invalid fit arrays')
    require(np.isfinite(alpha) and alpha>0,'alpha must be positive')
    w=hierarchical_weights(subjects,sessions)
    require(len(w)==len(x),'Weight length mismatch')
    mean=w @ x
    # Exact constants are detected before centering to avoid roundoff pseudo-variance.
    keep=np.ptp(x,axis=0)>0
    scale=np.sqrt(w @ ((x-mean)**2))
    require(np.all(scale[keep]>0) and np.isfinite(scale).all(),'Invalid predictor scale')
    z=(x[:,keep]-mean[keep])/scale[keep]
    ym=float(w @ y)
    a=z.T @ (w[:,None]*z)+alpha*np.eye(z.shape[1])
    coef=np.linalg.solve(a,z.T @ (w*(y-ym))) if z.shape[1] else np.empty(0)
    # Numerical centering correction keeps intercept unpenalized.
    intercept=ym-float((w @ z) @ coef)
    return RidgeFit(mean,scale,keep,coef,intercept)

def numeric(records,key):
    try: a=np.asarray([r[key] for r in records],dtype=float)
    except (KeyError,TypeError,ValueError) as e: raise ValueError(f'Missing/non-numeric {key}; do not impute or drop rows') from e
    require(np.isfinite(a).all(),f'Nonfinite/missing {key}; do not impute or drop rows')
    return a

def design(records,model,si='si_source',validation_feature=None):
    require(model in MODELS,'Unknown baseline')
    require(si in ('si_source','si_target_reg'),'Unsupported SI definition')
    names=[]; columns=[]
    if model != 'B0':
        gap,amount=numeric(records,'mean_day_gap'),numeric(records,'source_windows')
        require(np.all(gap>0) and np.all(amount>0),'Invalid source metadata')
        names=['mean_day_gap','log1p_source_windows'];columns=[gap,np.log1p(amount)]
    if model in ('B2','B3'):
        val=numeric(records,si);require(np.all(val>=0),'Negative SI')
        names.append('log1p_'+si);columns.append(np.log1p(val))
        if validation_feature is not None:
            require(validation_feature in ('lda_calibration_cv_error','ri_calibration_cv_error'),'Invalid validation-error predictor')
            val=numeric(records,validation_feature);require(np.all((val>=0)&(val<=1)),'Calibration error outside [0,1]')
            names.append(validation_feature);columns.append(val)
    if model=='B3':
        val=numeric(records,'ri_mean');require(np.all(val>=0),'Negative RI')
        names.append('log1p_ri_mean');columns.append(np.log1p(val))
    return (np.column_stack(columns) if columns else np.empty((len(records),0))), names

def outcome_values(records,outcome):
    require(outcome in ('lda_error','ri_error','selection_gain'),'Unknown outcome')
    keys=('lda_error','ri_error') if outcome=='selection_gain' else (outcome,)
    arrays=[numeric(records,k) for k in keys]
    require(all(np.all((a>=0)&(a<=1)) for a in arrays),'Recognition error outside [0,1]')
    return arrays[0]-arrays[1] if len(arrays)==2 else arrays[0]

def validate_records(records,synthetic,expected_unit_ids):
    require(len(records)>0,'Empty unit table')
    ids=[r['unit'] for r in records]
    require(len(set(ids))==len(ids),'Duplicate unit ID')
    subjects=numeric(records,'subject')
    require(np.all(subjects==np.floor(subjects)) and np.all(subjects>0),'Invalid subject ID')
    subjects=subjects.astype(int)
    sessions=np.asarray([str(r['target_session']) for r in records])
    require(np.all(numeric(records,'budget_seconds')==1.),'Only the frozen 1-second budget is enabled')
    require(len(np.unique(subjects))>=4,'Need at least four subjects for nested LOSO')
    repetitions=numeric(records,'calibration_rep')
    require(np.all(repetitions==np.floor(repetitions)),'Noninteger calibration repetition')
    keys=[(int(r['subject']),str(r['target_session']),int(r['calibration_rep'])) for r in records]
    require(len(set(keys))==len(keys),'Duplicate subject/session/repetition observation')
    for subject,session,rep in keys:
        require(session.startswith(f'S{subject}_') and rep in (2,4,6,8,10,12),'Subject/session or repetition mismatch')
    if not synthetic:
        require(expected_unit_ids is not None and set(ids)==set(expected_unit_ids) and len(ids)==360,'Real input must match approved 360-unit plan')
        require(set(subjects)==set(range(1,11)),'Real input must include ten subjects')
        required={f'S{s}_D{d}_T{t}_R{r}_B1.0' for s in range(1,11) for d in (3,4,5) for t in (1,2) for r in (2,4,6,8,10,12)}
        require(set(ids)==required,'Real unit IDs differ from fixed design')
        require(all(r['unit']==f'{r["target_session"]}_R{int(r["calibration_rep"])}_B1.0' for r in records),'Unit metadata mismatch')
    return subjects,sessions

def clipped(raw,outcome):
    # Gain predictions are never clipped; report any range extrapolation.
    return raw.copy() if outcome=='selection_gain' else np.clip(raw,0.,1.)

def weighted_quantiles(values,weights,probabilities=(1/3,2/3)):
    """Inverse weighted empirical CDF. No interpolation or splitting equal values."""
    order=np.argsort(values,kind='stable')
    values,weights=np.asarray(values)[order],np.asarray(weights)[order]
    require(len(values)>0 and np.isfinite(values).all() and np.all(weights>0),'Invalid weighted quantiles')
    unique,first=np.unique(values,return_index=True)
    mass=np.add.reduceat(weights,first)
    cum=np.cumsum(mass)/mass.sum()
    return np.unique([unique[min(np.searchsorted(cum,q,side='left'),len(unique)-1)] for q in probabilities])

def nested_predict(records,*,outcome='lda_error',si='si_source',validation_feature=None,
                   config=None,synthetic=False,expected_unit_ids=None,exclude_subjects=()):
    if not synthetic and not (config and config.get('execution_enabled') is True and config.get('model_training_enabled') is True and config.get('risk_prediction_enabled') is True):
        raise PermissionError('Real risk regression is disabled; only synthetic fixtures may run now')
    # Canonical ordering stabilizes floating point summation and resampling IDs.
    records=sorted(records,key=lambda r:(int(r['subject']),str(r['target_session']),int(r['calibration_rep'])))
    subjects,sessions=validate_records(records,synthetic,expected_unit_ids)
    require(tuple(exclude_subjects) in ((),(2,),(9,),(2,9)),'Only predeclared subject-exclusion sensitivities supported')
    # Validate the complete original table before removing any predeclared subject.
    if exclude_subjects:
        require(set(exclude_subjects)<=set(subjects),'Excluded subject absent from original table')
        records=[r for r in records if r['subject'] not in exclude_subjects]
        subjects=np.asarray([int(r['subject']) for r in records])
        sessions=np.asarray([str(r['target_session']) for r in records])
        require(len(np.unique(subjects))>=4,'Too few subjects after exclusion')
    y=outcome_values(records,outcome)
    if validation_feature is not None:
        expected={'lda_error':'lda_calibration_cv_error','ri_error':'ri_calibration_cv_error'}.get(outcome)
        require(validation_feature==expected,'Validation predictor must match recognizer; gain branch has no validation-error augmentation')
    matrices={m:design(records,m,si,validation_feature) for m in MODELS}
    ri=numeric(records,'ri_mean');require(np.all(ri>=0),'Negative RI')
    predictions={m:np.full(len(y),np.nan) for m in MODELS}
    raw_predictions={m:np.full(len(y),np.nan) for m in MODELS}
    strata=[None]*len(y);audits=[]
    all_subjects=np.unique(subjects)
    for held in all_subjects:
        train=np.flatnonzero(subjects!=held);test=np.flatnonzero(subjects==held)
        # RI strata use training predictors only, no outcomes or test distribution.
        q=weighted_quantiles(ri[train],hierarchical_weights(subjects[train],sessions[train]))
        for i in test: strata[i]=int(np.searchsorted(q,ri[i],side='left'))
        fold=dict(test_subject=int(held),training_subjects=np.unique(subjects[train]).tolist(),
                  training_unit_ids=[records[i]['unit'] for i in train],test_unit_ids=[records[i]['unit'] for i in test],
                  ri_cuts=q.tolist(),ri_training_unique_values=int(len(np.unique(ri[train]))),models={})
        for model,(x,names) in matrices.items():
            if model=='B0':
                constant=weighted_mean(y[train],subjects[train],sessions[train])
                raw=np.full(len(test),constant)
                audit=dict(constant=constant,selected_alpha=None,columns=[])
            else:
                inner=[]
                for valid_subject in np.unique(subjects[train]):
                    inner_train=train[subjects[train]!=valid_subject]
                    valid=train[subjects[train]==valid_subject]
                    errors=[];transforms=[]
                    for alpha in ALPHAS:
                        fitted=fit_ridge(x[inner_train],y[inner_train],subjects[inner_train],sessions[inner_train],alpha)
                        valpred=clipped(fitted.predict(x[valid]),outcome)
                        errors.append(weighted_mean(np.abs(valpred-y[valid]),subjects[valid],sessions[valid]))
                        if not transforms:
                            transforms.append(dict(mean=fitted.mean.tolist(),scale=fitted.scale.tolist(),keep=fitted.keep.tolist()))
                    inner.append(dict(validation_subject=int(valid_subject),training_subjects=np.unique(subjects[inner_train]).tolist(),
                                      errors=errors,transform=transforms[0]))
                average=np.mean([r['errors'] for r in inner],axis=0)
                best=min(range(len(ALPHAS)),key=lambda i:(average[i],-ALPHAS[i]))
                fit=fit_ridge(x[train],y[train],subjects[train],sessions[train],ALPHAS[best])
                raw=fit.predict(x[test])
                audit=dict(selected_alpha=ALPHAS[best],columns=names,inner=inner,
                           mean_inner_MAE=average.tolist(),mean=fit.mean.tolist(),scale=fit.scale.tolist(),
                           keep=fit.keep.tolist(),coef=fit.coef.tolist(),intercept=fit.intercept)
            predictions[model][test]=clipped(raw,outcome);raw_predictions[model][test]=raw
            fold['models'][model]=audit
        audits.append(fold)
    require(all(np.isfinite(v).all() for v in predictions.values()),'Incomplete outer predictions')
    rows=[dict(unit=r['unit'],subject=int(subjects[i]),target_session=str(sessions[i]),
               observed=float(y[i]),ri_stratum=strata[i],
               **{m:float(predictions[m][i]) for m in MODELS},
               **{m+'_raw':float(raw_predictions[m][i]) for m in MODELS}) for i,r in enumerate(records)]
    return dict(outcome=outcome,si=si,validation_feature=validation_feature,synthetic=synthetic,
                rows=rows,folds=audits,gain_zero_baseline=(outcome=='selection_gain'),alpha_grid=list(ALPHAS),
                excluded_subjects=list(exclude_subjects))

def paired_interval(values,n_boot=5000,seed=BOOTSTRAP_SEED):
    a=np.asarray(values,dtype=float)
    require(a.ndim==1 and len(a)>=2 and np.isfinite(a).all(),'Need paired subject summaries')
    require(isinstance(n_boot,int) and n_boot>0,'Invalid bootstrap count')
    rng=np.random.default_rng(seed)
    sampled=a[rng.integers(0,len(a),size=(n_boot,len(a)))].mean(axis=1)
    return np.quantile(sampled,[.025,.975]).tolist()

def summarize(result,n_boot=5000):
    """Conditional intervals of FIXED outer predictions, not full-refit uncertainty."""
    rows=result['rows'];subjects=np.asarray([r['subject'] for r in rows]);sessions=np.asarray([r['target_session'] for r in rows])
    y=np.asarray([r['observed'] for r in rows]);person=[];overall={}
    model_names=list(MODELS)+(['ZERO'] if result['outcome']=='selection_gain' else [])
    for subject in np.unique(subjects):
        ids=subjects==subject
        record=dict(subject=int(subject))
        for model in model_names:
            pred=np.zeros(len(y)) if model=='ZERO' else np.asarray([r[model] for r in rows])
            err=pred[ids]-y[ids]
            record[model]=dict(MAE=weighted_mean(abs(err),subjects[ids],sessions[ids]),
                               bias=weighted_mean(err,subjects[ids],sessions[ids]),
                               MSE=weighted_mean(err**2,subjects[ids],sessions[ids]))
        record['delta_MAE_B2_minus_B3']=record['B2']['MAE']-record['B3']['MAE'];person.append(record)
    w=hierarchical_weights(subjects,sessions)
    denominator=float(w @ (y-float(w @ y))**2)
    for model in model_names:
        pred=np.zeros(len(y)) if model=='ZERO' else np.asarray([r[model] for r in rows])
        mse=float(w @ (pred-y)**2)
        raw=pred if model=='ZERO' else np.asarray([r[model+'_raw'] for r in rows])
        lo,hi=(-1,1) if result['outcome']=='selection_gain' else (0,1)
        overall[model]=dict(MAE=float(np.mean([p[model]['MAE'] for p in person])),
                            MAE_interval=paired_interval([p[model]['MAE'] for p in person],n_boot),
                            bias=float(np.mean([p[model]['bias'] for p in person])),RMSE=float(np.sqrt(mse)),
                            R2=None if denominator==0 else 1-mse/denominator,
                            clipping_rate=float(w @ (raw!=pred)),out_of_range_rate=float(w @ ((raw<lo)|(raw>hi))))
    delta=np.asarray([p['delta_MAE_B2_minus_B3'] for p in person])
    interval=paired_interval(delta,n_boot=n_boot)
    strata=[]
    strata_comparable=all(len(f['ri_cuts'])==2 and f['ri_training_unique_values']>=3 for f in result['folds'])
    # Pooled relative bins are exploratory; fold-specific numeric cuts must accompany them.
    for group in sorted({r['ri_stratum'] for r in rows}):
        group_rows=[r for r in rows if r['ri_stratum']==group]
        ss=np.asarray([r['subject'] for r in group_rows]);tt=np.asarray([r['target_session'] for r in group_rows])
        dif=np.asarray([abs(r['B2']-r['observed'])-abs(r['B3']-r['observed']) for r in group_rows])
        per=[weighted_mean(dif[ss==s],ss[ss==s],tt[ss==s]) for s in np.unique(ss)]
        enough=len(per)>=3 and strata_comparable
        strata.append(dict(relative_bin=int(group),subjects=len(per),units=len(group_rows),
                           delta_MAE=float(np.mean(per)),comparison_enabled=enough,
                           conditional_interval=paired_interval(per,n_boot) if enough else None))
    gain_comparisons={}
    if result['outcome']=='selection_gain':
        for model in ('B1','B2','B3'):
            gain_comparisons[model]={baseline:dict(improvement=float(np.mean([p[baseline]['MAE']-p[model]['MAE'] for p in person])),
                 interval=paired_interval([p[baseline]['MAE']-p[model]['MAE'] for p in person],n_boot)) for baseline in ('ZERO','B0')}
    return dict(subjects=len(person),units=len(rows),per_subject=person,overall=overall,
                primary_delta_MAE=float(delta.mean()),primary_conditional_interval=interval,
                subjects_with_positive_delta=int(np.sum(delta>0)),
                leave_one_subject_summary=[dict(omitted_subject=p['subject'],delta_MAE=float(np.delete(delta,i).mean())) for i,p in enumerate(person)],
                relative_RI_strata=strata,RI_strata_comparable=strata_comparable,gain_comparisons=gain_comparisons,
                bootstrap=dict(seed=BOOTSTRAP_SEED,replicates=n_boot,unit='subject',refits=False,
                               limitation='Conditional on overlapping LOSO fits; not population/general-training uncertainty'),
                intervals_are_individual_prediction_intervals=False)
