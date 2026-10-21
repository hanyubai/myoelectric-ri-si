"""180-row per-budget nested LOSO. Reuses frozen numerical primitives, not legacy gates."""
import numpy as np
from src.budget.protocol import require,require_enabled,legacy_modules,BUDGETS

_indices,_recognizer,legacy=legacy_modules()
MODELS=('B0','B1','B2','B3')

def validate_records(records,*,protocol,budget):
    require(not isinstance(budget,bool) and budget in BUDGETS,'Only frozen budgets 1 and 2')
    records=sorted(records,key=lambda r:(int(r['subject']),str(r['target_session']),int(r['calibration_rep'])))
    require(len(records)==180,'Exactly 180 records per budget required')
    expected={u['unit']:u for u in protocol.units if u['budget_seconds']==budget}
    ids=[r['unit'] for r in records]
    require(len(set(ids))==180 and set(ids)==set(expected),'Missing/duplicate/unexpected frozen unit IDs')
    for r in records:
        u=expected[r['unit']]
        for key in ('subject','target_session','calibration_rep','budget_seconds','source_windows','mean_day_gap'):
            require(key in r and not isinstance(r[key],(bool,np.bool_)) and r[key]==u[key],f'Unit metadata drift: {key}')
    subjects=np.asarray([r['subject'] for r in records],dtype=int)
    sessions=np.asarray([r['target_session'] for r in records])
    require(set(subjects)==set(range(1,11)),'All ten subjects required; no exclusions')
    y=legacy.outcome_values(records,'lda_error')
    for key in ('ri_mean','si_source','si_target_reg'):
        values=legacy.numeric(records,key);require(np.all(values>=0),'Negative metric')
    return records,subjects,sessions,y

def nested_budget_predict(records,*,protocol,budget,si,runtime):
    require_enabled(protocol,runtime,'risk_regression_enabled')
    require(si in ('si_source','si_target_reg'),'Only two frozen SI definitions')
    records,subjects,sessions,y=validate_records(records,protocol=protocol,budget=budget)
    budget=int(budget)
    matrices={m:legacy.design(records,m,si=si) for m in MODELS}
    predictions={m:np.full(len(y),np.nan) for m in MODELS}
    raw_predictions={m:np.full(len(y),np.nan) for m in MODELS};audits=[]
    for held in np.unique(subjects):
        train=np.flatnonzero(subjects!=held);test=np.flatnonzero(subjects==held)
        fold=dict(test_subject=int(held),training_subjects=np.unique(subjects[train]).tolist(),
                  training_unit_ids=[records[i]['unit'] for i in train],test_unit_ids=[records[i]['unit'] for i in test],models={})
        for model,(x,names) in matrices.items():
            if model=='B0':
                constant=legacy.weighted_mean(y[train],subjects[train],sessions[train])
                raw=np.full(len(test),constant);audit=dict(constant=constant,selected_alpha=None,columns=[])
            else:
                inner=[]
                for valid_subject in np.unique(subjects[train]):
                    inner_train=train[subjects[train]!=valid_subject];valid=train[subjects[train]==valid_subject]
                    errors=[];transform=None
                    for alpha in legacy.ALPHAS:
                        fit=legacy.fit_ridge(x[inner_train],y[inner_train],subjects[inner_train],sessions[inner_train],alpha)
                        valpred=legacy.clipped(fit.predict(x[valid]),'lda_error')
                        errors.append(legacy.weighted_mean(abs(valpred-y[valid]),subjects[valid],sessions[valid]))
                        if transform is None:
                            transform=dict(mean=fit.mean.tolist(),scale=fit.scale.tolist(),keep=fit.keep.tolist())
                    inner.append(dict(validation_subject=int(valid_subject),training_subjects=np.unique(subjects[inner_train]).tolist(),
                                      errors=errors,transform=transform))
                average=np.mean([r['errors'] for r in inner],axis=0)
                best=min(range(len(legacy.ALPHAS)),key=lambda i:(average[i],-legacy.ALPHAS[i]))
                fit=legacy.fit_ridge(x[train],y[train],subjects[train],sessions[train],legacy.ALPHAS[best])
                raw=fit.predict(x[test])
                audit=dict(selected_alpha=legacy.ALPHAS[best],columns=names,inner=inner,
                           mean_inner_MAE=average.tolist(),mean=fit.mean.tolist(),scale=fit.scale.tolist(),
                           keep=fit.keep.tolist(),coef=fit.coef.tolist(),intercept=fit.intercept)
            predictions[model][test]=legacy.clipped(raw,'lda_error');raw_predictions[model][test]=raw
            fold['models'][model]=audit
        audits.append(fold)
    require(all(np.isfinite(v).all() for v in predictions.values()),'Incomplete outer predictions')
    rows=[dict(unit=r['unit'],pair_id=protocol.unit(r['unit'])['pair_id'],subject=int(subjects[i]),
               target_session=str(sessions[i]),calibration_rep=int(r['calibration_rep']),budget_seconds=budget,
               observed=float(y[i]),**{m:float(predictions[m][i]) for m in MODELS},
               **{m+'_raw':float(raw_predictions[m][i]) for m in MODELS}) for i,r in enumerate(records)]
    return dict(analysis_id=f'budget_{budget}s_SI_'+('source' if si=='si_source' else 'target_reg'),
                budget_seconds=budget,outcome='lda_error',si=si,rows=rows,folds=audits,
                alpha_grid=list(legacy.ALPHAS),protocol_config_sha256=protocol.config_sha256,
                data_origin=runtime['data_origin'],RI_stratification_performed=False,
                additional_predictors_used=False,excluded_subjects=[])

def summarize_budget_prediction(result):
    rows=result['rows'];subjects=np.asarray([r['subject'] for r in rows]);sessions=np.asarray([r['target_session'] for r in rows])
    y=np.asarray([r['observed'] for r in rows]);person=[]
    for s in np.unique(subjects):
        mask=subjects==s;record=dict(subject=int(s))
        for m in MODELS:
            err=np.asarray([r[m] for r in rows])[mask]-y[mask]
            record[m]=dict(MAE=legacy.weighted_mean(abs(err),subjects[mask],sessions[mask]),
                           bias=legacy.weighted_mean(err,subjects[mask],sessions[mask]),
                           MSE=legacy.weighted_mean(err**2,subjects[mask],sessions[mask]))
        record['delta_MAE_B2_minus_B3']=record['B2']['MAE']-record['B3']['MAE'];person.append(record)
    w=legacy.hierarchical_weights(subjects,sessions);den=float(w @ (y-float(w @ y))**2);overall={}
    for m in MODELS:
        raw=np.asarray([r[m+'_raw'] for r in rows]);pred=np.asarray([r[m] for r in rows])
        mse=float(w @ (pred-y)**2)
        overall[m]=dict(MAE=float(np.mean([p[m]['MAE'] for p in person])),
                        MAE_interval=legacy.paired_interval([p[m]['MAE'] for p in person]),
                        bias=float(np.mean([p[m]['bias'] for p in person])),RMSE=float(np.sqrt(mse)),
                        R2=None if den==0 else 1-mse/den,clipping_rate=float(w @ (raw!=pred)),
                        out_of_range_rate=float(w @ ((raw<0)|(raw>1))))
    delta=np.asarray([p['delta_MAE_B2_minus_B3'] for p in person])
    return dict(subjects=len(person),units=len(rows),per_subject=person,overall=overall,
                primary_delta_MAE=float(delta.mean()),primary_conditional_interval=legacy.paired_interval(delta),
                subjects_with_positive_delta=int(np.sum(delta>0)),
                bootstrap=dict(seed=20261015,replicates=5000,unit='subject',refits=False),
                intervals_are_individual_prediction_intervals=False)
