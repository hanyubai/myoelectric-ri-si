"""Frozen calibration geometry and paired L/Q/H summaries. No searching or IO."""
import numpy as np
from src.budget.protocol import LABELS,require,require_enabled,legacy_modules
from src.budget.budget_recognizer import _validate_batch,feature_digest
from src.budget.budget_risk import validate_records,summarize_budget_prediction
from src.core import diagnostic_math as math
_idx,recognizer,_risk=legacy_modules()

def calibration_geometry(model,calibration,*,protocol,unit,runtime):
    require_enabled(protocol,runtime,'metric_computation_enabled')
    parts=protocol.rows(unit)
    require(model.audit.get('unit')==unit and model.audit.get('protocol_config_sha256')==protocol.config_sha256,
            'Model does not match geometry unit')
    _validate_batch(calibration,parts['unit']['target_session'],parts['calibration'])
    require(feature_digest(calibration.x)==model.audit['calibration_features_sha256'],'Calibration changed after model lock')
    z=recognizer.metrics.apply_scaling(calibration.x,model.scaling)
    means,covs=recognizer.class_stats(z,calibration.rows[:,2]);rows=[]
    for i,c in enumerate(LABELS):
        others=[j for j in range(7) if j!=i]
        diag=math.distance_diagnostic(means[i],means[others],covs[i],model.audit['source_anchor'])
        nearest=diag.pop('nearest_index')
        rows.append(dict(label=c,nearest_other_label=LABELS[others[nearest]],
                         calibration_windows=int(np.sum(calibration.rows[:,2]==c)),**diag))
    np.testing.assert_allclose(np.mean([r['target_half_distance'] for r in rows]),
                               model.audit['calibration_metrics']['si_target_reg'],rtol=1e-10,atol=1e-11)
    return dict(unit=unit,labels=list(LABELS),retained_dimensions=z.shape[1],classes=rows,
                null_fraction_per_class=[r['null_fraction'] for r in rows],
                interpretation='squared_distance_share_not_SI_share_or_error_cause')

def paired_summary(records,analyses,*,protocol):
    required=protocol.config['risk_analysis_ids']
    require(set(analyses)==set(required),'All four frozen analyses required; no selective reporting')
    require(len(records)==360,'Need all 180 paired units, both budgets')
    validated={};by_unit={}
    for b in (1,2):
        group=[r for r in records if r.get('budget_seconds')==b]
        validated[b],_,_,_=validate_records(group,protocol=protocol,budget=b)
        by_unit.update({r['unit']:r for r in validated[b]})
    summaries={};lookups={}
    for name in required:
        result=analyses[name];b=result['budget_seconds']
        expected_si='si_target_reg' if name.endswith('SI_target_reg') else 'si_source'
        require(name==result['analysis_id'] and result['si']==expected_si and b in (1,2)
                and name.startswith(f'budget_{b}s_'),'Analysis identity mismatch')
        require(result['protocol_config_sha256']==protocol.config_sha256,'Analysis freeze mismatch')
        rows=result['rows'];lookup={r['unit']:r for r in rows}
        require(len(rows)==len(lookup)==180 and set(lookup)=={r['unit'] for r in validated[b]},'Prediction coverage mismatch')
        for unit,r in lookup.items():
            u=protocol.unit(unit)
            require(r['subject']==u['subject'] and r['target_session']==u['target_session']
                    and r['budget_seconds']==u['budget_seconds'] and r['observed']==by_unit[unit]['lda_error'],
                    'Prediction/observed pairing mismatch')
            for m in ('B0','B1','B2','B3'):
                require(np.isfinite(r[m]) and np.isfinite(r[m+'_raw']) and r[m]==np.clip(r[m+'_raw'],0,1),
                        'Invalid or inconsistent clipped prediction')
        summaries[name]=summarize_budget_prediction(result)
        lookups[name]=lookup
    for b in (1,2):
        x,y=[lookups[f'budget_{b}s_SI_{s}'] for s in ('source','target_reg')]
        for unit in x:
            for m in ('B0','B1'):
                np.testing.assert_allclose([x[unit][m],x[unit][m+'_raw']],[y[unit][m],y[unit][m+'_raw']],rtol=1e-12,atol=1e-12)
    pair_records={}
    undefined=[]
    for r in records:
        u=protocol.unit(r['unit']);fractions=r.get('null_fraction_per_class')
        require(isinstance(fractions,(list,tuple)) and len(fractions)==7,'Seven ordered class null fractions required')
        for c,q in zip(LABELS,fractions):
            require(q is None or (np.isfinite(q) and 0<=q<=1),'Invalid null-space distance fraction')
            if q is None:undefined.append(dict(unit=r['unit'],label=c))
        pair_records.setdefault(u['pair_id'],{})[u['budget_seconds']]=r
    require(len(pair_records)==180 and all(set(x)=={1,2} for x in pair_records.values()),'Incomplete budget pairs')
    per=[]
    for subject in range(1,11):
        people_pairs=[x for pair,x in pair_records.items() if protocol.unit(x[1]['unit'])['subject']==subject]
        require(len(people_pairs)==18,'Unbalanced subject pairs')
        L=[];Q=[]
        for pair in people_pairs:
            gap=lambda r:abs(np.log1p(r['si_target_reg'])-np.log1p(r['si_source']))
            L.append(gap(pair[2])-gap(pair[1]))
            a,b=pair[1]['null_fraction_per_class'],pair[2]['null_fraction_per_class']
            Q.append(None if any(x is None for x in (*a,*b)) else float(np.mean(b)-np.mean(a)))
        deltas={}
        for b in (1,2):
            for si in ('source','target_reg'):
                pp=[p for p in summaries[f'budget_{b}s_SI_{si}']['per_subject'] if p['subject']==subject]
                deltas[(b,si)]=pp[0]['delta_MAE_B2_minus_B3']
        c1=deltas[(1,'target_reg')]-deltas[(1,'source')]
        c2=deltas[(2,'target_reg')]-deltas[(2,'source')]
        per.append(dict(subject=subject,L=float(np.mean(L)),Q=None if any(q is None for q in Q) else float(np.mean(Q)),
                        C_1s=c1,C_2s=c2,H=abs(c2)-abs(c1),signed_interaction=c2-c1))
    draws=np.random.default_rng(20261015).integers(0,10,size=(5000,10));overall={}
    for key in ('L','Q','H','signed_interaction'):
        values=[p[key] for p in per]
        if any(x is None for x in values):
            overall[key]=dict(available=False,mean=None,conditional_interval=None,reason='undefined_distance_fraction_no_imputation_or_case_drop')
            continue
        a=np.asarray(values);rep=a[draws].mean(axis=1)
        overall[key]=dict(available=True,mean=float(a.mean()),conditional_interval=np.quantile(rep,[.025,.975]).tolist(),
                          subjects_negative=int(np.sum(a<0)),subjects_positive=int(np.sum(a>0)),subjects_zero=int(np.sum(a==0)),
                          leave_one_subject_fixed_summary=[dict(omitted_subject=i+1,value=float(np.delete(a,i).mean())) for i in range(10)])
    return dict(per_subject=per,overall=overall,analyses=summaries,undefined_null_fraction_cases=undefined,
                Q_complete_case_imputation_performed=False,
                bootstrap=dict(seed=20261015,replicates=5000,shared_subject_draws=True,refits=False),
                scientific_upgrade_automatic=False,protocol_config_sha256=protocol.config_sha256)
