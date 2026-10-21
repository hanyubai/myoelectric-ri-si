"""Strict frozen-row adapter for 1s/2s LDA DA. Array API; fit never receives test."""
from dataclasses import dataclass
import hashlib
import numpy as np
from src.budget.protocol import (require,require_enabled,legacy_modules,LABELS,rows_digest)

_indices,legacy,_risk=legacy_modules()
WindowBatch=legacy.WindowBatch

def feature_digest(x):return hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()

def required_feature_rows(protocol,session):
    require(session in protocol.indices,'Session absent from frozen plan')
    idx=protocol.indices[session]
    tables=[idx['source_full']]
    if 'calibration_full_2s' in idx:tables.append(idx['calibration_full_2s'])
    # A raw window is stored once. Half-block tags are supplied at assembly time.
    return np.asarray(sorted({tuple(row) for a in tables for row in a}),dtype=np.int64)

@dataclass
class FeatureCache:
    session:str
    rows:np.ndarray
    x:np.ndarray
    state:str='raw_unstandardized_TD5'

    def __post_init__(self):
        self.rows=np.asarray(self.rows).copy();self.x=np.asarray(self.x,dtype=float).copy()
        require(self.rows.ndim==2 and self.rows.shape[1]==5 and self.rows.dtype.kind in 'iu','Integer N by 5 rows required')
        require(self.x.shape==(len(self.rows),70) and np.isfinite(self.x).all(),'Need finite unscaled TD5 N by 70')
        require(self.state=='raw_unstandardized_TD5' and np.all(self.rows[:,4]==-1),'Cache must store full raw windows only')
        self._lookup={tuple(row[:4]):i for i,row in enumerate(self.rows)}
        require(len(self._lookup)==len(self.rows),'Duplicate raw feature window keys')
        self.rows.flags.writeable=False;self.x.flags.writeable=False

    def take(self,rows):
        rows=np.asarray(rows)
        try:x=np.asarray([self.x[self._lookup[tuple(row[:4])]] for row in rows])
        except KeyError as e:raise ValueError('Missing prescribed raw feature window; no imputation') from e
        return WindowBatch(self.session,x,rows.copy())

def extract_feature_cache(protocol,session,emg,*,runtime):
    require_enabled(protocol,runtime,'feature_extraction_enabled')
    rows=required_feature_rows(protocol,session)
    return FeatureCache(session,rows,legacy.extract_td5(emg,rows))

def build_fit_inputs(protocol,unit,caches):
    parts=protocol.rows(unit);u=parts['unit']
    require(all(name in caches and caches[name].session==name for name in [*u['source_sessions'],u['target_session']]),
            'Missing/misidentified feature cache')
    source=[caches[name].take(rows) for name,rows in parts['sources'].items()]
    target=caches[u['target_session']]
    return source,target.take(parts['calibration']),[target.take(parts['half_0']),target.take(parts['half_1'])]

def _validate_batch(batch,session,rows):
    require(batch.session==session and np.array_equal(batch.rows,rows),'Feature rows differ from exact frozen index')
    x=np.asarray(batch.x)
    require(x.shape==(len(rows),70) and np.isfinite(x).all(),'Batch must contain finite raw TD5, exactly 70 candidate dimensions')

def fit_budget_recognizer(sources,calibration,blocks,*,protocol,unit,runtime):
    require_enabled(protocol,runtime,'recognizer_training_enabled')
    parts=protocol.rows(unit);u=parts['unit']
    require(len(sources)==len(u['source_sessions']) and len({b.session for b in sources})==len(sources),
            'Missing/duplicate historical sources')
    ordered=sorted(sources,key=lambda b:_indices.identity(b.session))
    require([b.session for b in ordered]==u['source_sessions'],'Unexpected subject/day/source session')
    for b in ordered:_validate_batch(b,b.session,parts['sources'][b.session])
    _validate_batch(calibration,u['target_session'],parts['calibration'])
    require(len(blocks)==2,'Exactly two calibration blocks required')
    lookup={tuple(row[:4]):i for i,row in enumerate(calibration.rows)}
    for k,b in enumerate(blocks):
        _validate_batch(b,u['target_session'],parts[f'half_{k}'])
        require(np.array_equal(b.x,np.asarray([calibration.x[lookup[tuple(row[:4])]] for row in b.rows])),
                'Half-block feature values differ from full raw calibration')
    source_x=np.vstack([b.x for b in ordered]);source_y=np.concatenate([b.rows[:,2] for b in ordered])
    scaling=legacy.metrics.source_scaling(source_x)
    z=legacy.metrics.apply_scaling(source_x,scaling)
    pooled=legacy.class_stats(z,source_y)
    anchor=max(float(np.trace(pooled[1].mean(axis=0))/z.shape[1]),1e-12)
    errors=[]
    for train_block in (0,1):
        train,val=blocks[train_block],blocks[1-train_block]
        stats=legacy.class_stats(legacy.metrics.apply_scaling(train.x,scaling),train.rows[:,2])
        zv=legacy.metrics.apply_scaling(val.x,scaling)
        errors.append([legacy.balanced_error(val.rows[:,2],legacy._predict_scaled(zv,
                       legacy.parameters(pooled,stats,t,l,anchor))) for t in legacy.GRID for l in legacy.GRID])
    average=np.mean(errors,axis=0);best=int(np.argmin(average))
    tau,lam=legacy.GRID[best//6],legacy.GRID[best%6]
    zt=legacy.metrics.apply_scaling(calibration.x,scaling)
    target_stats=legacy.class_stats(zt,calibration.rows[:,2])
    params=legacy.parameters(pooled,target_stats,tau,lam,anchor)
    values=legacy.metrics.ri_si({c:z[source_y==c] for c in LABELS},{c:zt[calibration.rows[:,2]==c] for c in LABELS})
    values['ri_per_class']=values['ri_per_class'].tolist()
    for key in ('ri_mean','si_source','si_target_reg'):values['log1p_'+key]=float(np.log1p(values[key]))
    audit=dict(unit=unit,method='LDA_DA',budget_seconds=u['budget_seconds'],source_sessions=u['source_sessions'],
               target_session=u['target_session'],calibration_repetition=u['calibration_rep'],
               source_rows=len(source_x),calibration_rows=len(calibration.x),half_rows=len(blocks[0].x),
               source_anchor=anchor,retained_dimensions=z.shape[1],
               retained_feature_indices=np.flatnonzero(scaling['keep']).tolist(),tau=tau,lam=lam,
               grid=[dict(tau=t,lam=l,fold_errors=[float(e[i]) for e in errors],mean_error=float(average[i]))
                     for i,(t,l) in enumerate((t,l) for t in legacy.GRID for l in legacy.GRID)],
               calibration_cv_error=float(average[best]),calibration_metrics=values,
               covariance_condition_number=float(np.linalg.cond(params[1])),
               protocol_config_sha256=protocol.config_sha256,data_origin=runtime['data_origin'],
               calibration_rows_sha256=rows_digest(calibration.rows),
               calibration_features_sha256=feature_digest(calibration.x),test_data_used_for_fit=False)
    return legacy.FittedRecognizer('LDA_DA',scaling,params,audit)

def evaluate_locked_recognizer(model,*,protocol,unit,test_cache,runtime):
    require_enabled(protocol,runtime,'performance_evaluation_enabled')
    require(model.audit.get('unit')==unit and model.audit.get('protocol_config_sha256')==protocol.config_sha256,
            'Fitted model does not belong to this frozen unit')
    parts=protocol.rows(unit)
    require(test_cache.session==parts['unit']['target_session'],'Wrong test recording')
    test=test_cache.take(parts['test']);pred=model.predict(test.x)
    return dict(unit=unit,lda_error=legacy.balanced_error(test.rows[:,2],pred),predictions=pred,
                test_rows_sha256=rows_digest(test.rows),test_windows=len(test.rows))
