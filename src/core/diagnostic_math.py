"""Prespecified descriptive diagnostics. No learning, regression, or model search."""
import numpy as np

def require(test,message):
    if not test:raise ValueError(message)

def balanced_decomposition(values):
    """S x J x R; exact population mean-square identity, not random-effects ICC."""
    x=np.asarray(values,dtype=float)
    require(x.ndim==3 and min(x.shape)>0 and np.isfinite(x).all(),'Need finite balanced S,J,R array')
    grand=float(x.mean());subject=x.mean(axis=(1,2));session=x.mean(axis=2)
    vb=float(np.mean((subject-grand)**2))
    vs=float(np.mean((session-subject[:,None])**2))
    vr=float(np.mean((x-session[:,:,None])**2))
    vt=float(np.mean((x-grand)**2))
    require(np.isclose(vt,vb+vs+vr,rtol=1e-10,atol=1e-14),'Mean-square identity failed')
    return dict(total_ms=vt,between_subject_ms=vb,session_within_subject_ms=vs,
                repeat_within_session_ms=vr,repeat_within_total_fraction=None if vt==0 else vr/vt,
                within_session_rms=float(np.sqrt(vr)),between_session_mean_rms=float(np.std(session)))

def subject_cluster_intervals(values,indices):
    x=np.asarray(values,dtype=float)
    draws=x[np.asarray(indices)]
    subject=draws.mean(axis=(2,3));session=draws.mean(axis=3);grand=draws.mean(axis=(1,2,3))
    vb=np.mean((subject-grand[:,None])**2,axis=1)
    vs=np.mean((session-subject[:,:,None])**2,axis=(1,2))
    vr=np.mean((draws-session[:,:,:,None])**2,axis=(1,2,3))
    total=vb+vs+vr
    arrays=dict(total_ms=total,between_subject_ms=vb,session_within_subject_ms=vs,repeat_within_session_ms=vr,
                within_session_rms=np.sqrt(vr),between_session_mean_rms=np.sqrt(vb+vs))
    result={k:np.quantile(v,[.025,.975]).tolist() for k,v in arrays.items()}
    # Degenerate resamples remain visible; no silent removal to manufacture a CI.
    result['repeat_within_total_fraction']=None if np.any(total==0) else np.quantile(vr/total,[.025,.975]).tolist()
    return result

def distance_diagnostic(mean,other_means,covariance,anchor,rho=.1):
    """Nearest other class under fixed regularized target covariance.

    Returns raw squared-Mahalanobis contributions; half factor cancels in ratios.
    other_means is ordered by ascending class label for deterministic exact ties.
    """
    cov=np.asarray(covariance,dtype=float);mean=np.asarray(mean,dtype=float)
    other=np.asarray(other_means,dtype=float);d=len(mean)
    require(cov.shape==(d,d) and other.ndim==2 and other.shape[1]==d and len(other)>0,'Invalid distance shapes')
    require(np.isfinite(cov).all() and np.isfinite(mean).all() and np.isfinite(other).all(),'Nonfinite distance data')
    require(anchor>0 and np.isfinite(anchor) and rho==.1,'Fixed rho=.1 and positive anchor required')
    cov=(cov+cov.T)/2
    eig,vectors=np.linalg.eigh(cov)
    tolerance=d*np.finfo(float).eps*float(np.max(np.abs(eig)))
    require(eig.min()>=-tolerance,'Covariance not positive semidefinite within fixed tolerance')
    null=np.abs(eig)<=tolerance
    regularized=(1-rho)*cov+rho*anchor*np.eye(d)
    chol=np.linalg.cholesky(regularized)
    deltas=mean[None,:]-other
    solved=np.linalg.solve(chol,deltas.T)
    distances=.5*np.linalg.norm(solved,axis=0)
    nearest=int(np.argmin(distances));delta=deltas[nearest]
    projected=delta @ vectors
    denominators=(1-rho)*eig+rho*anchor
    require(np.all(denominators>0),'Nonpositive regularized spectrum')
    terms=projected**2/denominators
    squared=float(terms.sum());null_squared=float(terms[null].sum())
    # Spectral decomposition in a poorly conditioned matrix has O(eps*kappa)
    # rounding error. This diagnostic check is distinct from the UNCHANGED
    # strict check reconstructing the original SI via its Cholesky definition.
    condition=float(denominators.max()/denominators.min())
    spectral_bound=max(1e-10,32*d*np.finfo(float).eps*condition)
    cholesky_squared=float(4*distances[nearest]**2)
    np.testing.assert_allclose(squared,cholesky_squared,rtol=spectral_bound,atol=1e-11)
    return dict(numerical_rank=int((~null).sum()),null_dimension=int(null.sum()),rank_tolerance=tolerance,
                min_raw_eigenvalue=float(eig.min()),max_raw_eigenvalue=float(eig.max()),
                regularized_condition=condition,spectral_relative_check_bound=spectral_bound,
                spectral_cholesky_relative_difference=0. if cholesky_squared==0 else abs(squared-cholesky_squared)/cholesky_squared,
                target_half_distance=float(distances[nearest]),nearest_index=nearest,
                squared_mahalanobis=squared,null_squared_mahalanobis=null_squared,
                null_fraction=None if squared==0 else null_squared/squared,
                zero_covariance=bool(np.all(cov==0)),zero_nearest_distance=bool(squared==0))

def nearest_source_distance(mean,other_means,source_within,anchor):
    c=.9*((source_within+source_within.T)/2)+.1*anchor*np.eye(len(mean))
    transformed=np.linalg.solve(np.linalg.cholesky(c),(mean-np.asarray(other_means)).T)
    distances=.5*np.linalg.norm(transformed,axis=0)
    return float(distances.min()),int(np.argmin(distances))

def equal_session_person_errors(rows,model):
    """Independent grouping arithmetic, no fitting or inferred independence."""
    sessions=sorted({r['target_session'] for r in rows})
    errors=[]
    for session in sessions:
        group=[r for r in rows if r['target_session']==session]
        errors.append(np.mean([abs(r[model]-r['observed']) for r in group]))
    return float(np.mean(errors))
