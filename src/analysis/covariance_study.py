"""SP/SC/TP/TC separability calculations; no file or model access on import."""
import numpy as np
LABELS=(1,3,4,6,9,10,11)
VARIANTS=('SP','SC','TP','TC')
RHOS=(.05,.1,.2)

def cov(x):
    z=x-x.mean(axis=0);return z.T@z/(len(x)-1)

def rank(c):
    e=np.linalg.eigvalsh((c+c.T)/2);tol=len(c)*np.finfo(float).eps*max(float(np.max(abs(e))),1e-300)
    return int((e>tol).sum())

def si(means,covs,anchor,rho,pooled):
    """Classwise nearest-neighbour half Mahalanobis, equal class mean."""
    distances=[];nearest=[];checks=[]
    rc=[(1-rho)*(c+c.T)/2+rho*anchor*np.eye(len(c)) for c in covs]
    for i,mu in enumerate(means):
        c=rc[0 if pooled else i];others=[j for j in range(len(means)) if j!=i]
        delta=(mu-means[others]).T
        chol=np.linalg.cholesky(c);z=np.linalg.solve(chol,delta)
        ds=.5*np.linalg.norm(z,axis=0);j=int(np.argmin(ds));distances.append(float(ds[j]));nearest.append(others[j])
        # Independent quadratic-form solve; use a predeclared condition-aware bound.
        inv_delta=np.linalg.solve(c,delta);q=np.sum(delta*inv_delta,axis=0)
        assert q.min()>-1e-10
        oracle=.5*np.sqrt(np.maximum(q,0));cond=float(np.linalg.cond(c))
        bound=min(1e-5,max(1e-10,100*np.finfo(float).eps*cond))
        rel=float(np.max(abs(ds-oracle)/np.maximum(abs(ds),1e-12)))
        assert rel<=bound,('distance numerical disagreement',rel,bound,cond)
        checks.append(dict(relative_difference=rel,bound=bound,condition=cond))
    return float(np.mean(distances)),distances,nearest,checks
