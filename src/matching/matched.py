"""Count-matched source covariance; fixed full-source scaling, RI and outcomes."""
import hashlib,json
import numpy as np
DRAWS=20
SEED=20261018
SUB16=np.floor(np.arange(16)*35/15+.5).astype(np.int64)
VARIANTS=('SP','SC','TP','TC')

def covariance(x):
    z=x-x.mean(0);return z.T@z/(len(x)-1)

def stats(x,y,labels):return np.array([x[y==c].mean(0) for c in labels]),np.array([covariance(x[y==c]) for c in labels])

def selection(M,token,label,draw):
    assert M>=36
    # Systematic sampling spreads the selected count over the entire ordered
    # source pool. SHA seed is independent of targets, outcomes and observed SI.
    digest=hashlib.sha256(json.dumps([SEED,token,int(label),int(draw)],separators=(',',':')).encode()).digest()
    rng=np.random.default_rng(int.from_bytes(digest[:8],'little'))
    boundaries=np.arange(37,dtype=np.int64)*M//36
    ii=np.array([rng.integers(lo,hi) for lo,hi in zip(boundaries[:-1],boundaries[1:])],dtype=np.int64)
    assert len(set(ii))==36 and ii[0]>=0 and ii[-1]<M
    return ii

def si(means,covs,anchor,pooled):
    # Independent Cholesky half-distance and direct quadratic form for EVERY
    # candidate class pair. Geometry uses SVD rank on selected centered samples.
    distances=[];nearest=[];maxdiff=0.
    for i,mu in enumerate(means):
        c=covs[0 if pooled else i];reg=.9*(c+c.T)/2+.1*anchor*np.eye(len(c))
        others=np.array([j for j in range(len(means)) if j!=i]);delta=(mu-means[others]).T
        z=np.linalg.solve(np.linalg.cholesky(reg),delta);ds=.5*np.linalg.norm(z,axis=0)
        q=np.sum(delta*np.linalg.solve(reg,delta),axis=0);assert q.min()>-1e-10
        oracle=.5*np.sqrt(np.maximum(q,0));relative=float(np.max(abs(ds-oracle)/np.maximum(ds,1e-12)))
        np.testing.assert_allclose(ds,oracle,rtol=1e-8,atol=1e-10);maxdiff=max(maxdiff,relative)
        j=int(np.argmin(ds));distances.append(float(ds[j]));nearest.append(int(others[j]))
    return float(np.mean(distances)),distances,nearest,maxdiff
