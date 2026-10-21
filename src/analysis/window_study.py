"""Target-covariance W1/W2/W3 controls with full target means retained."""
import numpy as np
from src.analysis import covariance_study as prev
W2=np.floor(np.arange(16)*35/15+.5).astype(int)

def select(one,two):
    assert len(one)==16 and len(two)==36
    lookup={tuple(row[:4]):i for i,row in enumerate(two)}
    w1=np.array([lookup[tuple(row[:4])] for row in one])
    assert np.array_equal(w1,np.arange(10,26))
    assert len(np.unique(W2))==16 and W2[0]==0 and W2[-1]==35
    return {'W1':w1,'W2':W2.copy(),'W3':np.arange(36)}

def group_cov(groups,variant):
    covs=[prev.cov(x) for x in groups]
    if variant=='TP':return [np.mean(covs,axis=0)]
    assert variant=='TC';return covs

def svd_null_fraction(groups,variant,i,delta,anchor,tolerance):
    if variant=='TC':
        x=groups[i];factor=(x-x.mean(0))/np.sqrt(len(x)-1)
    else:
        factor=np.vstack([(x-x.mean(0))/np.sqrt(len(groups)*(len(x)-1)) for x in groups])
    _,s,vh=np.linalg.svd(factor,full_matrices=True)
    eig=np.zeros(vh.shape[0]);eig[:len(s)]=s*s
    null=eig<=tolerance
    terms=(vh@delta)**2/(.9*eig+.1*anchor)
    q=None if terms.sum()==0 else float(terms[null].sum()/terms.sum())
    return int((~null).sum()),q
