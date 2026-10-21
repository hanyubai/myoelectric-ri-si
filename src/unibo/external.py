"""UniBo-INAIL label partition and pure array recognizer."""
import numpy as np
from src.core import metric_definitions as metric
LABELS=(2,3,4,5,6)
GRID=(0.,.2,.4,.6,.8,1.)
RHOS=(.05,.1,.2)
VARIANTS=('SP','SC','TP','TC')

def runs(y):
    edges=np.flatnonzero(np.r_[True,y[1:]!=y[:-1],True])
    return [(int(b),int(e),int(y[b])) for b,e in zip(edges[:-1],edges[1:])]

def build_rows(y,counter):
    rows=[];segments=[]
    for label in LABELS:
        found=[(b,e) for b,e,c in runs(y) if c==label]
        assert len(found)>=9
        for rep,(b,e) in enumerate(found,1):
            assert np.all(counter[b:e]==rep)
            segments.append(dict(class_label=label,repetition=rep,start=b,end=e,length_samples=e-b,used=rep<=9))
            if rep>9:continue
            assert e-b>=500,('less than 1s',label,rep,e-b)
            start=b+(e-b-500)//2
            rows.extend((t,t+125,label,rep) for t in range(start,start+500-125+1,25))
    rows=np.array(rows,dtype=np.int64);assert rows.shape==(720,4)
    return rows,segments

def partition(rows,rep):
    cal=np.flatnonzero(rows[:,3]==rep);test=np.flatnonzero(rows[:,3]>=4);halves=[]
    for half in (0,1):
        ids=[]
        for c in LABELS:
            ii=np.flatnonzero((rows[:,2]==c)&(rows[:,3]==rep));start=rows[ii,0].min()+half*250
            ids.extend(ii[(rows[ii,0]>=start)&(rows[ii,1]<=start+250)].tolist())
        halves.append(np.array(ids))
    assert len(cal)==80 and len(test)==480 and all(len(x)==30 for x in halves)
    for i in halves[0]:assert all(rows[i,1]<=rows[j,0] or rows[j,1]<=rows[i,0] for j in halves[1])
    for i in cal:assert all(rows[i,1]<=rows[j,0] or rows[j,1]<=rows[i,0] for j in test)
    return cal,halves,test

def stats(x,y):
    assert set(np.unique(y))==set(LABELS)
    return np.array([x[y==c].mean(0) for c in LABELS]),np.array([metric.covariance(x[y==c]) for c in LABELS])

def error(y,pred):return float(np.mean([np.mean(pred[y==c]!=c) for c in LABELS]))

def parameters(src,tar,tau,lam,anchor,oracle=False):
    means=(1-tau)*src[0]+tau*tar[0];cov=metric.regularize(((1-lam)*src[1]+lam*tar[1]).mean(0),anchor)
    if oracle:weights=np.linalg.solve(cov,means.T)
    else:
        ch=np.linalg.cholesky(cov);weights=np.linalg.solve(ch.T,np.linalg.solve(ch,means.T))
    intercept=-.5*np.sum(means*weights.T,axis=1)+np.log(1/len(LABELS))
    return means,cov,weights,intercept

def predict(x,p):return np.array(LABELS)[np.argmax(x@p[2]+p[3],axis=1)]

def fit(source_x,source_y,cal_x,cal_y,blocks,oracle=False):
    # No test data accepted. Scaling is fitted on historical source only.
    scaling=metric.source_scaling(source_x);z=metric.apply_scaling(source_x,scaling);zt=metric.apply_scaling(cal_x,scaling)
    src=stats(z,source_y);tar=stats(zt,cal_y);anchor=max(float(np.trace(src[1].mean(0))/z.shape[1]),1e-12)
    errors=[]
    for k in (0,1):
        train,val=blocks[k],blocks[1-k];small=stats(zt[train],cal_y[train])
        errors.append([error(cal_y[val],predict(zt[val],parameters(src,small,t,l,anchor,oracle))) for t in GRID for l in GRID])
    avg=np.mean(errors,axis=0);best=int(np.argmin(avg));tau=GRID[best//6];lam=GRID[best%6]
    p=parameters(src,tar,tau,lam,anchor,oracle)
    return scaling,p,dict(tau=tau,lam=lam,selected_grid_index=best,grid_errors=errors,mean_grid_errors=avg.tolist(),source_anchor=anchor,retained_dimensions=int(z.shape[1]),retained_indices=np.flatnonzero(scaling['keep']).tolist(),test_used_for_fit=False),src,tar
