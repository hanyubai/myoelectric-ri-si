"""Raw decoder and pure array recognizer. fit() never accepts test arrays."""
import re
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from src.grabmyo.common import LABELS,KEEP,GRID,metric

def decode(base):
    lines=base.with_suffix('.hea').read_text().splitlines();first=lines[0].split()
    assert first[0]==base.name and list(map(int,first[1:]))==[32,2048,10240]
    gains=[];bias=[];names=[]
    for line in lines[1:]:
        a=line.split();m=re.fullmatch(r'([\d.Ee+\-]+)\((-?\d+)\)/mV',a[2]);assert m and a[1]=='16'
        assert a[0]==base.with_suffix('.dat').name
        gains.append(float(m[1]));bias.append(int(m[2]));names.append(a[-1])
    assert [names[i] for i in KEEP]==[f'F{i}' for i in range(1,17)]+[f'W{i}' for i in range(1,13)]
    digital=np.fromfile(base.with_suffix('.dat'),dtype='<i2').reshape(10240,32)
    assert not np.any(digital[:,KEEP]==-32768)
    physical=(digital[:,KEEP].astype(float)-np.array(bias)[KEEP])/np.array(gains)[KEEP]
    assert np.isfinite(physical).all()
    return physical

def td5_batch(waves):
    assert waves.ndim==3 and waves.shape[1:]==(512,28)
    left=waves[:,:-2];middle=waves[:,1:-1];right=waves[:,2:]
    mav=np.abs(waves).mean(1);wl=np.abs(np.diff(waves,axis=1)).sum(1);var=waves.var(1,ddof=1)
    ssc=(((middle>left)&(middle>right))|((middle<left)&(middle<right))).sum(1)
    zc=(((waves[:,:-1]>0)&(waves[:,1:]<0))|((waves[:,:-1]<0)&(waves[:,1:]>0))).sum(1)
    result=np.stack([mav,wl,var,ssc,zc],axis=2).reshape(len(waves),140)
    assert np.isfinite(result).all();return result

def stats(x,y):
    assert set(np.unique(y))==set(LABELS)
    return np.array([x[y==c].mean(0) for c in LABELS]),np.array([metric.covariance(x[y==c]) for c in LABELS])
def error(y,p):return float(np.mean([np.mean(p[y==c]!=c) for c in LABELS]))
def regularize(c,anchor,rho=.1):return (1-rho)*(c+c.T)/2+rho*anchor*np.eye(len(c))
def solve(c,rhs,oracle=False):
    return np.linalg.solve(c,rhs) if oracle else cho_solve(cho_factor(c,lower=True,check_finite=False),rhs,check_finite=False)
def parameters(src,tar,tau,lam,anchor,oracle=False):
    means=(1-tau)*src[0]+tau*tar[0];cov=regularize(((1-lam)*src[1]+lam*tar[1]).mean(0),anchor)
    weights=solve(cov,means.T,oracle);intercept=-.5*np.sum(means*weights.T,axis=1)+np.log(1/16)
    return means,cov,weights,intercept
def predict(x,p):return LABELS[np.argmax(x@p[2]+p[3],axis=1)]

def grid_errors(src,tar,x,y,anchor,oracle=False):
    errors=np.empty((6,6))
    if oracle:
        # Separate direct solve at each of the 36 parameter combinations.
        for i,tau in enumerate(GRID):
            for j,lam in enumerate(GRID):errors[i,j]=error(y,predict(x,parameters(src,tar,tau,lam,anchor,True)))
    else:
        means=np.array([(1-t)*src[0]+t*tar[0] for t in GRID])
        for j,lam in enumerate(GRID):
            c=regularize(((1-lam)*src[1]+lam*tar[1]).mean(0),anchor)
            weights=solve(c,means.reshape(-1,means.shape[-1]).T).T.reshape(means.shape)
            intercept=-.5*np.sum(means*weights,axis=2)+np.log(1/16)
            scores=np.einsum('nd,tcd->tnc',x,weights)+intercept[:,None,:]
            pred=LABELS[scores.argmax(2)]
            for i in range(6):errors[i,j]=error(y,pred[i])
    return errors.ravel()

def fit(source_x,source_y,cal_x,cal_y,blocks,oracle=False):
    scaling=metric.source_scaling(source_x);z=metric.apply_scaling(source_x,scaling);t=metric.apply_scaling(cal_x,scaling)
    src=stats(z,source_y);tar=stats(t,cal_y);anchor=max(float(np.trace(src[1].mean(0))/z.shape[1]),1e-12)
    errors=[]
    for k in (0,1):
        train=blocks[k];val=blocks[1-k];small=stats(t[train],cal_y[train])
        errors.append(grid_errors(src,small,t[val],cal_y[val],anchor,oracle))
    avg=np.mean(errors,axis=0);best=int(np.argmin(avg));tau=GRID[best//6];lam=GRID[best%6]
    p=parameters(src,tar,tau,lam,anchor,oracle)
    audit=dict(tau=tau,lam=lam,selected_grid_index=best,grid_errors=np.asarray(errors).tolist(),mean_grid_errors=avg.tolist(),source_anchor=anchor,retained_dimensions=int(z.shape[1]),retained_indices=np.flatnonzero(scaling['keep']).tolist(),test_used_for_fit=False)
    return scaling,p,audit,src,tar

def distance_indices(means,covs,anchor,rho,pooled,geometry=False):
    distances=[];nearest=[];checks=[];geometries=[]
    eigen_cache={}
    for i,mu in enumerate(means):
        key=0 if pooled else i;c=covs[key];reg=regularize(c,anchor,rho)
        others=np.array([j for j in range(len(means)) if j!=i]);delta=(mu-means[others]).T
        l=np.linalg.cholesky(reg);z=np.linalg.solve(l,delta);ds=.5*np.linalg.norm(z,axis=0)
        inv=np.linalg.solve(reg,delta);q=np.sum(delta*inv,axis=0);assert q.min()>-1e-10
        oracle=.5*np.sqrt(np.maximum(q,0));relative=float(np.max(abs(ds-oracle)/np.maximum(ds,1e-12)))
        if key not in eigen_cache:eigen_cache[key]=np.linalg.eigh((c+c.T)/2)
        e,v=eigen_cache[key];condition=float(((1-rho)*e[-1]+rho*anchor)/((1-rho)*e[0]+rho*anchor))
        bound=min(1e-5,max(1e-10,100*np.finfo(float).eps*condition));assert relative<=bound,(relative,bound)
        j=int(np.argmin(ds));nearest.append(int(others[j]));distances.append(float(ds[j]));checks.append(relative)
        if geometry:
            tol=len(c)*np.finfo(float).eps*max(float(max(abs(e))),1e-300)
            terms=(v.T@delta[:,j])**2/((1-rho)*e+rho*anchor)
            fraction=float(terms[e<=tol].sum()/terms.sum()) if terms.sum()>0 else 0.
            geometries.append(dict(class_label=int(LABELS[i]),dimension=len(c),raw_rank=int((e>tol).sum()),null_fraction=fraction,nearest_other_label=int(LABELS[others[j]]),half_distance=float(ds[j])))
    return float(np.mean(distances)),distances,nearest,max(checks),geometries

def ri_value(src,tar,anchor):
    values=[];checks=[]
    for s,t,c in zip(src[0],tar[0],src[1]):
        reg=regularize(c,anchor);d=s-t
        v=.5*np.linalg.norm(np.linalg.solve(np.linalg.cholesky(reg),d))
        q=.5*np.sqrt(max(float(d@np.linalg.solve(reg,d)),0))
        np.testing.assert_allclose(v,q,rtol=1e-8,atol=1e-10);values.append(v);checks.append(abs(v-q))
    return float(np.mean(values)),float(max(checks))
