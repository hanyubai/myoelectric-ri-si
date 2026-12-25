"""Revision analyses on the scalar tables of hanyubai/myoelectric-ri-si.
Usage: python revision_analyses.py --data REPO/data --out OUT [--unibo-work OUT/UniBo/paired]
Same weighting, ridge, alpha grid, tie rule, clipping and bootstrap seed as the published pipeline."""
import argparse, csv, json, itertools
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

ALPHAS = np.array([.01, .1, 1., 10., 100.]); SEED = 20261017; VARS = ['SP','SC','TP','TC']
MODELS = {'B0':(), 'B1':('gap','cnt'), 'B2':('gap','cnt','si'), 'B3':('gap','cnt','ri'), 'B4':('gap','cnt','si','ri'),
          'B5':('ri',), 'B6':('si',), 'B7':('si','ri')}
EXTRA = {'gap':('gap',), 'cnt':('cnt',), 'gap+SI':('gap','si'), 'cnt+SI':('cnt','si'),
         'gap+SI+RI':('gap','si','ri'), 'cnt+SI+RI':('cnt','si','ri')}

def read(p): return list(csv.DictReader(open(p, encoding='utf-8-sig')))
def write(p, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p,'w',newline='',encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
def ci(v, n=5000):
    v = np.asarray(v, float); rng = np.random.default_rng(SEED)
    q = np.quantile(v[rng.integers(0, len(v), (n, len(v)))].mean(1), [.025,.975])
    return float(v.mean()), float(q[0]), float(q[1])

class Cond:
    """One dataset x budget x SI-definition table with participant sufficient statistics."""
    def __init__(self, rows):
        rows = sorted(rows, key=lambda r:(int(r['subject']), r['target_session'], int(r['unit'].split('_R')[1].split('_')[0])))
        self.rows = rows
        self.s = np.array([int(r['subject']) for r in rows]); self.t = np.array([r['target_session'] for r in rows])
        self.y = np.array([float(r['lda_error']) for r in rows])
        self.f = dict(gap=np.array([float(r['mean_day_gap']) for r in rows]),
                      cnt=np.log1p([float(r['source_windows']) for r in rows]),
                      si=np.log1p([float(r['si_value']) for r in rows]),
                      ri=np.log1p([float(r['ri_mean']) for r in rows]))
        if 'cv' in rows[0]: self.f['cv'] = np.array([float(r['cv']) for r in rows])
        self.people = [int(p) for p in sorted(set(self.s))]
        self.idx = {p:np.flatnonzero(self.s==p) for p in self.people}
        self.w = np.zeros(len(rows))
        for p,i in self.idx.items():
            c = Counter(self.t[i]); self.w[i] = [1/(len(c)*c[x]) for x in self.t[i]]
        self.cache = {}
    def stats(self, spec):
        """Per-participant sufficient statistics (features centred on the grand mean for numerical accuracy)."""
        if spec not in self.cache:
            X = np.column_stack([self.f[k] for k in spec]); off = X.mean(0); Z = X-off
            S1 = np.array([self.w[i]@Z[i] for i in self.idx.values()])
            S2 = np.array([Z[i].T@(self.w[i][:,None]*Z[i]) for i in self.idx.values()])
            Sy = np.array([self.w[i]@self.y[i] for i in self.idx.values()])
            Sxy = np.array([Z[i].T@(self.w[i]*self.y[i]) for i in self.idx.values()])
            lo = np.array([X[i].min(0) for i in self.idx.values()]); hi = np.array([X[i].max(0) for i in self.idx.values()])
            self.cache[spec] = (X, Z, off, S1, S2, Sy, Sxy, lo, hi)
        return self.cache[spec]
    def fit(self, spec, W):
        """W: (folds, participants) multiplicities. Returns coef (folds,5,d), intercept (folds,5) on the centred scale."""
        X,Z,off,S1,S2,Sy,Sxy,lo,hi = self.stats(spec); d = X.shape[1]
        V = W/W.sum(1,keepdims=True); m1 = V@S1; ym = V@Sy
        C = np.tensordot(V,S2,1) - m1[:,:,None]*m1[:,None,:]; cxy = V@Sxy - m1*ym[:,None]
        on = (W>0)[:,:,None]
        keep = np.where(on,hi[None],-np.inf).max(1) > np.where(on,lo[None],np.inf).min(1)
        sd = np.where(keep, np.sqrt(np.clip(np.diagonal(C,axis1=1,axis2=2),1e-300,None)), 1.0)
        k2 = keep[:,:,None]&keep[:,None,:]
        G = np.where(k2, C/(sd[:,:,None]*sd[:,None,:]), 0.0); r = np.where(keep, cxy/sd, 0.0)
        A = G[:,None,:,:] + ALPHAS[None,:,None,None]*np.eye(d)
        coef = np.linalg.solve(A, np.broadcast_to(r[:,None,:,None],(len(W),5,d,1)))[...,0]/sd[:,None,:]
        return coef, ym[:,None]-np.einsum('fad,fd->fa',coef,m1)
    def predict_all(self, spec, coef, b):
        Z = self.stats(spec)[1]; return np.clip(Z@coef.T+b, 0, 1)
    def mae_person(self, pred, p):
        i = self.idx[p]; return float(self.w[i]@np.abs(pred[i]-self.y[i]))*100
    def nested(self, specs, mult=None, held_sets=None):
        """Nested participant CV. specs: list of candidate feature tuples (selected in the inner loop together with alpha).
        Returns predictions and per-outer-fold choices."""
        mult = mult or {p:1 for p in self.people}; people = sorted(mult)
        held_sets = held_sets or [(p,) for p in people]
        pred = np.full(len(self.y), np.nan); choices = []
        P_ = self.people; pos = {p:j for j,p in enumerate(P_)}
        mvec = np.array([mult.get(p,0) for p in P_], float)
        ybar = np.array([self.w[self.idx[p]]@self.y[self.idx[p]] for p in P_])
        owner = np.array([pos[p] for p in self.s]); OH = np.zeros((len(P_),len(self.y)))
        OH[owner, np.arange(len(self.y))] = self.w
        for held in held_sets:
            train = [p for p in people if p not in held]
            test = np.concatenate([self.idx[p] for p in held])
            wt = mvec.copy(); wt[[pos[p] for p in held]] = 0
            if specs == [()]:
                pred[test] = wt@ybar/wt.sum(); continue
            W = np.tile(wt,(len(train),1)); vi = [pos[v] for v in train]; W[np.arange(len(train)), vi] = 0
            best = None
            for si_,spec in enumerate(specs):
                coef,b = self.fit(spec, W)                       # folds x 5 x d
                Z = self.stats(spec)[1]
                err = np.zeros(5)
                for f,v in enumerate(train):
                    i = self.idx[v]; q = np.clip(Z[i]@coef[f].T+b[f], 0, 1)
                    err += mvec[pos[v]]*(self.w[i]@np.abs(q-self.y[i,None]))
                err /= mvec[vi].sum()
                k = min(range(5), key=lambda k:(err[k], -ALPHAS[k]))
                if best is None or err[k] < best[0]: best = (err[k], si_, k)
            _, si_, k = best; spec = specs[si_]
            coef,b = self.fit(spec, wt[None])
            pred[test] = np.clip(self.stats(spec)[1][test]@coef[0,k]+b[0,k], 0, 1)
            choices.append(dict(held=held, spec=si_, alpha=float(ALPHAS[k])))
        return pred, choices

def per(c, pred): return np.array([c.mae_person(pred,p) for p in c.people])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--unibo-work'); ap.add_argument('--reps', type=int, default=2000); ap.add_argument('--reps-large', type=int, default=500); ap.add_argument('--partitions', type=int, default=200)
    a = ap.parse_args(); data = Path(a.data); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    allrows = [r for r in read(data/'risk_inputs.csv') if float(r['rho'])==.1]
    groups = defaultdict(list)
    for r in allrows: groups[r['dataset'], int(float(r['budget_seconds'])), r['variant']].append(r)
    C = {k:Cond(v) for k,v in sorted(groups.items())}
    ref = {(r['dataset'],int(r['budget_s']),r['SI'],r['model']):float(r['MAE_pp']) for r in read(data/'reference/main_mae.csv')}
    P = {}; M = {}; alpha = []; worst = 0
    for key,c in C.items():
        for name,spec in {**MODELS, **EXTRA}.items():
            P[key,name], ch = c.nested([spec]); M[key,name] = per(c, P[key,name])
            alpha += [dict(dataset=key[0],budget=key[1],SI=key[2],model=name,held=x['held'][0],alpha=x['alpha']) for x in ch]
            if name in MODELS: worst = max(worst, abs(M[key,name].mean()-ref[(*key,name)]))
    print('max |MAE - published reference| (pp):', worst); assert worst < 1e-7
    # 1. model MAEs and contrasts
    write(out/'all_model_mae.csv', [dict(dataset=k[0],budget=k[1],SI=k[2],model=n,MAE_pp=float(v.mean())) for (k,n),v in M.items()])
    pairs = [('H: B1-B3','B1','B3'),('SI: B6-B7','B6','B7'),('H+SI: B2-B4','B2','B4'),('mean: B0-B5','B0','B5'),
             ('B0-B4','B0','B4'),('B0-B6','B0','B6'),('B0-B7','B0','B7'),('B4-B7','B4','B7'),('B6-B7','B6','B7'),
             ('B0-B2','B0','B2'),('gap+SI: add RI','gap+SI','gap+SI+RI'),('cnt+SI: add RI','cnt+SI','cnt+SI+RI')]
    rows = []
    for k in C:
        for label,l,r in pairs:
            d = M[k,l]-M[k,r]; e,lo,hi = ci(d)
            rows.append(dict(dataset=k[0],budget=k[1],SI=k[2],contrast=label,estimate=e,lo=lo,hi=hi,n_positive=int((d>0).sum()),n=len(d)))
    write(out/'contrasts.csv', rows); write(out/'alpha_by_fold.csv', alpha)
    cnt = Counter((x['dataset'],x['budget'],x['SI'],x['model'],x['alpha']) for x in alpha)
    write(out/'alpha_distribution.csv', [dict(dataset=d,budget=b,SI=v,model=m,**{f'alpha_{al:g}':cnt[d,b,v,m,al] for al in ALPHAS})
                                        for (d,b,v),m in itertools.product(C, [n for n in MODELS if n!='B0']+list(EXTRA))])
    # 2. predictor relationships (equal participant weighting)
    def wcorr(x,y,w):
        w = w/w.sum(); x = x-w@x; y = y-w@y; d = np.sqrt((w@x**2)*(w@y**2)); return float(w@(x*y)/d) if d>1e-12 else float('nan')
    rows = []
    for k,c in C.items():
        names = ['gap','cnt','ri','si','error']; V = dict(c.f, error=c.y)
        within = {n:V[n].astype(float).copy() for n in names}; between = {n:[] for n in names}
        for p,i in c.idx.items():
            for n in names:
                m = c.w[i]@V[n][i]; within[n][i] -= m; between[n].append(m)
        for x,y in itertools.combinations(names,2):
            rows.append(dict(dataset=k[0],budget=k[1],SI=k[2],x=x,y=y,pooled=wcorr(V[x],V[y],c.w),
                             within=wcorr(within[x],within[y],c.w),between=wcorr(np.array(between[x]),np.array(between[y]),np.ones(len(c.people)))))
    write(out/'correlations.csv', rows)
    # 3. participant-level influence
    rows = []
    for k,c in C.items():
        if k[1]!=1: continue
        for j,p in enumerate(c.people):
            i = c.idx[p]; w = c.w[i]
            pred, _ = None, None
            sub = {q:1 for q in c.people if q!=p}
            p2,_ = c.nested([MODELS['B2']], sub); p4,_ = c.nested([MODELS['B4']], sub)
            dele = np.mean([c.mae_person(p2,q)-c.mae_person(p4,q) for q in sub])
            rows.append(dict(dataset=k[0],SI=k[2],participant=p,error_mean=float(w@c.y[i])*100,
                error_min=float(c.y[i].min())*100,error_max=float(c.y[i].max())*100,
                RI=float(w@np.expm1(c.f['ri'][i])),SI_value=float(w@np.expm1(c.f['si'][i])),
                B0=M[k,'B0'][j],B2=M[k,'B2'][j],B4=M[k,'B4'][j],delta=M[k,'B2'][j]-M[k,'B4'][j],
                resid_B2=float(w@(P[k,'B2'][i]-c.y[i]))*100,resid_B4=float(w@(P[k,'B4'][i]-c.y[i]))*100,delta_without=float(dele)))
    write(out/'participant_influence.csv', rows)
    # 4. predicted vs observed
    rows = []; bins = []
    for k,c in C.items():
        if k[1]!=1: continue
        w = c.w/c.w.sum(); order = np.argsort(c.y,kind='stable'); cum = np.cumsum(w[order]); t2 = c.y[order][np.searchsorted(cum,2/3)]
        hard = c.y > t2
        for m in ['B0','B2','B4','B6','B7']:
            q = P[k,m]; vq = w@(q-w@q)**2; vy = w@(c.y-w@c.y)**2; cov = w@((q-w@q)*(c.y-w@c.y))
            rows.append(dict(dataset=k[0],SI=k[2],model=m,MAE=float(w@abs(q-c.y))*100,bias=float(w@(q-c.y))*100,
                slope_obs_on_pred=float(cov/vq) if vq>1e-4*vy else float('nan'), r=float(cov/np.sqrt(vq*vy)) if vq>1e-12 else float('nan'),
                hard_threshold=float(t2)*100, hard_units=int(hard.sum()), hard_observed=float(w[hard]@c.y[hard]/w[hard].sum())*100,
                hard_predicted=float(w[hard]@q[hard]/w[hard].sum())*100, hard_bias=float(w[hard]@(q-c.y)[hard]/w[hard].sum())*100,
                hard_under_fraction=float(w[hard]@(q<c.y)[hard]/w[hard].sum()), pred_sd=float(np.sqrt(vq))*100, obs_sd=float(np.sqrt(vy))*100))
        for m in ['B0','B2','B4','B6','B7']:
            for u,r in enumerate(c.rows):
                bins.append(dict(dataset=k[0],SI=k[2],model=m,unit=r['unit'],subject=int(c.s[u]),observed=c.y[u]*100,predicted=P[k,m][u]*100))
    write(out/'calibration_summary.csv', rows); write(out/'predictions_1s.csv', bins)
    # 5. SI definition chosen inside the inner loop
    rows = []
    for ds,b in sorted({(k[0],k[1]) for k in C}):
        c0 = C[ds,b,'SP']
        for j,v in enumerate(VARS):
            assert [r['unit'] for r in C[ds,b,v].rows] == [r['unit'] for r in c0.rows]
            c0.f['si_'+v] = C[ds,b,v].f['si']
        res = {}; sel = {}
        for m in ['B2','B4','B6','B7']:
            specs = [tuple('si_'+v if x=='si' else x for x in MODELS[m]) for v in VARS]
            q,ch = c0.nested(specs); res[m] = per(c0,q); sel[m] = Counter(VARS[x['spec']] for x in ch)
        b0 = M[(ds,b,'SP'),'B0']
        for label,v in [('delta_B2_B4',res['B2']-res['B4']),('delta_B6_B7',res['B6']-res['B7']),('A0_B0_B4',b0-res['B4']),('B0_B7',b0-res['B7']),('B0_B2',b0-res['B2'])]:
            e,lo,hi = ci(v); rows.append(dict(dataset=ds,budget=b,quantity=label,estimate=e,lo=lo,hi=hi))
        for m in res:
            rows.append(dict(dataset=ds,budget=b,quantity='MAE_'+m,estimate=float(res[m].mean()),selected=json.dumps(dict(sel[m]))))
    write(out/'inner_SI_selection.csv', rows)
    # 6. repeated grouped 5-fold CV and full-refit participant bootstrap (1 s)
    rows = []
    for k,c in C.items():
        if k[1]!=1: continue
        n = len(c.people)
        for scheme,reps in [('grouped_5fold',a.partitions),('refit_bootstrap',a.reps if n<=15 else a.reps_large)]:
            rng = np.random.default_rng(SEED); vals = defaultdict(list)
            for _ in range(reps):
                if scheme=='grouped_5fold':
                    perm = rng.permutation(c.people); held = [tuple(sorted(int(x) for x in f)) for f in np.array_split(perm,5)]; mult = {p:1 for p in c.people}
                else:
                    draw = Counter(int(c.people[i]) for i in rng.integers(0,n,n))
                    while len(draw)<3: draw = Counter(int(c.people[i]) for i in rng.integers(0,n,n))
                    mult = dict(draw); held = None
                res = {}
                for m in ['B0','B2','B4','B6','B7']:
                    q,_ = c.nested([MODELS[m]], mult, held)
                    res[m] = sum(mult[p]*c.mae_person(q,p) for p in mult)/sum(mult.values())
                for label,l,r in [('B2-B4','B2','B4'),('B0-B4','B0','B4'),('B6-B7','B6','B7'),('B0-B7','B0','B7'),('B4-B7','B4','B7'),('B0-B2','B0','B2')]:
                    vals[label].append(res[l]-res[r])
            for label,v in vals.items():
                v = np.array(v); rows.append(dict(dataset=k[0],SI=k[2],scheme=scheme,contrast=label,replicates=len(v),
                    mean=float(v.mean()),median=float(np.median(v)),p2_5=float(np.quantile(v,.025)),p97_5=float(np.quantile(v,.975)),frac_positive=float((v>0).mean())))
        write(out/'resampling.csv', rows); print('resampled', k, flush=True)
    # 7. exploratory cross-dataset coefficient transfer (1 s)
    rows = []
    for v in VARS:
        for src in ['DB6','GRABMyo','UniBo']:
            cs = C[src,1,v]
            for m in ['B2','B4','B5','B6','B7']:
                spec = MODELS[m]; _,ch = cs.nested([spec])
                al = Counter(x['alpha'] for x in ch).most_common(1)[0][0]; k = list(ALPHAS).index(al)
                coef,b = cs.fit(spec, np.ones((1,len(cs.people)))); coef,b = coef[0], b[0]; off = cs.stats(spec)[2]
                for tgt in ['DB6','GRABMyo','UniBo']:
                    if tgt==src: continue
                    ct = C[tgt,1,v]; q = np.clip((ct.stats(spec)[0]-off)@coef[k]+b[k],0,1); d = per(ct,q); b0 = M[(tgt,1,v),'B0']
                    e,lo,hi = ci(b0-d)
                    rows.append(dict(source=src,target=tgt,SI=v,model=m,MAE=float(d.mean()),target_B0=float(b0.mean()),target_within=float(M[(tgt,1,v),m].mean()),B0_minus_transfer=e,lo=lo,hi=hi))
    write(out/'transfer.csv', rows)
    # 8. calibration-validation error as predictor (1 s common-test protocols)
    orig = {r['unit']:r for r in read(data/'db6_original_inputs.csv')}
    cvmap = {'DB6':{u:float(r['lda_calibration_cv_error']) for u,r in orig.items()}}
    if a.unibo_work:
        d = {}
        for f in (Path(a.unibo_work)/'models').glob('*_audit.json'):
            j = json.loads(f.read_text()); d[j['unit']] = j['fit']['mean_grid_errors'][j['fit']['selected_grid_index']]
        cvmap['UniBo'] = d
    CVM = {'CV':('cv',),'CV+SI':('cv','si'),'CV+RI':('cv','ri'),'CV+SI+RI':('cv','si','ri'),
           'H+CV':('gap','cnt','cv'),'H+SI+CV':('gap','cnt','si','cv'),'H+SI+CV+RI':('gap','cnt','si','cv','ri')}
    rows = []; summ = []
    for ds,m in cvmap.items():
        for v in VARS:
            rr = [dict(r, cv=m[r['unit']]) for r in groups[ds,1,v]]
            c = Cond(rr); res = {n:per(c, c.nested([s])[0]) for n,s in CVM.items()}; b0 = M[(ds,1,v),'B0']
            w = c.w/c.w.sum(); x = c.f['cv']; r_ = float(w@((x-w@x)*(c.y-w@c.y))/np.sqrt((w@(x-w@x)**2)*(w@(c.y-w@c.y)**2)))
            summ.append(dict(dataset=ds,SI=v,cv_mean=float(w@x)*100,test_error_mean=float(w@c.y)*100,pearson_cv_test=r_))
            for n,val in res.items(): rows.append(dict(dataset=ds,SI=v,quantity='MAE '+n,estimate=float(val.mean())))
            for label,val in [('RI added to CV',res['CV']-res['CV+RI']),('RI added to CV+SI',res['CV+SI']-res['CV+SI+RI']),
                              ('RI added to H+SI+CV',res['H+SI+CV']-res['H+SI+CV+RI']),('B0 minus CV',b0-res['CV']),
                              ('B0 minus CV+SI+RI',b0-res['CV+SI+RI']),('CV minus CV+SI+RI',res['CV']-res['CV+SI+RI'])]:
                e,lo,hi = ci(val); rows.append(dict(dataset=ds,SI=v,quantity=label,estimate=e,lo=lo,hi=hi))
    write(out/'calibration_validation_error.csv', rows); write(out/'cv_summary.csv', summ)
    print('done')
if __name__=='__main__': main()
