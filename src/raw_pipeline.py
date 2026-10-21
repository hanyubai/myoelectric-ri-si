"""Raw-data adapters using the published study's unchanged numerical functions."""
from pathlib import Path
from collections import defaultdict
import json,re
import numpy as np
from scipy.io import loadmat
from src.interfaces import write_csv,write_json,sha,calibration_rep,source_order
from src.core import metric_definitions as metric
from src.db6 import indices as dbidx,recognizers as dbrec
from src.budget import budget_indices as bi
from src.budget.protocol import load_protocol,validate_index_contract,rows_digest
from src.budget.budget_recognizer import FeatureCache,build_fit_inputs,fit_budget_recognizer
from src.unibo import external as unibo
from src.grabmyo import build_protocol as grabidx,adapter as grab
from src.analysis.covariance_study import si
from src.matching.matched import selection,SUB16,covariance

LABELS={'DB6':np.array(dbidx.LABELS),'GRABMyo':np.arange(1,17),'UniBo':np.array(unibo.LABELS)}
COUNTS={'DB6':360,'GRABMyo':516,'UniBo':126}

def npz_read(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}

def save_npz(path,**kw):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**kw)

def raw_path(root,ds,name):
    if ds=='UniBo':
        s,d=map(int,re.fullmatch(r'U(\d+)_D(\d+)_P1',name).groups())
        return root/'data'/f'user_{s}_day_{d}_posture_1.mat'
    raise ValueError('raw_path only applies to UniBo')

def db_files(root):
    found={}
    for p in root.rglob('S*_D*_T*.mat'):
        if not re.fullmatch(r'S\d+_D\d+_T[12]',p.stem):continue
        if p.stem in found:raise ValueError(f'Duplicate DB6 recording: {p.stem}')
        found[p.stem]=p
    return found

def normalize_root(root,ds):
    root=Path(root).expanduser().resolve()
    if not root.is_dir():raise FileNotFoundError(f'{ds} raw-data folder does not exist')
    if ds=='UniBo' and root.name=='data':root=root.parent
    if ds=='UniBo' and not (root/'data').is_dir():raise ValueError('UniBo root must contain data/user_1_day_1_posture_1.mat')
    if ds=='GRABMyo' and not (root/'Session1').is_dir():raise ValueError('GRABMyo root must contain Session1, Session2 and Session3')
    return root

def generate_indices(work,root,ds,protocol,subject=None):
    directory=work/'indices'
    if directory.exists() and any(directory.iterdir()):raise FileExistsError('Indices already exist; use a new output root or check-indices')
    if protocol=='original' and ds!='DB6':raise ValueError('The original six-repetition protocol is specific to DB6')
    subjects=[subject] if subject is not None else list(range(1,{'DB6':10,'GRABMyo':43,'UniBo':7}[ds]+1))
    if min(subjects)<1 or max(subjects)>{'DB6':10,'GRABMyo':43,'UniBo':7}[ds]:raise ValueError('Participant outside dataset protocol')
    units=[];files={};sessions=[]
    if ds=='DB6':
        available=db_files(root)
        for s in subjects:
            for day in range(1,6):
                for trial in [1,2]:
                    name=f'S{s}_D{day}_T{trial}'
                    if name in dbidx.EXCLUDED:continue
                    if name not in available:raise FileNotFoundError(f'Missing DB6 file {name}.mat')
                    p=available[name];f=loadmat(p,variable_names=['restimulus','rerepetition','subj','daytesting','time'])
                    for key,want in zip(['subj','daytesting','time'],[s,day,trial]):
                        a=np.asarray(f[key]).ravel()
                        if a.size!=1 or a[0]!=want:raise ValueError(f'{name}: metadata mismatch {key}')
                    if protocol=='paired':
                        spans,n_samples=bi.segments(f['restimulus'],f['rerepetition'])
                        table=bi.make_index(spans,n_samples,day>=3)
                    else:
                        table=dbidx.make_session_index(f['restimulus'],f['rerepetition'])
                    files[name]=str(p.relative_to(root));sessions.append(name)
                    save_npz(directory/'sessions'/f'{name}.npz',**table)
                    if day<3:continue
                    if protocol=='paired':
                        for rep in bi.CAL_REPS:
                            for budget in [1,2]:
                                u=bi.unit_reference(name,table,rep,budget)
                                u['calibration_half_rows']=[u['calibration_half_0_rows'],u['calibration_half_1_rows']]
                                u['calibration_window_rows_sha256']=rows_digest(table[u['calibration_full_key']][u['calibration_full_rows']])
                                u['test_window_rows_sha256']=rows_digest(table['test_full'][u['test_rows']])
                                units.append(u)
                    else:
                        for rep in dbidx.REPS:
                            split=dbidx.split_unit(table,rep)
                            units.append(dict(unit=f'{name}_R{rep}_B1.0',subject=s,target_session=name,target_day=day,
                                calibration_rep=rep,budget_seconds=1,source_sessions=dbidx.expected_sources(name),
                                source_index_key='full',calibration_full_key='full',calibration_full_rows=split['calibration_full'],
                                calibration_half_key='half',calibration_half_rows=[split['calibration_half_0'],split['calibration_half_1']],
                                test_key='full',test_rows=split['test_full']))
    elif ds=='GRABMyo':
        for s in subjects:
            for day in [1,2,3]:
                name=f'P{s}_S{day}';table=grabidx.make_tables(day>=2);grabidx.check_indices(table)
                sessions.append(name);save_npz(directory/'sessions'/f'{name}.npz',**table)
                for c in range(1,17):
                    for rep in range(1,8):
                        b=grab_record(root,s,day,c,rep)
                        if not b.with_suffix('.hea').is_file() or not b.with_suffix('.dat').is_file():raise FileNotFoundError(f'Missing GRABMyo recording {b.name}')
                if day==1:continue
                for rep in [1,2,3]:
                    for budget in [1,2]:
                        cf=f'calibration_full_{budget}s';ch=f'calibration_half_{budget}s'
                        units.append(dict(unit=f'{name}_R{rep}_B{budget}.0',subject=s,target_session=name,
                            target_day=day,calibration_rep=rep,budget_seconds=budget,
                            source_sessions=[f'P{s}_S{k}' for k in range(1,day)],source_index_key='source_full',
                            calibration_full_key=cf,calibration_full_rows=np.flatnonzero(table[cf][:,3]==rep).tolist(),
                            calibration_half_key=ch,calibration_half_rows=[np.flatnonzero((table[ch][:,3]==rep)&(table[ch][:,4]==k)).tolist() for k in [0,1]],
                            test_key='test_full',test_rows=list(range(len(table['test_full'])))))
    else:
        for s in subjects:
            for day in range(1,9):
                name=f'U{s}_D{day}_P1';p=raw_path(root,ds,name)
                f=loadmat(p,variable_names=['relabel','gestureCounter']);rows,segments=unibo.build_rows(f['relabel'].ravel(),f['gestureCounter'].ravel())
                rows=np.column_stack([rows,np.full(len(rows),-1,dtype=np.int64)])
                save_npz(directory/'sessions'/f'{name}.npz',source_full=rows)
                files[name]=str(p.relative_to(root));sessions.append(name)
                if day<3:continue
                for rep in [1,2,3]:
                    cal,halves,test=unibo.partition(rows,rep)
                    units.append(dict(unit=f'{name}_R{rep}_B1.0',subject=s,target_session=name,target_day=day,
                        calibration_rep=rep,budget_seconds=1,source_sessions=[f'U{s}_D{k}_P1' for k in range(1,day)],
                        source_index_key='source_full',calibration_full_key='source_full',calibration_full_rows=cal.tolist(),
                        calibration_half_key='source_full',calibration_half_rows=[x.tolist() for x in halves],
                        test_key='source_full',test_rows=test.tolist()))
    units.sort(key=lambda u:(u['subject'],u['target_session'],u['calibration_rep'],u['budget_seconds']))
    expected_per={'DB6':36 if protocol=='original' else 36,'GRABMyo':12,'UniBo':18}[ds]
    if len(units)!=len(subjects)*expected_per:raise ValueError('Incorrect protocol unit count')
    cfg=dict(dataset=ds,protocol=protocol,subjects=subjects,labels=LABELS[ds].tolist(),budgets_seconds=[1] if ds=='UniBo' or protocol=='original' else [1,2],
        covariance={'rho':.1},adaptation_grid=list(dbrec.GRID),risk_alphas=[.01,.1,1,10,100],
        raw_files=files,risk_analysis_ids=[f'budget_{b}s_SI_{v}' for b in [1,2] for v in ['source','target_reg']])
    write_json(directory/'protocol.json',cfg);write_json(directory/'units.json',units)
    print(ds,'indices',len(sessions),'sessions',len(units),'units',flush=True)
    check_indices(work,ds,protocol)

def load_units(work):return json.loads((work/'indices/units.json').read_text())

def choose_units(units,args):
    selected=[u for u in units if (not args.budget or u['budget_seconds']==args.budget)
              and (not args.unit or u['unit']==args.unit) and (not args.subject or u['subject']==args.subject)]
    if args.limit:selected=selected[:args.limit]
    if not selected:raise ValueError('No units match the requested selection')
    return selected

def parts(work,u):
    f=npz_read(work/'indices/sessions'/f'{u["target_session"]}.npz')
    return f[u['calibration_full_key']][u['calibration_full_rows']], [f[u['calibration_half_key']][ids] for ids in u['calibration_half_rows']], f[u['test_key']][u['test_rows']]

def check_indices(work,ds,protocol):
    uu=load_units(work)
    for u in uu:
        cal,halves,test=parts(work,u)
        if set(cal[:,2])!=set(LABELS[ds]) or set(test[:,2])!=set(LABELS[ds]):raise ValueError('Missing active classes')
        if set(cal[:,3])!={u['calibration_rep']}:raise ValueError('Mixed calibration repetitions')
        if set(cal[:,3])&set(test[:,3]):raise ValueError('Calibration/test repetition overlap')
        for c in LABELS[ds]:
            a,b=[h[h[:,2]==c] for h in halves]
            if np.any((a[:,0,None]<b[None,:,1])&(b[None,:,0]<a[:,1,None])):raise ValueError('Calibration-half sample overlap')
        if len({x for x in u['source_sessions']})!=len(u['source_sessions']):raise ValueError('Duplicate historical session')
        target_day=u['target_day']
        for name in u['source_sessions']:
            if ds=='DB6':s,d,_=dbidx.identity(name)
            elif ds=='GRABMyo':s,d=map(int,re.fullmatch(r'P(\d+)_S(\d+)',name).groups())
            else:s,d=map(int,re.fullmatch(r'U(\d+)_D(\d+)_P1',name).groups())
            if s!=u['subject'] or d>=target_day:raise ValueError('Source participant/time leakage')
    detail=validate_index_contract(load_protocol(work/'indices')) if ds=='DB6' and protocol=='paired' and len(uu)==360 else None
    write_json(work/'indices/check.json',dict(status='passed',units=len(uu),dataset=ds,protocol=protocol,
        complete=len(uu)==COUNTS[ds],calibration_test_disjoint=True,half_samples_disjoint=True,historical_sources_only=True,db6_complete_contract=detail))
    print(ds,'index contract passed',flush=True)

def grab_record(root,s,d,c,r):
    return root/f'Session{d}'/f'session{d}_participant{s}'/f'session{d}_participant{s}_gesture{c}_trial{r}'

def session_rows(work,name):
    f=npz_read(work/'indices/sessions'/f'{name}.npz')
    tables=[v for k,v in f.items() if k in ['source_full','full','calibration_full_2s']]
    return np.array(sorted({tuple(row) for t in tables for row in t}),dtype=np.int64)

def extract_features(work,root,ds,units):
    cfg=json.loads((work/'indices/protocol.json').read_text())
    sessions=sorted({name for u in units for name in [*u['source_sessions'],u['target_session']]})
    for name in sessions:
        rows=session_rows(work,name);output=work/'features'/f'{name}.npz';meta=output.with_suffix('.json')
        if ds=='GRABMyo':
            s,d=map(int,re.fullmatch(r'P(\d+)_S(\d+)',name).groups())
            bases={(int(c),int(r)):grab_record(root,s,d,int(c),int(r)) for c,r in set(map(tuple,rows[:,2:4]))}
            hashes={str(p.relative_to(root)):sha(p) for b in bases.values() for p in [b.with_suffix('.hea'),b.with_suffix('.dat')]}
        else:
            p=root/cfg['raw_files'][name];hashes={str(p.relative_to(root)):sha(p)}
        if output.exists():
            old=json.loads(meta.read_text());saved=npz_read(output)
            if old['raw_sha256']!=hashes or not np.array_equal(saved['rows'],rows):raise ValueError(f'Changed raw data/index for feature cache {name}')
            if old['metric_sha256']!=sha(Path(metric.__file__)):raise ValueError('Feature implementation changed; use a fresh output root')
            continue
        if ds=='GRABMyo':
            x=np.empty((len(rows),140))
            for (c,r),b in bases.items():
                ids=np.flatnonzero((rows[:,2]==c)&(rows[:,3]==r));wave=grab.decode(b)
                windows=np.asarray([wave[a:b] for a,b in rows[ids,:2]])
                x[ids]=grab.td5_batch(windows)
        else:
            wave=np.asarray(loadmat(p,variable_names=['emg'])['emg'])
            if ds=='DB6':x=dbrec.extract_td5(wave,rows)
            else:
                if wave.ndim!=2 or wave.shape[1]!=4 or not np.isfinite(wave).all():raise ValueError('UniBo requires finite sample-by-4-channel emg')
                x=np.vstack([metric.td5(wave[a:b]) for a,b in rows[:,:2]])
        if x.shape!=(len(rows),{'DB6':70,'GRABMyo':140,'UniBo':20}[ds]) or not np.isfinite(x).all():raise ValueError('Feature shape/values invalid')
        save_npz(output,features=x,rows=rows)
        write_json(meta,dict(session=name,raw_sha256=hashes,metric_sha256=sha(Path(metric.__file__)),features_sha256=sha(output),unscaled=True,extra_filtering=False))
        print(ds,name,'features',x.shape,flush=True)

def take(cache,rows):
    if 'lookup' not in cache:cache['lookup']={tuple(r[:4]):i for i,r in enumerate(cache['rows'])}
    try:return np.asarray([cache['features'][cache['lookup'][tuple(r[:4])]] for r in rows])
    except KeyError as ex:raise ValueError('Missing feature window; no imputation') from ex

def inputs(work,u,cache):
    for name in [*u['source_sessions'],u['target_session']]:
        if name not in cache:
            p=work/'features'/f'{name}.npz'
            if not p.exists():raise FileNotFoundError(f'Missing feature cache {name}; run features first')
            if json.loads(p.with_suffix('.json').read_text())['features_sha256']!=sha(p):raise ValueError('Feature cache changed after extraction')
            cache[name]=npz_read(p)
    source_rows=[npz_read(work/'indices/sessions'/f'{name}.npz')[u['source_index_key']] for name in u['source_sessions']]
    sx=np.vstack([take(cache[n],r) for n,r in zip(u['source_sessions'],source_rows)])
    sy=np.concatenate([r[:,2] for r in source_rows]);cal,halves,test=parts(work,u)
    cx=take(cache[u['target_session']],cal);cy=cal[:,2]
    lookup={tuple(r[:4]):i for i,r in enumerate(cal)}
    blocks=[np.array([lookup[tuple(r[:4])] for r in h]) for h in halves]
    return sx,sy,cx,cy,blocks,cal,halves,test,source_rows

def class_stats(x,y,labels):return np.array([x[y==c].mean(0) for c in labels]),np.array([metric.covariance(x[y==c]) for c in labels])

def recognized(work,ds,protocol,units):
    if (work/'recognition.csv').exists():raise FileExistsError('Recognition results exist; use another --output work root')
    cache={};records=[];risk=[];last=None
    plan=load_protocol(work/'indices') if ds=='DB6' and protocol=='paired' else None
    for u in units:
        if last!=u['subject']:cache.clear();last=u['subject']
        sx,sy,cx,cy,blocks,cal,halves,test,source_rows=inputs(work,u,cache)
        ri_model=None
        if ds=='DB6':
            sources=[dbrec.WindowBatch(n,take(cache[n],r),r) for n,r in zip(u['source_sessions'],source_rows)]
            calibration=dbrec.WindowBatch(u['target_session'],cx,cal)
            blocked=[dbrec.WindowBatch(u['target_session'],cx[ix],h) for ix,h in zip(blocks,halves)]
            if protocol=='paired':
                runtime=dict(recognizer_training_enabled=True,protocol_config_sha256=plan.config_sha256,data_origin='published_DB6')
                model=fit_budget_recognizer(sources,calibration,blocked,protocol=plan,unit=u['unit'],runtime=runtime)
            else:
                config=dict(execution_enabled=True,model_training_enabled=True,adaptation_grid=list(dbrec.GRID),covariance={'rho':.1})
                model=dbrec.fit_recognizer(sources,calibration,blocked,'LDA_DA',config=config)
                ri_model=dbrec.fit_recognizer(sources,calibration,blocked,'RI_DA',config=config)
            scaling,p,audit=model.scaling,model.params,model.audit
            src=class_stats(metric.apply_scaling(sx,scaling),sy,LABELS[ds]);tar=class_stats(metric.apply_scaling(cx,scaling),cy,LABELS[ds])
        else:
            scaling,p,audit,src,tar=(grab if ds=='GRABMyo' else unibo).fit(sx,sy,cx,cy,blocks)
        # Retrieve reserved test feature values only after fitting and selecting parameters.
        tx=take(cache[u['target_session']],test);zt=metric.apply_scaling(tx,scaling)
        pred=LABELS[ds][np.argmax(zt@p[2]+p[3],axis=1)]
        outcome=float(np.mean([np.mean(pred[test[:,2]==c]!=c) for c in LABELS[ds]]))
        indices=metric.ri_si({c:metric.apply_scaling(sx,scaling)[sy==c] for c in LABELS[ds]},
                             {c:metric.apply_scaling(cx,scaling)[cy==c] for c in LABELS[ds]})
        if ds=='DB6':gap=float(np.mean([u['target_day']-dbidx.identity(n)[1] for n in u['source_sessions']]))
        elif ds=='GRABMyo':gap=float(np.mean([grabidx.DAYS[u['target_day']]-grabidx.DAYS[int(n.split('_S')[1])] for n in u['source_sessions']]))
        else:gap=float(np.mean([u['target_day']-int(n.split('_')[1][1:]) for n in u['source_sessions']]))
        anchor=indices['source_anchor']
        row=dict(dataset=ds,unit=u['unit'],subject=u['subject'],target_session=u['target_session'],calibration_rep=u['calibration_rep'],
            budget_seconds=u['budget_seconds'],source_windows=len(sx),mean_day_gap=gap,ri_mean=indices['ri_mean'],lda_error=outcome,
            si_source=indices['si_source'],si_target_reg=indices['si_target_reg'],source_anchor=anchor)
        if ri_model is not None:
            rp=ri_model.predict(tx);row['ri_error']=dbrec.balanced_error(test[:,2],rp)
            write_json(work/'models'/f'{u["unit"]}_RI_audit.json',ri_model.audit)
            save_npz(work/'models'/f'{u["unit"]}_RI.npz',**ri_model.scaling,class_means=ri_model.params[0],
                     covariance=ri_model.params[1],weights=ri_model.params[2],intercept=ri_model.params[3],labels=LABELS[ds])
            save_npz(work/'predictions'/f'{u["unit"]}_RI.npz',y_true=test[:,2],y_pred=rp,rows=test)
        for rho in [.05,.1,.2]:
            for variant in ['SP','SC','TP','TC']:
                cc=src[1] if variant[0]=='S' else tar[1];pooled=variant[1]=='P';cc=cc.mean(0)[None,:,:] if pooled else cc
                val,*_=si(tar[0],cc,anchor,rho,pooled)
                risk.append(dict(**{k:row[k] for k in ['dataset','unit','subject','target_session','budget_seconds','ri_mean','lda_error','mean_day_gap','source_windows']},
                                 **({'ri_error':row['ri_error']} if 'ri_error' in row else {}),rho=rho,variant=variant,si_value=val))
        records.append(row)
        save_npz(work/'models'/f'{u["unit"]}.npz',**scaling,class_means=p[0],covariance=p[1],weights=p[2],intercept=p[3],labels=LABELS[ds],
                 source_class_means=src[0],source_class_covariances=src[1],target_means=tar[0],target_covariances=tar[1])
        write_json(work/'models'/f'{u["unit"]}_audit.json',dict(unit=u['unit'],source_anchor=anchor,fit=audit,test_used_for_fit=False))
        save_npz(work/'predictions'/f'{u["unit"]}.npz',y_true=test[:,2],y_pred=pred,rows=test)
        print(ds,u['unit'],'recognition and RI/SI complete',flush=True)
    write_csv(work/'recognition.csv',records);write_csv(work/'risk_inputs.csv',risk)
    write_json(work/'recognition_summary.json',dict(status='passed',dataset=ds,protocol=protocol,units=len(units),
        complete=len(units)==COUNTS[ds],partial_run=len(units)!=COUNTS[ds],test_used_for_fit=False))
    tracked=[work/'recognition.csv',work/'risk_inputs.csv',work/'indices/protocol.json',work/'indices/units.json']
    tracked+=[p for folder in ['models','predictions','features'] for p in (work/folder).glob('*') if p.is_file()]
    write_json(work/'recognition_manifest.json',{str(p.relative_to(work)):sha(p) for p in tracked})

def controls(work,ds,units,kind):
    from src.interfaces import read_csv
    for name,digest in json.loads((work/'recognition_manifest.json').read_text()).items():
        if sha(work/name)!=digest:raise ValueError(f'Recognition input changed before covariance controls: {name}')
    rec={r['unit']:r for r in read_csv(work/'recognition.csv')}
    cache={};output=[];contexts={}
    for u in units:
        if u['unit'] not in rec:raise FileNotFoundError('Recognize the selected unit before computing controls')
        sx,sy,cx,cy,blocks,cal,halves,test,_=inputs(work,u,cache)
        model=npz_read(work/'models'/f'{u["unit"]}.npz');anchor=float(rec[u['unit']]['source_anchor'])
        scaling={k:model[k] for k in ['mean','sd','keep']};z=metric.apply_scaling(sx,scaling);t=metric.apply_scaling(cx,scaling)
        means=model['target_means'];base={k:rec[u['unit']][k] for k in ['dataset','unit','subject','target_session','budget_seconds','calibration_rep','source_windows','mean_day_gap','ri_mean','lda_error','source_anchor']}
        if kind=='matched-metrics':
            token=json.dumps([ds,u['subject'],u['source_sessions']],separators=(',',':'))
            # The original source order is session, class, repetition, window start.
            n=16 if u['budget_seconds']==1 else 36
            for draw in range(20):
                groups=[]
                for c in LABELS[ds]:
                    eligible=z[sy==c];ii=selection(len(eligible),token,c,draw)
                    if n==16:ii=ii[SUB16]
                    groups.append(eligible[ii])
                cc=np.array([covariance(x) for x in groups])
                for v in ['SP','SC']:
                    value,*_=si(means,cc.mean(0)[None,:,:] if v=='SP' else cc,anchor,.1,v=='SP')
                    output.append(dict(**base,draw=draw+1,variant=v,source_cov_windows_per_class=n,target_cov_windows_per_class=n,si_value=value))
        else:
            if u['budget_seconds']!=2:raise ValueError('Window controls require a 2-s unit')
            for condition,ids in [('W1',np.arange(10,26)),('W2',SUB16),('W3',np.arange(36))]:
                groups=[t[cy==c][ids] for c in LABELS[ds]];cc=np.array([covariance(x) for x in groups])
                for v in ['TP','TC']:
                    value,*_=si(means,cc.mean(0)[None,:,:] if v=='TP' else cc,anchor,.1,v=='TP')
                    output.append(dict(**base,condition=condition,variant=v,covariance_windows_per_class=len(ids),si_value=value))
        print(ds,u['unit'],kind,'complete',flush=True)
    write_csv(work/('matched_risk_inputs.csv' if kind=='matched-metrics' else 'window_inputs.csv'),output)

def run(args,cfg):
    if not args.dataset:raise ValueError('Raw-data tasks require --dataset')
    ds=args.dataset
    if ds=='UniBo' and args.budget==2:raise ValueError('UniBo has no full-sample 2-s condition')
    root=args.raw_data or cfg['raw_data'].get(ds)
    if args.stage in ['indices','features']:
        if root is None:raise ValueError('Set the raw_data path in --config or provide --raw-data')
        root=normalize_root(root,ds)
    base=args.output or cfg['output_dir']/'work';work=base/ds/args.protocol
    if args.stage=='indices':generate_indices(work,root,ds,args.protocol,args.subject);return
    if args.stage=='check-indices':check_indices(work,ds,args.protocol);return
    units=choose_units(load_units(work),args)
    if args.stage=='features':extract_features(work,root,ds,units)
    elif args.stage=='recognize':recognized(work,ds,args.protocol,units)
    else:controls(work,ds,units,args.stage)
