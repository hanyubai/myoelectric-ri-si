"""Shared command interface for scalar reproduction, raw processing and controls."""
from pathlib import Path
from collections import defaultdict
import argparse,csv,json,sys
import numpy as np
from threadpoolctl import threadpool_limits
from src.interfaces import (PACKAGE,DATASETS,RISK_FIELDS,canonical_dataset,load_config,read_csv,
    validate_risk,write_csv,write_json,sha,calibration_rep,interval,source_order)
from src.prediction.reproduce_predictions import predict

def filtered(rows,args,rho=True):
    return [r for r in rows if
            (not args.dataset or r['dataset']==args.dataset) and
            (not args.budget or float(r['budget_seconds'])==args.budget) and
            (not args.si or r['variant']==args.si) and
            (not rho or float(r['rho'])==args.rho)]

def require_full_group(rows,protocol='paired'):
    ds=rows[0]['dataset'];expected={'DB6':(10,360 if protocol=='original' else 180),'GRABMyo':(43,258),'UniBo':(7,126)}[ds]
    if (len({int(r['subject']) for r in rows}),len(rows))!=expected:
        raise ValueError(f'{ds}: need all {expected[0]} participants and {expected[1]} units for a main prediction condition')
    if ds=='DB6':
        want={(s,f'S{s}_D{d}_T{t}',rep) for s in range(1,11) for d in [3,4,5] for t in [1,2] for rep in ([2,4,6,8,10,12] if protocol=='original' else [2,4,6])}
    elif ds=='GRABMyo':
        want={(s,f'P{s}_S{d}',rep) for s in range(1,44) for d in [2,3] for rep in [1,2,3]}
    else:
        want={(s,f'U{s}_D{d}_P1',rep) for s in range(1,8) for d in range(3,9) for rep in [1,2,3]}
    if {(int(r['subject']),r['target_session'],calibration_rep(r)) for r in rows}!=want:
        raise ValueError('Participant/session/repetition coverage differs from the study protocol')

def prediction_job(args,cfg):
    if args.protocol=='original' and args.dataset not in (None,'DB6'):raise ValueError('Original protocol applies to DB6 only')
    source=args.input or cfg['data_dir']/('db6_original_inputs.csv' if args.protocol=='original' else 'risk_inputs.csv')
    rows=read_csv(source)
    if 'variant' not in rows[0] and args.protocol=='original':
        if args.si not in (None,'SP','TC'):raise ValueError('Bundled original scalar table contains SP and TC only')
        rows=[dict(r,dataset='DB6',rho='.1',variant=v,si_value=r['si_source' if v=='SP' else 'si_target_reg']) for r in rows for v in ['SP','TC']]
    if args.outcome!='lda_error':
        if args.protocol!='original':raise ValueError('RI-selected error is available in the original DB6 protocol only')
        for r in rows:
            if args.outcome not in r:raise ValueError(f'Missing outcome column {args.outcome}')
            r['lda_error']=r[args.outcome]
    rows=filtered(validate_risk(rows),args)
    groups=defaultdict(list)
    for r in rows:groups[(r['dataset'],int(float(r['budget_seconds'])),r['variant'])].append(r)
    if not groups:raise ValueError('No matching prediction conditions')
    destination=args.output or cfg['output_dir']/'predictions'
    mae=[];effects=[];largest=0.;reference=None
    if args.check_reference:
        if args.protocol!='paired':raise ValueError('The bundled main reference is for the paired protocol')
        if args.rho!=.1:raise ValueError('Main reference tables are for rho=0.10')
        reference={(r['dataset'],int(r['budget_s']),r['SI'],r['model']):float(r['MAE_pp']) for r in read_csv(cfg['data_dir']/'reference/main_mae.csv')}
    for (ds,b,v),rr in sorted(groups.items()):
        rr=source_order(rr);require_full_group(rr,args.protocol)
        per,pp,choices=predict(rr)
        people=sorted({int(r['subject']) for r in rr})
        for model,a in per.items():
            value=float(np.mean(a));mae.append(dict(dataset=ds,budget_s=b,SI=v,model=model,MAE_pp=value))
            if reference is not None:
                delta=abs(value-reference[ds,b,v,model]);largest=max(largest,delta)
                if delta>1e-8:raise ValueError(f'Reference MAE mismatch: {ds} {b} {v} {model}: {delta}')
        for name,left in [('RI_increment','B2'),('B0_minus_B4','B0')]:
            effects.append(dict(dataset=ds,budget_s=b,SI=v,contrast=name,**interval(np.array(per[left])-per['B4'])))
        write_csv(destination/f'{ds}_{b}s_{v}_folds.csv',choices)
        write_csv(destination/f'{ds}_{b}s_{v}_predictions.csv',[
            dict(unit=r['unit'],subject=r['subject'],target_session=r['target_session'],observed=r['lda_error'],**{m:float(p[i]) for m,p in pp.items()}) for i,r in enumerate(rr)])
        write_csv(destination/f'{ds}_{b}s_{v}_participant_mae.csv',[
            dict(subject=s,model=m,MAE_pp=a[i]) for m,a in per.items() for i,s in enumerate(people)])
        print(ds,b,v,'prediction complete',flush=True)
    if reference is not None:
        ev={(r['dataset'],int(r['budget_s']),r['SI'],r['contrast']):r for r in read_csv(cfg['data_dir']/'reference/main_contrasts.csv')}
        for r in effects:
            q=ev[r['dataset'],r['budget_s'],r['SI'],r['contrast']]
            for k in ['estimate_pp','ci_low','ci_high']:
                diff=abs(r[k]-float(q[k]));largest=max(largest,diff)
                if diff>1e-8:raise ValueError(f'Reference interval mismatch: {r}, {k}')
    write_csv(destination/'model_mae.csv',mae);write_csv(destination/'contrasts.csv',effects)
    write_json(destination/'summary.json',dict(status='passed',MAEs=len(mae),contrasts=len(effects),rho=args.rho,
        protocol=args.protocol,outcome=args.outcome,reference_checked=reference is not None,max_reference_difference_pp=largest if reference is not None else None,
        start_point='scalar RI/SI and recognition outcomes; no recognizer retraining',input_sha256=sha(source)))

def matched_prediction_job(args,cfg):
    source=args.input or cfg['data_dir']/'matched_risk_inputs.csv'
    rows=filtered(validate_risk(read_csv(source),matched=True),args,rho=False)
    groups=defaultdict(list)
    for r in rows:groups[(r['dataset'],int(r['budget_seconds']),r['variant'],int(r['draw']))].append(r)
    if not groups:raise ValueError('No matched conditions')
    base_rows=validate_risk(read_csv(cfg['data_dir']/'risk_inputs.csv',RISK_FIELDS))
    lookup={(r['dataset'],r['unit'],r['variant']):r for r in base_rows if float(r['rho'])==.1}
    out=args.output or cfg['output_dir']/'matched_predictions'
    draws=defaultdict(list);drawrows=[]
    for (ds,b,v,d),rr in sorted(groups.items()):
        rr=source_order(rr);require_full_group(rr)
        for r in rr:
            q=lookup[ds,r['unit'],v]
            for k in ['lda_error','ri_mean','mean_day_gap','source_windows']:
                if float(r[k])!=float(q[k]):raise ValueError(f'Matched input changed fixed {k}')
        per,_,_=predict(rr);people=sorted({int(r['subject']) for r in rr})
        delta=np.array(per['B2'])-per['B4'];draws[ds,b,v].append((d,delta,people))
        for model,a in per.items():
            for s,value in zip(people,a):drawrows.append(dict(dataset=ds,budget=b,variant=v,draw=d,subject=s,model=model,MAE_pp=value))
        print(ds,b,v,'draw',d,'complete',flush=True)
    effects=[];participants=[];deltas={};people_by_condition={}
    for (ds,b,v),dd in sorted(draws.items()):
        if sorted(d for d,_,_ in dd)!=list(range(1,21)):raise ValueError('All 20 source draws must be included')
        rr=source_order([r for r in base_rows if r['dataset']==ds and float(r['budget_seconds'])==b and float(r['rho'])==.1 and r['variant']==v])
        per,_,_=predict(rr);original=np.array(per['B2'])-per['B4']
        matched=np.mean([x for _,x,_ in sorted(dd)],axis=0);people=dd[0][2]
        deltas[ds,b,v]=(original,matched);people_by_condition[ds,b]=people
        for s,a,z in zip(people,original,matched):participants.append(dict(dataset=ds,budget=b,variant=v,subject=s,original_increment_pp=a,matched_increment_pp=z,matching_change_pp=z-a))
        for state,x in [('original',original),('matched',matched),('change',matched-original)]:
            effects.append(dict(dataset=ds,budget=b,variant=v,state=state,**interval(x)))
    # Target-derived SI and its predictions stay fixed in this source-only control.
    for ds,b in sorted(people_by_condition):
        for v in ['TP','TC']:
            rr=source_order([r for r in base_rows if r['dataset']==ds and float(r['budget_seconds'])==b and float(r['rho'])==.1 and r['variant']==v])
            per,_,_=predict(rr);original=np.array(per['B2'])-per['B4'];people=people_by_condition[ds,b]
            deltas[ds,b,v]=(original,original.copy())
            for s,a in zip(people,original):participants.append(dict(dataset=ds,budget=b,variant=v,subject=s,original_increment_pp=a,matched_increment_pp=a,matching_change_pp=0.))
    contrasts=[]
    for ds,b in sorted(people_by_condition):
        if not all((ds,b,v) in deltas for v in ['SP','SC','TP','TC']):continue
        def factors(d):
            return {'target_minus_source_pooled':d['TP']-d['SP'],
                    'target_minus_source_class':d['TC']-d['SC'],
                    'TC_minus_SP_diagonal':d['TC']-d['SP'],
                    'target_minus_source_average':((d['TP']-d['SP'])+(d['TC']-d['SC']))/2,
                    'class_minus_pooled_average':((d['SC']-d['SP'])+(d['TC']-d['TP']))/2,
                    'interaction':(d['TC']-d['TP'])-(d['SC']-d['SP'])}
        before=factors({v:deltas[ds,b,v][0] for v in ['SP','SC','TP','TC']})
        after=factors({v:deltas[ds,b,v][1] for v in ['SP','SC','TP','TC']})
        for name in before:
            for state,x in [('original_full_source',before[name]),('matched_source_20draw_mean',after[name]),('matched_minus_original',after[name]-before[name])]:
                contrasts.append(dict(dataset=ds,budget=b,contrast=name,state=state,**interval(x)))
    if args.check_reference:
        ref={(r['dataset'],int(r['budget']),r['variant'],int(r['subject'])):r for r in read_csv(cfg['data_dir']/'reference/matched_participant_effects.csv')}
        for r in participants:
            q=ref[r['dataset'],r['budget'],r['variant'],r['subject']]
            for k in ['original_increment_pp','matched_increment_pp','matching_change_pp']:
                if abs(r[k]-float(q[k]))>1e-8:raise ValueError(('Matched reference mismatch',r,k))
        figures=read_csv(cfg['data_dir']/'figures/Figure4_source.csv')
        for r in contrasts:
            if r['contrast']!='target_minus_source_class':continue
            q=next(q for q in figures if q['dataset']==r['dataset'] and int(q['budget'])==r['budget'] and q['state']==r['state'])
            for key,oldkey in [('estimate_pp','estimate'),('ci_low','ci_lower'),('ci_high','ci_upper')]:
                if abs(r[key]-float(q[oldkey]))>1e-8:raise ValueError(('Forest-plot reference mismatch',r,key))
    write_csv(out/'draw_participant_mae.csv',drawrows);write_csv(out/'participant_effects.csv',participants)
    write_csv(out/'effects.csv',effects)
    if contrasts:write_csv(out/'source_contrasts.csv',contrasts)
    write_json(out/'summary.json',dict(status='passed',draw_conditions=len(groups),draws_per_condition=20,
        reference_checked=args.check_reference,participant_effects=len(participants),source_contrasts=len(contrasts),
        aggregation='participant MAE averaged over all 20 draws; predictions are not ensembled'))

def window_prediction_job(args,cfg):
    source=args.input or cfg['data_dir']/'window_inputs.csv'
    rows=read_csv(source,('unit','subject','condition','variant','si_value','ri_mean','lda_error','source_windows','mean_day_gap','target_session'))
    out=args.output or cfg['output_dir']/'window_predictions';results=[]
    if any(r['condition'] not in ['W1','W2','W3'] or r['variant'] not in ['TP','TC'] for r in rows):raise ValueError('Unknown target-window condition or SI definition')
    datasets=sorted({canonical_dataset(r.get('dataset','DB6')) for r in rows})
    for ds in datasets:
        if args.dataset and ds!=args.dataset:continue
        if ds=='UniBo':raise ValueError('No full-sample UniBo 2-s window-control condition')
        for c in ['W1','W2','W3']:
            for v in ['TP','TC']:
                if args.si and args.si!=v:continue
                rr=source_order([dict(r,dataset=ds,budget_seconds='2',rho='.1') for r in rows if canonical_dataset(r.get('dataset','DB6'))==ds and r['condition']==c and r['variant']==v])
                if not rr:raise ValueError(f'Missing window-control condition: {ds} {c} {v}')
                validate_risk(rr);require_full_group(rr);per,_,_=predict(rr)
                for m,a in per.items():results.append(dict(dataset=ds,condition=c,variant=v,model=m,MAE_pp=float(np.mean(a))))
    write_csv(out/'model_mae.csv',results)

def deletion_job(args,cfg):
    if not args.dataset:raise ValueError('Choose --dataset for deletion analysis')
    rows=filtered(validate_risk(read_csv(args.input or cfg['data_dir']/'risk_inputs.csv',RISK_FIELDS)),args)
    variants=sorted({r['variant'] for r in rows})
    if len(variants)!=1:raise ValueError('Choose exactly one --si for deletion analysis')
    budgets={r['budget_seconds'] for r in rows}
    if len(budgets)!=1:raise ValueError('Choose exactly one --budget for deletion analysis')
    rows=source_order(rows);require_full_group(rows);out=args.output or cfg['output_dir']/'deletions'
    if args.dataset=='GRABMyo' and args.si=='SC' and args.budget==1:
        from src.prediction.refit_sensitivity import nested_deletions
        rr=[dict(r,calibration_rep=calibration_rep(r)) for r in rows]
        source=out/'selected_input.csv';write_csv(source,rr);nested_deletions(source,out);return
    people=sorted({int(r['subject']) for r in rows});result=[]
    for deleted in [0]+people:
        rr=[r for r in rows if int(r['subject'])!=deleted]
        per,_,_=predict(rr)
        result.append(dict(deleted_subject=deleted,n=len(people)-(deleted!=0),
            RI_increment_pp=float(np.mean(np.array(per['B2'])-per['B4'])),
            B0_minus_B4_pp=float(np.mean(np.array(per['B0'])-per['B4']))))
        print('Deleted participant',deleted,'complete',flush=True)
    write_csv(out/'deletion_effects.csv',result)

def figure_job(args,cfg):
    from src.figures import figures_v6 as f
    from src.figures import figure1_original,figure4_v11
    out=args.output or cfg['output_dir']/'figures'
    f.configure(cfg['data_dir'],out)
    figure1_original.draw(cfg['data_dir'],out)
    f.configure(cfg['data_dir'],out);f.f2();f.f3();f.fs2();f.fs1()
    figure4_v11.draw(cfg['data_dir'],out)
    print('Final Figures 1-4, S1 and S2 generated',flush=True)

def main(default_dataset=None,default_stage=None,default_protocol=None):
    stages=['validate','predict','matched-predict','window-predict','deletions','figures',
            'indices','check-indices','features','recognize','matched-metrics','window-metrics']
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',nargs='?',default=default_stage,choices=stages)
    ap.add_argument('--config',type=Path)
    ap.add_argument('--input',type=Path,help='Override scalar CSV input')
    ap.add_argument('--output',type=Path,help='Result folder; for raw tasks, the shared work root')
    ap.add_argument('--dataset',default=default_dataset,choices=[*DATASETS,'UniBo-INAIL'])
    ap.add_argument('--budget',type=int,choices=[1,2]);ap.add_argument('--si',choices=['SP','SC','TP','TC'])
    ap.add_argument('--rho',type=float,choices=[.05,.1,.2],default=.1)
    ap.add_argument('--outcome',choices=['lda_error','ri_error'],default='lda_error')
    ap.add_argument('--raw-data',type=Path,help='Override the selected dataset raw root')
    ap.add_argument('--protocol',choices=['paired','original'],default=default_protocol or 'paired')
    ap.add_argument('--unit',help='Process exactly one recognition unit, for interface checking')
    ap.add_argument('--subject',type=int,help='Generate indices for one participant, for interface checking')
    ap.add_argument('--limit',type=int,help='Limit recognition units; marked as a partial run')
    ap.add_argument('--check-reference',action='store_true',help='Compare complete scalar results with bundled reference tables')
    args=ap.parse_args()
    if args.stage is None:ap.error('Choose a stage')
    if args.dataset:args.dataset=canonical_dataset(args.dataset)
    if args.limit is not None and args.limit<1:ap.error('--limit must be positive')
    if args.subject is not None and args.subject<1:ap.error('--subject must be positive')
    raw_stages={'indices','check-indices','features','recognize','matched-metrics','window-metrics'}
    if args.stage not in raw_stages and any(x is not None for x in [args.raw_data,args.unit,args.subject,args.limit]):
        ap.error('--raw-data/--unit/--subject/--limit apply to raw-data tasks only')
    if args.stage in raw_stages and (args.input or args.si):ap.error('Raw tasks generate all SI variants; --input and --si apply to scalar tasks')
    if args.outcome!='lda_error' and args.stage!='predict':ap.error('--outcome applies to predict only')
    if args.stage in {'matched-predict','window-predict','matched-metrics','window-metrics'} and args.rho!=.1:
        ap.error('Covariance controls use fixed rho=0.10')
    cfg=load_config(args.config)
    jobs={'predict':prediction_job,'matched-predict':matched_prediction_job,'window-predict':window_prediction_job,
          'deletions':deletion_job,'figures':figure_job}
    try:
        with threadpool_limits(limits=1):
            if args.stage=='validate':
                r=validate_risk(read_csv(args.input or cfg['data_dir']/'risk_inputs.csv',RISK_FIELDS))
                print(json.dumps(dict(status='passed',rows=len(r),datasets=sorted({v['dataset'] for v in r}))))
            elif args.stage in jobs:jobs[args.stage](args,cfg)
            else:
                from src.raw_pipeline import run
                run(args,cfg)
    except (ValueError,FileNotFoundError,FileExistsError) as ex:
        ap.exit(2,f'{type(ex).__name__}: {ex}\n')

if __name__=='__main__':main()
