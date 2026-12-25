import csv, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, FancyArrowPatch, Rectangle
rd=lambda p:list(csv.DictReader(open(p,encoding='utf-8-sig')))
plt.rcParams.update({'font.family':['Liberation Sans','DejaVu Sans'],'font.size':9,'savefig.dpi':400,'axes.spines.top':False,'axes.spines.right':False})
# ---------- Figure 1 (7.1 in wide = printed size; minimum font 8.5 pt) ----------
fig=plt.figure(figsize=(7.1,8.0)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,7.1); ax.set_ylim(0,8.0); ax.axis('off')
def box(x,y,w,h,text,fs=9,fc='#F5FAFB',ec='#6E97A3',bold=None):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.07',fc=fc,ec=ec,lw=1))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,linespacing=1.25)
def arr(a,b,c='#2F4A55'): ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,color=c,lw=1.3,shrinkA=0,shrinkB=0))
def head(x,y,l,t): ax.text(x,y,l,fontsize=12,fontweight='bold',va='center'); ax.text(x+0.25,y,t,fontsize=10.5,va='center')
head(.08,7.82,'A','Signal and features')
rng=np.random.default_rng(3); xs=np.linspace(.2,2.25,500); ax.plot(xs,7.22+rng.normal(0,.055,500)*(1+np.sin(np.linspace(0,9,500))**2),color='#5A7D8A',lw=.5)
for k,(x0,y0) in enumerate([(.45,6.78),(.66,6.87),(.87,6.96)]): ax.add_patch(Rectangle((x0,y0),.75,.11,fill=False,ec=['#2C8FA8','#7FD1D1','#7FD1D1'][k],lw=1.2))
ax.text(1.22,6.6,'250-ms windows, 50-ms hops',ha='center',fontsize=9)
arr((1.22,6.48),(1.22,6.28))
box(.12,5.22,2.2,1.04,'TD5 per channel:\nmean absolute value,\nwaveform length, variance,\nslope-sign changes,\nzero crossings')
ax.text(1.22,5.03,'16 (1 s) or 36 (2 s) windows/class',ha='center',fontsize=8.5,color='#3E5F6B')
head(2.55,7.82,'B','RI and SI (schematic, not data)')
ax.add_patch(Rectangle((2.55,4.9),4.47,2.72,fill=False,ec='#6E97A3',lw=1))
def ell(x,y,w,h,a,c,dash=False): ax.add_patch(Ellipse((x,y),w,h,angle=a,fc=c,alpha=.12,ec='none')); ax.add_patch(Ellipse((x,y),w,h,angle=a,fill=False,ec=c,lw=1.4,ls='--' if dash else '-'))
ell(3.45,6.55,1.05,.6,25,'#5A7D8A',True); ell(4.05,6.85,1.05,.6,25,'#2C8FA8'); ell(5.95,5.98,1.0,.52,-15,'#5A7D8A',True); ell(6.35,6.28,1.0,.52,-15,'#A9482C')
for p,c in [((3.45,6.55),'#5A7D8A'),((4.05,6.85),'#2C8FA8'),((5.95,5.98),'#5A7D8A'),((6.35,6.28),'#A9482C')]: ax.plot(*p,'o',color=c,ms=5)
arr((3.45,6.55),(4.0,6.83),'black'); ax.add_patch(FancyArrowPatch((4.1,6.84),(6.3,6.3),arrowstyle='<|-|>',mutation_scale=10,color='#4C57C9',lw=1.4))
ax.text(3.42,6.07,'RI',fontweight='bold',fontsize=12,ha='center'); ax.text(5.2,6.75,'SI',fontweight='bold',fontsize=12,color='#4C57C9')
ax.text(4.05,7.34,'class c, current',ha='center',color='#1F7189'); ax.text(2.65,7.05,'class c,\nsource',color='#3E5F6B'); ax.text(6.35,6.72,'class k, current',ha='center',color='#8E3A22'); ax.text(5.9,5.55,'class k, source',ha='center',color='#3E5F6B')
box(2.63,4.98,2.1,.5,'RI: class-mean shift,\nsource to current',ec='black',fc='white'); box(4.85,4.98,2.1,.5,'SI: distance to nearest\ncompeting class',ec='#4C57C9',fc='white')
head(.08,4.6,'C','Prediction and validation (separately within each dataset)')
box(.12,3.0,2.05,1.35,'Per participant:\nhistory + calibration\n→ adapted LDA →\nrecognition error on\nreserved repetitions')
box(2.45,3.0,1.95,1.35,'Outer loop (LOPO):\none participant held out;\nnever used for fitting,\nscaling or α selection')
box(4.68,3.0,2.34,1.35,'Inner loop\n(training participants only):\nchoose ridge α from\n{0.01, 0.1, 1, 10, 100};\nrefit on all N − 1')
arr((2.17,3.67),(2.45,3.67)); arr((4.4,3.67),(4.68,3.67))
box(.12,1.45,2.05,1.25,'Predictors\nH: source–target gap,\nlog(1 + source windows)\nRI\nSI: SP, SC, TP or TC')
box(2.45,1.45,2.75,1.25,'Ridge models\nB0 training mean\nB1 H          B2 H+SI\nB3 H+RI     B4 H+RI+SI\nB5 RI   B6 SI   B7 RI+SI')
box(5.45,1.45,1.57,1.25,'Held-out MAE\nA0 = B0 − B4\nΔ = B2 − B4\n(MAE, pp)')
arr((2.17,2.07),(2.45,2.07)); arr((5.2,2.07),(5.45,2.07)); arr((3.42,3.0),(3.42,2.7))
ax.text(.12,2.82,'DB6 n = 10, GRABMyo n = 43, UniBo n = 7',fontsize=8.5,color='#3E5F6B')
box(.12,.3,6.9,.85,'Primary (predefined): DB6, 1 s calibration per class, SI shrinkage 0.10, four SI definitions (none primary).\nAll other analyses are post hoc and exploratory, including the revision analyses\n(other datasets, 2 s, SI selection, resampling, calibration-validation error, covariance estimators).',fs=9,fc='#EAF7F9',ec='#2C8FA8')
fig.savefig('fig/Figure1.png'); plt.close(fig)
# ---------- Figure 2: A0 first, then delta ----------
C=rd('res/contrasts.csv'); I=rd('res/inner_SI_selection.csv'); SIS=['SP','SC','TP','TC']
col={'DB6':'#176B86','GRABMyo':'#A44D2D','UniBo':'#5B5586'}; nm={'DB6':'DB6 (n = 10), primary','GRABMyo':'GRABMyo (n = 43), post hoc','UniBo':'UniBo-INAIL (n = 7), post hoc'}
fig,axes=plt.subplots(3,2,figsize=(7.1,6.6),sharex=True,sharey=True,layout='constrained')
for i,ds in enumerate(col):
    for j,(c,t) in enumerate([('B0-B4','A0 = MAE(B0) − MAE(B4)'),('H+SI: B2-B4','Δ = MAE(B2) − MAE(B4)')]):
        ax=axes[i,j]; rr=[next(r for r in C if r['dataset']==ds and r['budget']=='1' and r['SI']==s and r['contrast']==c) for s in SIS]
        rr.append(next(r for r in I if r['dataset']==ds and r['budget']=='1' and r['quantity']==('A0_B0_B4' if j==0 else 'delta_B2_B4')))
        y=np.array([float(r['estimate']) for r in rr]); lo=np.array([float(r['lo']) for r in rr]); hi=np.array([float(r['hi']) for r in rr])
        x=[0,1,2,3,4.4]; bars=ax.bar(x,y,.62,color=[col[ds]]*4+['white'],edgecolor=col[ds],lw=1.2)
        ax.errorbar(x,y,yerr=[y-lo,hi-y],fmt='none',ecolor='#20282D',capsize=3,lw=1); ax.axhline(0,color='#555',lw=.8); ax.axvline(3.7,color='#999',lw=.6,ls=':')
        ax.set_xticks(x,SIS+['Inner-\nselected'],fontsize=9); ax.tick_params(labelbottom=True); ax.grid(axis='y',color='#E3E7EA',lw=.6); ax.set_axisbelow(True)
        ax.set_title((t+'\n' if i==0 else '')+nm[ds],fontsize=9.5,loc='left')
        if j==0: ax.set_ylabel('Difference (pp)')
fig.savefig('fig/Figure2.png'); plt.close(fig)
# ---------- predicted vs observed ----------
P=rd('res/predictions_1s.csv'); S=rd('res/calibration_summary.csv')
def pvo(rowspec,models,path,h):
    fig,axes=plt.subplots(len(rowspec),len(models),figsize=(7.1,h),layout='constrained',squeeze=False)
    names={'B0':'B0 (mean)','B2':'B2 (H+SI)','B4':'B4 (H+SI+RI)','B6':'B6 (SI)','B7':'B7 (SI+RI)'}
    for i,(ds,v) in enumerate(rowspec):
        rr=[r for r in P if r['dataset']==ds and r['SI']==v]; top=max(max(float(r['observed']),float(r['predicted'])) for r in rr)*1.04
        for j,m in enumerate(models):
            ax=axes[i,j]; q=[r for r in rr if r['model']==m]; s=next(x for x in S if x['dataset']==ds and x['SI']==v and x['model']==m)
            ax.scatter([float(r['predicted']) for r in q],[float(r['observed']) for r in q],s=9,c=col[ds],alpha=.5,lw=0)
            ax.plot([0,top],[0,top],color='#444',lw=.8,ls='--'); ax.axhline(float(s['hard_threshold']),color='#B55',lw=.7,ls=':'); ax.set_xlim(0,top); ax.set_ylim(0,top)
            ax.text(.03,.97,f"MAE {float(s['MAE']):.2f}\nhard bias {float(s['hard_bias']):.1f}",transform=ax.transAxes,va='top',fontsize=8.5)
            if i==0: ax.set_title(names[m],fontsize=9.5)
            if j==0: ax.set_ylabel(f"{'UniBo' if ds=='UniBo' else ds}, {v}\nObserved error (%)")
            ax.set_xlabel('Predicted (%)')
    fig.savefig(path); plt.close(fig)
pvo([('DB6','TP'),('DB6','TC')],['B0','B2','B4','B7'],'fig/Figure3_pvo.png',4.2)
pvo([('DB6','SP'),('DB6','SC'),('GRABMyo','SC'),('GRABMyo','TC'),('UniBo','TP'),('UniBo','TC')],['B0','B2','B4','B6','B7'],'fig/FigureS3.png',9.0)
# ---------- participant summaries ----------
Q=rd('res/participant_influence.csv')
fig,axes=plt.subplots(2,3,figsize=(7.1,4.8),layout='constrained')
rr=[r for r in Q if r['dataset']=='DB6' and r['SI']=='TC']; x=np.arange(1,11)
g=lambda k:np.array([float(r[k]) for r in rr])
for ax,(k,t) in zip(axes.flat,[('error_mean','Mean recognition error (%)'),('RI','Mean RI (log scale)'),('SI_value','Mean SI (TC)'),('resid_B4','Mean residual, B4 (pp)'),('delta','Participant Δ (pp)'),('delta_without','Δ with participant deleted')]):
    v=g(k); c=['#C0562F' if p in (2,9) else '#176B86' for p in x]; ax.bar(x,v,color=c); ax.axhline(0,color='#555',lw=.7); ax.set_title(t,fontsize=9.5); ax.set_xticks(x,[str(i) for i in x],fontsize=8.5); ax.set_xlabel('Participant')
    if k=='RI': ax.set_yscale('log'); ax.set_ylim(1,1000)
    if k=='delta_without': ax.axhline(2.338,color='#333',ls='--',lw=.8)
fig.savefig('fig/FigureS4.png'); plt.close(fig)
