"""Final Figure 2 bars, Figure 3 boxes, blue Figure S1 and Figure S2 violins."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
DATA=None
FIG=None
COLOURS={'DB6':'#176B86','GRABMyo':'#A44D2D','UniBo':'#5B5586'}
SIS=['SP','SC','TP','TC']
FILES={'总证据表_预测增量与简单基线.csv':'figures/Figure2_source.csv',
       '实际识别性能逐被试.csv':'figures/Figure3_source.csv',
       '实际识别性能配对预算.csv':'reference/recognition_duration_summary.csv',
       '全部B0_B7主正则化MAE.csv':'figures/FigureS1_source.csv',
       '原结果完整表/第4步_逐删除重拟合与固定预测对照.csv':'figures/FigureS2_source.csv'}
def configure(data,output):
    global DATA,FIG
    DATA=Path(data);FIG=Path(output);FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
def read(name):
    if DATA is None:raise RuntimeError('Call configure(data,output) before drawing')
    with (DATA/FILES[name]).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def save(fig,name):
    for ext in ['png','svg','pdf']:fig.savefig(FIG/(name+'.'+ext),dpi=600,bbox_inches='tight')
    plt.close(fig)


def decorate(ax):
    ax.axhline(0,color='#626B70',lw=.8,zorder=0);ax.grid(axis='y',color='#E0E5E8',lw=.6);ax.set_axisbelow(True)

def f2():
    name='总证据表_预测增量与简单基线.csv';rows=[r for r in read(name) if r['budget_s']=='1']
    fig,axes=plt.subplots(3,2,figsize=(8.5,7.6),sharex=True,layout='constrained')
    labels=['RI increment: MAE(B2) − MAE(B4)','Advantage over B0: MAE(B0) − MAE(B4)']
    contrasts=['RI_increment','B0_minus_B4']; k=0
    for i,ds in enumerate(COLOURS):
      for j,c in enumerate(contrasts):
        ax=axes[i,j];ss=[next(r for r in rows if r['dataset']==ds and r['contrast']==c and r['SI']==s) for s in SIS]
        y=np.array([float(r['estimate_pp']) for r in ss]);lo=np.array([float(r['ci_low']) for r in ss]);hi=np.array([float(r['ci_high']) for r in ss])
        assert np.all(lo<=y) and np.all(y<=hi)
        ax.bar(range(4),y,width=.62,color=COLOURS[ds],alpha=.88,zorder=2)
        ax.errorbar(range(4),y,yerr=np.array([y-lo,hi-y]),fmt='none',ecolor='#20282D',capsize=3,lw=1,zorder=3)
        ax.set_ylim(-4.6,4.3);ax.set_yticks([-4,-2,0,2,4]);decorate(ax)
        ax.set_xticks(range(4),SIS);ax.tick_params(axis='x',labelbottom=True)
        ax.set_title(f'{chr(65+k)}  '+('UniBo-INAIL' if ds=='UniBo' else ds)+f" (n = {ss[0]['n']})",loc='left');k+=1
        if i==0:ax.text(.5,1.22,labels[j],transform=ax.transAxes,ha='center',fontsize=10)
        if j==0:ax.set_ylabel('Difference (pp)')
    save(fig,'Figure2')

def f3():
    name='实际识别性能逐被试.csv';rows=read(name);summ=read('实际识别性能配对预算.csv')
    fig,axes=plt.subplots(2,2,figsize=(8.5,6.6),layout='constrained',gridspec_kw={'height_ratios':[1.2,1]})
    for j,ds in enumerate(['DB6','GRABMyo']):
      r=sorted([x for x in rows if x['dataset']==ds],key=lambda x:int(x['subject']));colour=COLOURS[ds];ax=axes[0,j]
      values=[np.array([float(x[f'error_{b}s_pp']) for x in r]) for b in [1,2]]
      bp=ax.boxplot(values,positions=[1,2],widths=.44,patch_artist=True,showfliers=False,medianprops={'color':'#20282D','linewidth':1.5},whiskerprops={'color':'#4F5A62'},capprops={'color':'#4F5A62'})
      for box in bp['boxes']:box.set(facecolor=colour,alpha=.28,edgecolor=colour)
      # All participants are shown; deterministic offsets do not alter values.
      for b,v in zip([1,2],values):
        offsets=np.linspace(-.13,.13,len(v));ax.scatter(b+offsets,v,s=15,color=colour,alpha=.8,zorder=3,linewidths=0)
        ax.scatter([b],[v.mean()],marker='D',s=42,color='#20282D',edgecolors='white',linewidths=.7,zorder=4)
      ax.set_xticks([1,2],['1 s / class','2 s / class']);ax.set_xlim(.5,2.5);ax.set_ylim(0,65)
      ax.set_title(f'{chr(65+j)}  {ds} (n = {len(r)})',loc='left');ax.set_ylabel('Recognition error (%)');ax.grid(axis='y',color='#E0E5E8',lw=.6);ax.set_axisbelow(True)
      ax=axes[1,j];v=np.array([float(x['difference_pp']) for x in r]);s=next(x for x in summ if x['dataset']==ds and x['endpoint']=='2s_minus_1s')
      ax.axhspan(float(s['ci_low']),float(s['ci_high']),color=colour,alpha=.13,zorder=0)
      ax.axhline(float(s['estimate_pp']),color=colour,lw=1.5,zorder=1)
      ax.scatter(np.arange(1,len(r)+1),v,s=26,color=[colour if x<0 else '#8B9399' for x in v],edgecolors='white',linewidths=.4,zorder=3)
      decorate(ax);ax.set_ylim(-13,5);ax.set_xlim(0,len(r)+1)
      ticks=[1,len(r)] if len(r)==10 else [1,10,20,30,43];ax.set_xticks(ticks,[r[x-1]['subject'] for x in ticks])
      ax.set_xlabel('Participant ID');ax.set_ylabel('2 s − 1 s error (pp)');ax.set_title(f'{chr(67+j)}  Paired change',loc='left')
      ax.text(.98,.04,f"Lower error: {s['improved_subjects']}/{len(r)}\nMean change: {float(s['estimate_pp']):.3f} pp",transform=ax.transAxes,ha='right',va='bottom',fontsize=9)
    save(fig,'Figure3')

def fs1():
    name='全部B0_B7主正则化MAE.csv';rows=read(name)
    fig,axes=plt.subplots(3,1,figsize=(6.7,9.0),gridspec_kw={'height_ratios':[8,8,4]},layout='constrained')
    for pi,(ax,ds) in enumerate(zip(axes,COLOURS)):
      combos=[(b,s) for b in ([1,2] if ds!='UniBo' else [1]) for s in SIS]
      a=np.array([[float(next(r['MAE_pp'] for r in rows if r['dataset']==ds and int(r['budget_s'])==b and r['SI']==si and r['model']==f'B{j}')) for j in range(8)] for b,si in combos])
      im=ax.imshow(a,aspect='auto',cmap='Blues',vmin=6,vmax=14)
      ax.set_title(f'{chr(65+pi)}  '+('UniBo-INAIL' if ds=='UniBo' else ds),loc='left',fontsize=11)
      ax.set_xticks(range(8),[f'B{j}' for j in range(8)]);ax.set_yticks(range(len(combos)),[f'{b}s {si}' for b,si in combos]);ax.tick_params(length=0,pad=5)
      for y in range(len(combos)):
        for x in range(8):ax.text(x,y,f'{a[y,x]:.2f}',ha='center',va='center',fontsize=9,color='white' if a[y,x]>10.4 else '#102E44')
      for sp in ax.spines.values():sp.set_visible(False)
    cb=fig.colorbar(im,ax=axes,fraction=.032,pad=.025);cb.set_label('Prediction MAE (pp); smaller is better',fontsize=9)
    save(fig,'FigureS1')

def fs2():
    name='原结果完整表/第4步_逐删除重拟合与固定预测对照.csv';rows=[r for r in read(name) if r['contrast']=='RI_increment']
    groups=[('A  Common test, 1 s',[f'paired_1s_{s}' for s in SIS],SIS),('B  Common test, 2 s',[f'paired_2s_{s}' for s in SIS],SIS),('C  Original protocols',['original_LDA_SP','original_LDA_TC','original_RI_SP','original_RI_TC'],['LDA SP','LDA TC','RI SP','RI TC']),('D  Target window controls',['W1_TP','W1_TC','W2_TP','W2_TC'],['W1 TP','W1 TC','W2 TP','W2 TC'])]
    fig,axes=plt.subplots(2,2,figsize=(8.8,6.4),layout='constrained',sharex=True)
    for ax,(title,contexts,labels) in zip(axes.flat,groups):
      vals=[];full=[]
      for c in contexts:
        rr=sorted([r for r in rows if r['context']==c],key=lambda r:int(r['excluded_subject']));assert len(rr)==10
        vals.append(np.array([float(r['refit_effect_pp']) for r in rr]));full.append(float(rr[0]['full_effect_pp']))
      vp=ax.violinplot(vals,positions=range(4),orientation='horizontal',widths=.72,showextrema=False,showmedians=True,bw_method=.5)
      for v in vp['bodies']:v.set(facecolor='#83BCD1',edgecolor='#176B86',alpha=.6,linewidth=.8)
      vp['cmedians'].set(color='#176B86',linewidth=2)
      for pos,v in enumerate(vals):ax.scatter(v,pos+np.linspace(-.14,.14,10),marker='|',s=45,color='#24536B',lw=.8,zorder=3)
      ax.scatter(full,range(4),marker='D',s=35,color='#A44D2D',edgecolors='white',linewidths=.5,zorder=4)
      ax.axvline(0,color='#626B70',lw=.8);ax.grid(axis='x',color='#E0E5E8',lw=.6);ax.set_axisbelow(True)
      ax.set_yticks(range(4),labels);ax.set_ylim(3.6,-.6);ax.set_xlim(-1,3.6);ax.set_title(title,loc='left');ax.set_xlabel('RI increment (pp)')
    fig.legend(handles=[Line2D([],[],marker='D',ls='',color='#A44D2D',label='Full sample (n = 10)'),Line2D([],[],marker='|',ls='',color='#24536B',label='One participant deleted (n = 9)')],loc='outside lower center',ncol=2,frameon=False,fontsize=9)
    save(fig,'FigureS2')
