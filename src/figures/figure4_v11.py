"""Final paired forest plot; preserves the original paired interval values."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
def draw(data,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    with (Path(data)/'figures/Figure4_source.csv').open(encoding='utf-8-sig') as h:rows=list(csv.DictReader(h))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':9,'xtick.labelsize':9,'ytick.labelsize':9,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    combos=[('DB6',1),('DB6',2),('GRABMyo',1),('GRABMyo',2),('UniBo',1)]
    states=['original_full_source','matched_source_20draw_mean','matched_minus_original']
    fig,axes=plt.subplots(1,2,figsize=(8.9,4.6),sharey=True,layout='constrained',gridspec_kw={'width_ratios':[1.4,1]})
    record=[]
    for ax in axes:
     for yi in [0,2,4]:ax.axhspan(yi-.47,yi+.47,color='#F0F5F8',zorder=0)
     ax.axvline(0,color='#65717B',lw=.9,ls=(0,(4,3)),zorder=1)
     ax.grid(axis='x',color='#E4E8EB',lw=.6);ax.set_axisbelow(True)
     ax.set_ylim(4.55,-.55);ax.tick_params(axis='y',length=0)
     ax.spines['left'].set_visible(False)
    for yi,(dataset,budget) in enumerate(combos):
     for j,state in enumerate(states):
      row=next(r for r in rows if r['dataset']==dataset and int(r['budget'])==budget and r['state']==state)
      est,lo,hi=[float(row[k]) for k in ['estimate','ci_lower','ci_upper']];assert lo<=est<=hi
      ax=axes[0] if j<2 else axes[1];y=yi+([-0.13,0.13][j] if j<2 else 0)
      color=['#707A84','#267EA7','#B2633A'][j];marker=['o','s','D'][j]
      ax.errorbar(est,y,xerr=np.array([[est-lo],[hi-est]]),fmt=marker,color=color,ecolor=color,markersize=4.5,capsize=2.8,lw=1.15,markerfacecolor='white' if j==0 else color,markeredgewidth=1,zorder=3)
      record.append(dict(dataset=dataset,budget=budget,state=state,estimate=est,ci_lower=lo,ci_upper=hi))
    axes[0].set_yticks(range(5),[('UniBo-INAIL' if ds=='UniBo' else ds)+f'  {b} s' for ds,b in combos])
    axes[0].set_xlim(-1.4,4.1);axes[0].set_xticks([-1,0,1,2,3,4]);axes[0].set_title('A  Before and after matching',loc='left',pad=12)
    axes[0].set_xlabel('RI increment contrast TC − SC (pp)',labelpad=9)
    axes[1].set_xlim(-.3,1.3);axes[1].set_xticks([-.2,0,.4,.8,1.2]);axes[1].set_title('B  Paired change',loc='left',pad=12)
    axes[1].set_xlabel('Matched − original contrast (pp)',labelpad=9)
    legend=[Line2D([0],[0],marker='o',color='#707A84',markerfacecolor='white',markersize=5,lw=1,label='Original source'),Line2D([0],[0],marker='s',color='#267EA7',markersize=5,lw=1,label='Count-matched source'),Line2D([0],[0],marker='D',color='#B2633A',markersize=5,lw=1,label='Paired change')]
    fig.legend(handles=legend,loc='outside lower center',ncols=3,frameon=False,fontsize=9)
    for ext in ['png','svg','pdf']:fig.savefig(output/f'Figure4.{ext}',dpi=600,bbox_inches='tight')
    plt.close(fig)
    (output/'Figure4_values.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
