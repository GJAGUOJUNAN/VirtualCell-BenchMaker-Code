"""Shared publication layout; use the established manuscript colours and type."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import cnsplots as cns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT=Path(__file__).resolve().parent;ROOT=OUT.parent
sys.path.insert(0,str(ROOT.parent/'genetic_followup_20261203/figures'))
from common_plot import style,COLORS,CMAP,NORM

SEEDS=[11017,22039,33071];MARKERS={11017:'o',22039:'^',33071:'s'}
ROLE_COLORS=['#BDD8D2','#E8DCB9','#CBDDEB']

def load(model):
    fits=pd.read_csv(ROOT/'results/fit_scores.csv');units=pd.read_csv(ROOT/'results/unit_scores.csv');cost=pd.read_csv(ROOT/'results/resource_costs.csv');seeds=pd.read_csv(ROOT/'results/seed_scores.csv')
    fits=fits[fits.model==model];units=units[units.model==model];cost=cost[cost.model==model];seeds=seeds[seeds.model==model]
    assert len(fits)==12 and set(fits.seed)==set(SEEDS) and seeds.complete.all(), 'Render final figure only after all predeclared fits'
    unit=units.groupby(['seed','unit'],as_index=False)[['model_mse','baseline_mse']].mean();unit['ratio']=unit.model_mse/unit.baseline_mse
    design=json.loads((ROOT/'protocol/design.json').read_text(encoding='utf-8'))[model]
    return fits,units,unit,cost,seeds,design

def tidy(ax,title):
    ax.set_title(title,loc='left',fontweight='bold',fontsize=8.2,pad=9);ax.spines[['top','right']].set_visible(False)

def roles(ax,groups,validation,wt_only=None):
    for i,group in enumerate(groups):
        for j,column in enumerate(groups if wt_only is None else ['1','2','3','4','5']):
            state=2 if column==group else 1 if column==validation[group] else 0
            ax.add_patch(__import__('matplotlib').patches.Rectangle((j,i),1,1,facecolor=ROLE_COLORS[state],edgecolor='white',lw=1.5))
            ax.text(j+.5,i+.5,['Train','Val','Test'][state],ha='center',va='center',fontsize=6.9,fontweight='bold',color='#2F4853')
    columns=groups if wt_only is None else ['1','2','3','4','5']
    ax.set(xlim=(0,len(columns)),ylim=(len(groups),0));ax.set_xticks(np.arange(len(columns))+.5,[g+('*' if g==wt_only else '') for g in columns],fontweight='bold');ax.set_yticks(np.arange(len(groups))+.5,['Test '+g for g in groups],fontweight='bold');ax.tick_params(length=0);ax.spines[:].set_visible(False)
    ax.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(ROLE_COLORS,['Training','Validation','Test'])],ncol=3,frameon=False,fontsize=6.2,handlelength=1,handletextpad=.3,columnspacing=.9,loc='upper center',bbox_to_anchor=(.5,-.33))

def forest(ax,units,order,model,labels):
    color=COLORS[model];ax.axvline(1,color='#6E858F',ls=(0,(3,2)),lw=.8)
    for i,unit in enumerate(order):
        rows=units[units.unit==unit];assert len(rows)==3
        ax.plot([rows.ratio.min(),rows.ratio.max()],[i,i],lw=1.4,color=color)
        for j,seed in enumerate(SEEDS):
            row=rows[rows.seed==seed];ax.scatter(row.ratio,i+(j-1)*.14,s=24,c=color,marker=MARKERS[seed],edgecolors='white',linewidths=.35,zorder=3)
    low=min(.55,units.ratio.min()*.8);high=max(1.65,units.ratio.max()*1.20)
    ax.set_xscale('log');ax.set(xlim=(low,high),ylim=(len(order)-.5,-.5));ax.set_yticks(range(len(order)),labels,fontweight='bold');ax.set_xlabel('MSE / strong baseline (×)');ax.set_ylabel('')
    ticks=[v for v in [.1,.25,.5,.75,1,1.5,2,4,10,20,40,100] if low<=v<=high];ax.set_xticks(ticks,[f'{v:g}' for v in ticks]);ax.minorticks_off();ax.grid(axis='x',color='#E3E9EC',lw=.5);ax.set_axisbelow(True)
    if len(ticks)>6:
        ticks=[v for v in [.0625,.25,1,4,16,64,256,1024,4096] if low<=v<=high]
        ax.set_xticks(ticks,[f'{v:g}' for v in ticks])
    ax.legend(handles=[Line2D([],[],ls='',marker=MARKERS[s],color=color,ms=4,label=str(s)) for s in SEEDS],ncol=3,loc='upper center',bbox_to_anchor=(.5,-.35),frameon=False,fontsize=6.5,handletextpad=.2,columnspacing=.6,title='Computational seeds; line = range',title_fontsize=6.3)

def costs(ax,cost,model):
    columns=['training_seconds','validation_seconds','inference_seconds','launch_to_exit_wall_seconds'];names=['Fit','Validate','Infer','Job wall'];colors=ROLE_COLORS+['#617B87']
    if model=='MAP':
        columns=['actual_feature_cache_access_seconds']+columns;names=['SE prep/access','Updates','Validate','Infer','Job wall'];colors=['#AA9CA5']+colors
    for i,(column,color) in enumerate(zip(columns,colors)):
        values=cost[column].dropna();assert len(values)==12 and values.gt(0).all()
        ax.plot([values.min(),values.max()],[i,i],lw=1.4,color=color)
        ax.scatter(values.median(),i,s=30,c=color,edgecolor='#4F6672',lw=.4,zorder=3)
        ax.text(1.03,i,f'{values.median():.2f}',transform=ax.get_yaxis_transform(),va='center',fontsize=6.8,color='#2F4853')
    ax.set_xscale('log');ax.set_yticks(range(len(columns)),names,fontweight='bold');ax.set_ylim(len(columns)-.4,-.6);ax.set_xlabel('Time (s; median and fit range)');ax.grid(axis='x',color='#E3E9EC',lw=.5);ax.set_axisbelow(True);ax.minorticks_off()
    lo,hi=ax.get_xlim();ticks=[v for v in [.01,.03,.1,.3,1,3,10,30,100,300,1000,3000,10000] if lo<=v<=hi]
    if len(ticks)>6:ticks=[v for v in ticks if v in [.01,.1,1,10,100,1000,10000]]
    ax.set_xticks(ticks,[f'{v:g}' for v in ticks])
    median=cost.peak_rss_kib.median()/1024**2
    ax.text(.5,-.41,f'CPU: 8 threads / fit · median peak parent RSS: {median:.2f} GiB',transform=ax.transAxes,ha='center',fontsize=6.3,color='#536A74')

def save(fig,name,model):
    fig.canvas.draw();previews=OUT/'previews';previews.mkdir(exist_ok=True)
    for ext in ['pdf','svg','png']:cns.savefig(OUT/(name+'.'+ext),fig=fig,bbox_inches=None,dpi=600)
    cns.savefig(previews/(name+'.png'),fig=fig,bbox_inches=None,dpi=130)
    assert '<image' not in (OUT/(name+'.svg')).read_text(encoding='utf-8')
    prefix='EVN01_' if model=='CellOracle' else 'EVN02_'
    inputs=sorted((OUT/'source_data').glob(prefix+'*.csv'))+[ROOT/'protocol/design.json']
    if model=='CellOracle':inputs.append(ROOT/'protocol/CellOracle_QC_review_disposition.json')
    record=dict(figure=name,model=model,complete_native_fits=12,cnsplots=cns.__version__,size_inches=fig.get_size_inches().tolist(),
        source_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},vector_panels=True)
    if model=='CellOracle':record['assessment_status']='EXPLORATORY_ALL_ACCESSION_SOURCE_QC_REVIEW_REQUIRED'
    (OUT/(name+'_provenance.json')).write_text(json.dumps(record,indent=2),encoding='utf-8');print(json.dumps(record),flush=True)
