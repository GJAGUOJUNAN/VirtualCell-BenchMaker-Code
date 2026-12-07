"""Integrate frozen external figures only. No fitting, selection or new tests."""
from pathlib import Path
import ast
import hashlib
import json
import shutil
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd
import cnsplots as cns
from pypdf import PdfReader, PdfWriter

OUT=Path(__file__).resolve().parent; REPO=OUT.parents[1]; EV=REPO/'external_validation'
S=OUT/'source_data'; S.mkdir(exist_ok=True); INPUTS=set()
SEEDS=[11017,22039,33071]; MARKERS=['o','^','s']
tree=ast.parse((REPO/'figures/manuscript_main_v1/common.py').read_text(encoding='utf-8'))
COLORS=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='MODEL_COLORS' for t in n.targets))
GROUPS=[('Jerber','New-donor stage prediction','12 donors / 3 pools', ['MIOFlow','PROFET','TIGON','scChronos','scNODE']),
 ('TCDD','Dose-matched mouse responses','15 treated mice + 3 shared vehicles',['CPA','scPILOT','scVIDR','CMonge','CellOT','PRnet','chemCPA','D-SPIN','scDiffusion']),
 ('Fergusson','Paired human immune response','6 donors / rotating folds',['CMonge','CRISP']),
 ('Atlas','Genetic response prediction','8 test mice / one Flexpool',['GEARS','GPerturb','PerturbNet','Squidiff','State','scDFM']),
 ('Cellarity','Known drugs in new cell lines','8 plates / 4 cell lines',['MAP']),
 ('Tcf4','Exploratory all-GEO case','Source-paper QC cohort unresolved',['CellOracle'])]

def read(path):
    p=REPO/path; INPUTS.add(p); return pd.read_csv(p)

def performance():
    items=[]
    for group,name in [('Jerber','EV01_seed_performance_and_cost.csv'),('TCDD','EV02_seed_performance_and_wall_time.csv'),('TCDD','EV03_seed_performance_and_wall_time.csv'),('Fergusson','EV04_seed_macro_comparison.csv')]:
        x=read('external_validation/figures/source_data/'+name);items.append(x[['model','seed','ratio']].assign(study=group))
    x=read('external_validation/genetic_followup_20261203/results/fit_scores.csv');x['ratio']=x.model_mse/x.baseline_mse;items.append(x[['model','seed','ratio']].assign(study='Atlas'))
    x=read('external_validation/native_completion_20261204/results/seed_scores.csv');assert x.complete.all();x['ratio']=x.model_mse/x.baseline_mse
    for model,group in [('MAP','Cellarity'),('CellOracle','Tcf4')]:items.append(x.loc[x.model==model,['model','seed','ratio']].assign(study=group))
    x=pd.concat(items,ignore_index=True);assert len(x)==72 and not x.duplicated(['study','model','seed']).any()
    x['classification']=np.where(x.study=='Tcf4','exploratory',np.where((x.study=='Fergusson')&(x.model=='CMonge'),'earlier_context_not_in_147_fits','primary_external_assessment'))
    x.to_csv(S/'EXT01_frozen_seed_ratios.csv',index=False);return x

def export(fig,name):
    fig.canvas.draw()
    for ext in ['pdf','svg','png']:cns.savefig(OUT/(name+'.'+ext),fig=fig,dpi=600,bbox_inches=None)
    (OUT/'previews').mkdir(exist_ok=True);cns.savefig(OUT/'previews'/(name+'.png'),fig=fig,dpi=135,bbox_inches=None)
    assert '<image' not in (OUT/(name+'.svg')).read_text(encoding='utf-8')
    plt.close(fig)

def overview(frame):
    fig=cns.figure(540,650); axes=fig.subplots(3,2);fig.subplots_adjust(left=.16,right=.97,top=.85,bottom=.165,wspace=.65,hspace=.88)
    fig.suptitle('External performance depends on the task and study',y=.985,fontsize=13,fontweight='bold')
    fig.text(.5,.945,'22 primary-summary models · 1 exploratory model · RegVelo: required inputs unverified',ha='center',fontsize=8,color='#4E6570')
    for letter,ax,(group,title,unit,models) in zip('ABCDEF',axes.flat,GROUPS):
        part=frame[frame.study==group];ax.text(-.28,1.20,letter,transform=ax.transAxes,fontsize=12,fontweight='bold')
        ax.set_title(title,loc='left',fontsize=9,fontweight='bold',pad=25)
        ax.text(0,1.08,unit,transform=ax.transAxes,fontsize=7,color='#5C727D')
        lo=min(.75,part.ratio.min()*.8);hi=max(1.25,part.ratio.max()*1.3)
        ax.axvspan(lo,1,color='#EAF3F0');ax.axvline(1,color='#6F838B',lw=.8,ls=(0,(3,2)))
        for i,m in enumerate(models):
            r=part[part.model==m].set_index('seed').loc[SEEDS]; assert len(r)==3
            ax.plot([r.ratio.min(),r.ratio.max()],[i,i],color=COLORS[m],lw=1.3)
            for j,(seed,marker) in enumerate(zip(SEEDS,MARKERS)):ax.scatter(r.loc[seed,'ratio'],i+(j-1)*.13,s=23,marker=marker,color=COLORS[m],edgecolor='white',lw=.3,zorder=3)
        ax.set_xscale('log');ax.set_xlim(lo,hi);ax.set_ylim(max(len(models)-.4,1.1),-.7)
        labels=[m+('†' if m=='scVIDR' and group=='TCDD' else '‡' if m in ['D-SPIN','scDiffusion'] else '*' if m=='CMonge' and group=='Fergusson' else '') for m in models]
        ax.set_yticks(range(len(models)),labels,fontweight='bold',fontsize=7.5)
        for label,m in zip(ax.get_yticklabels(),models):label.set_color(COLORS[m])
        candidates=[.5,.75,1,1.25,1.5,2,2.5] if hi<2.6 else [.25,.5,1,2,4,10,40,100,400,1000]
        ticks=[v for v in candidates if lo<=v<=hi]
        ax.xaxis.set_major_locator(FixedLocator(ticks));ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'));ax.minorticks_off()
        ax.set_xlabel('MSE / matched strong baseline (×)',fontsize=7.5,fontweight='bold');ax.grid(axis='x',color='#E2E9EC',lw=.5);ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        if group=='Cellarity':ax.text(.02,.12,'Fixed CPU budget; head not converged',transform=ax.transAxes,fontsize=7,color='#955F42')
        if group=='Tcf4':ax.set_facecolor('#F6F1EB');ax.text(.02,.12,'Exploratory; source QC unresolved',transform=ax.transAxes,fontsize=6.7,color='#955F42')
    fig.legend([Line2D([],[],ls='',marker=m,color='#526B78',ms=4) for m in MARKERS],list(map(str,SEEDS)),loc='lower center',bbox_to_anchor=(.5,.054),ncol=3,frameon=False,title='Computational seeds; lines show their range, not a confidence interval',title_fontsize=7,fontsize=7)
    fig.text(.5,.029,'† Development-data exposure disclosed   ‡ Seen-condition generation   * Earlier CMonge reference, not new fits',ha='center',fontsize=6.7,color='#536A75')
    fig.text(.5,.009,'Ratios are compared within each study. No pooled absolute-MSE ranking or universal validation claim.',ha='center',fontsize=6.8,color='#536A75')
    export(fig,'EXT01_external_performance_overview')

def costs():
    rows=[]
    def add(study,model,train=np.nan,infer=np.nan,host=np.nan,device=np.nan,backend='CPU',scope='native recorded intervals',feature_host=np.nan):
        rows.append(dict(study=study,model=model,training_s=train,inference_s=infer,host_gib=host,npu_tensor_gib=device,backend=backend,clock_scope=scope,feature_host_gib=feature_host))
    x=read('external_validation/results/temporal/recorded_costs.csv')
    for m,g in x.groupby('model'):add('Jerber',m,g.training_seconds.median(),g.inference_seconds.median(),g.peak_rss_kib.median()/1024**2)
    x=read('external_validation/figures/source_data/EV02_measured_resources.csv')
    for r in x.itertuples():add('TCDD',r.model,r.median_training_s,r.median_inference_ms/1000,r.median_peak_host_gib,r.median_device_mib/1024 if r.backend=='Ascend910B4' else np.nan,r.backend,'Recovered inference only; training/RSS missing' if r.model in ['CellOT','PRnet','chemCPA'] else 'native intervals; inference includes output')
    x=read('external_validation/figures/source_data/EV03_measured_fit_resources.csv')
    for m,g in x.groupby('model'):add('TCDD',m,g.training_seconds.median(),g.inference_seconds.median(),g.peak_host_gib.median(),g.peak_device_mib.median()/1024 if m=='scDiffusion' else np.nan,'NPU' if m=='scDiffusion' else 'CPU','seen-condition generation')
    x=read('external_validation/figures/source_data/EV04_CRISP_measured_costs.csv')
    add('Fergusson','CRISP',x.training_seconds.median(),x.inference_seconds.median(),x.peak_rss_kib.median()/1024**2,x.feature_peak_npu_allocated_bytes.median()/1024**3,'CPU head + NPU features','head fit includes setup/validation; cold feature charge separate',x.feature_process_peak_rss_kib.median()/1024**2)
    for folder in ['genetic_followup_20261203','native_completion_20261204']:
        x=read('external_validation/'+folder+'/results/resource_costs.csv')
        for m,g in x.groupby('model'):
            group='Atlas' if folder.startswith('genetic') else 'Cellarity' if m=='MAP' else 'Tcf4'
            npu=(g.backend=='npu').any();add(group,m,g.training_seconds.median(),g.inference_seconds.median(),g.peak_rss_kib.median()/1024**2,g.peak_npu_allocated_bytes.median()/1024**3 if npu else np.nan,'NPU' if npu else 'CPU','actual updates excluding cold encoding charge' if m=='MAP' else 'native recorded intervals')
    x=pd.DataFrame(rows);assert len(x)==23
    order=[(study,m) for study,_,_,models in GROUPS for m in models if (study,m)!=('Fergusson','CMonge')]
    x=x.set_index(['study','model']).loc[order].reset_index();x.to_csv(S/'EXT02_recorded_resource_medians.csv',index=False)
    fig=cns.figure(540,570); axes=fig.subplots(1,3);fig.subplots_adjust(left=.23,right=.98,top=.87,bottom=.14,wspace=.36)
    fig.suptitle('Recorded computational resources across external tasks',y=.985,fontweight='bold',fontsize=12)
    fig.text(.5,.948,'Native clocks and CPU / NPU backends differ; these are recorded costs, not standardized speed rankings',ha='center',fontsize=7.3,color='#536A75')
    ys=[];y=0;previous=None
    for r in x.itertuples():
        if previous is not None and previous!=r.study:y+=.8
        ys.append(y);y+=1;previous=r.study
    for ax,letter,title in zip(axes,'ABC',['Native fit interval','Native inference interval','Measured peak memory']):
        ax.text(-.20,1.08,letter,transform=ax.transAxes,fontsize=12,fontweight='bold');ax.set_title(title,loc='left',fontsize=8.5,fontweight='bold',pad=14)
        ax.set_ylim(y-.4,-.8);ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='x',color='#E4E9EB',lw=.5);ax.set_xscale('log');ax.minorticks_off()
        for k,(study,_,_,_) in enumerate(GROUPS):
            subset=[pos for pos,s in zip(ys,x.study) if s==study]
            if k%2 and subset:ax.axhspan(min(subset)-.45,max(subset)+.45,color='#F1F4F5',zorder=0)
    for i,r in enumerate(x.itertuples()):
        for ax,col in zip(axes[:2],['training_s','inference_s']):
            value=getattr(r,col)
            if pd.notna(value) and value>0:ax.scatter(value,ys[i],s=26,color=COLORS[r.model],edgecolor='white',lw=.3,zorder=3)
            else:ax.text(.08,ys[i],'—',transform=ax.get_yaxis_transform(),fontsize=8,color='#8B989D',va='center')
        for col,marker,offset in [('host_gib','o',-.13),('npu_tensor_gib','s',.13)]:
            value=getattr(r,col)
            if pd.notna(value) and value>0:axes[2].scatter(value,ys[i]+offset,s=22,marker=marker,facecolor=COLORS[r.model] if marker=='o' else 'white',edgecolor=COLORS[r.model],lw=.7,zorder=3)
        if r.model=='CRISP':axes[2].scatter(r.feature_host_gib,ys[i]-.13,marker='D',s=20,color=COLORS[r.model],zorder=3)
        if pd.isna(r.host_gib):axes[2].text(.08,ys[i],'—',transform=axes[2].get_yaxis_transform(),fontsize=8,color='#8B989D',va='center')
    labels=[f'{r.study} | {r.model}'+('†' if r.model in ['CellOT','chemCPA','PRnet'] else '*' if r.model=='CRISP' else '‡' if r.model=='CellOracle' else '') for r in x.itertuples()]
    axes[0].set_yticks(ys,labels,fontsize=6.8,fontweight='bold')
    for ax in axes[1:]:ax.set_yticks(ys,['']*len(ys))
    for ax,label,ticks in zip(axes,['Time (s)','Time (s)','Memory (GiB)'],[[1,10,100,1000,10000],[.001,.01,.1,1,10,100,1000],[.01,.1,1,10,100]]):
        lo,hi=ax.get_xlim();ticks=[v for v in ticks if lo<=v<=hi];ax.set_xticks(ticks,[f'{v:g}' for v in ticks]);ax.set_xlabel(label,fontweight='bold',fontsize=8)
    handles=[Line2D([],[],marker='o',ls='',color='#526A76',label='Parent RSS'),Line2D([],[],marker='s',ls='',mfc='white',color='#526A76',label='NPU tensors'),Line2D([],[],marker='D',ls='',color='#526A76',label='CRISP feature-process RSS')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.072),ncol=3,frameon=False,fontsize=7)
    fig.text(.5,.052,'† Recovered inference; original training / RSS unrecorded   * Head and feature-process memory shown separately',ha='center',fontsize=6.7,color='#536A75')
    fig.text(.5,.031,'‡ Exploratory CellOracle   — Missing record   CPU device memory is inapplicable; no zero memory or energy imputed',ha='center',fontsize=6.7,color='#536A75')
    fig.text(.5,.011,'MAP: unconverged fixed CPU-budget head; cold encoding cost is separate. See detailed clock definitions in the legends.',ha='center',fontsize=6.7,color='#536A75')
    export(fig,'EXT02_recorded_computational_resources')

DETAILS=[('external_validation/figures','EV01_external_donor_prediction','EXTS01_Jerber_donors'),('external_validation/figures','EV02_external_mouse_prediction_and_cost','EXTS02_TCDD_prediction'),('external_validation/figures','EV03_external_conditional_generation','EXTS03_TCDD_generation'),('external_validation/figures','EV04_external_paired_human_donors','EXTS04_paired_human_donors'),('external_validation/genetic_followup_20261203/figures','EVG01_independent_genetic_validation','EXTS05_genetic_mice'),('external_validation/genetic_followup_20261203/figures','EVG02_measured_computational_efficiency','EXTS06_genetic_resources'),('external_validation/native_completion_20261204/figures','EVN02_MAP_external_chemical_contexts','EXTS07_MAP_budget'),('external_validation/native_completion_20261204/figures','EVN01_CellOracle_Tcf4_external_case','EXTS08_CellOracle_exploratory')]

def bundle():
    dest=OUT/'supplementary';dest.mkdir(exist_ok=True);code=OUT/'code/original_renderers';code.mkdir(parents=True,exist_ok=True)
    for folder,old,new in DETAILS:
        for ext in ['pdf','svg','png']:
            p=REPO/folder/(old+'.'+ext);INPUTS.add(p);shutil.copyfile(p,dest/(new+'.'+ext))
    for folder in sorted({f for f,_,_ in DETAILS}):
        target=code/Path(folder).parent.name;target.mkdir(exist_ok=True)
        for pattern in ['*.py','README.md','requirements.txt']:
            for p in (REPO/folder).glob(pattern):shutil.copyfile(p,target/p.name)
        src=REPO/folder/'source_data'
        if src.exists():shutil.copytree(src,target/'source_data',dirs_exist_ok=True)
    writer=PdfWriter()
    names=['EXT01_external_performance_overview','EXT02_recorded_computational_resources']
    for name in names:writer.append(str(OUT/(name+'.pdf')),outline_item=name)
    for _,_,name in DETAILS:writer.append(str(dest/(name+'.pdf')),outline_item=name)
    with (OUT/'External_validation_complete_figure_set.pdf').open('wb') as f:writer.write(f)
    assert len(PdfReader(OUT/'External_validation_complete_figure_set.pdf').pages)==10
    # A navigation contact sheet; all individual PDF/SVG scientific figures remain vector.
    fig,axes=plt.subplots(5,2,figsize=(11,17));fig.subplots_adjust(left=.02,right=.98,top=.97,bottom=.01,hspace=.15,wspace=.05)
    paths=[OUT/'previews'/(n+'.png') for n in names]+[dest/(n+'.png') for _,_,n in DETAILS]
    for ax,path,name in zip(axes.flat,paths,names+[n for _,_,n in DETAILS]):ax.imshow(plt.imread(path));ax.axis('off');ax.set_title(name,fontsize=8,fontweight='bold')
    fig.savefig(OUT/'Figure_set_contact_sheet.png',dpi=150);plt.close(fig)

def main():
    with cns.settings.context(font_family='sans-serif',font_sans_serif=['Arial'],svg_fonttype='none',pdf_fonttype=42),plt.rc_context({'font.size':8,'axes.linewidth':.65,'xtick.labelsize':7,'axes.labelweight':'bold'}):
        overview(performance());costs();bundle()
    INPUTS.add(REPO/'figures/manuscript_main_v1/common.py')
    manifest={'scope':'Visualization integration only; no models or new statistical tests', 'primary_models':22,'primary_fit_scores':135,'exploratory_CellOracle_fits':12,'all_new_fit_scores_including_exploratory':147,'earlier_CMonge_context_fits_not_added':9,'original_scores_modified':False,'figures':2,'supplementary_figures':8,'sources_sha256':{p.relative_to(REPO).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(INPUTS)}}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(json.dumps({'status':'INTEGRATED','main_figures':2,'supporting_figures':8,'pdf_pages':10}))

if __name__=='__main__':main()
