"""Latest frozen multi-model external main figure; visualization only."""
import hashlib
import json
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch
from matplotlib.ticker import FixedLocator, FuncFormatter
from pypdf import PdfReader, PdfWriter
from common import OUT, REPO, SOURCE, SEEDS, MODEL_COLORS, style_context, cns, plt, np, pd

NAME='figure_8_external_validation'
INPUTS=set()

def read(relative):
    path=REPO/relative;INPUTS.add(path);return pd.read_csv(path)

def load():
    base='external_validation/figures/source_data/'
    panels=[]
    for study,files in [('Jerber',['EV01_seed_performance_and_cost.csv']),('TCDD',['EV02_seed_performance_and_wall_time.csv','EV03_seed_performance_and_wall_time.csv']),('Fergusson',['EV04_seed_macro_comparison.csv'])]:
        for file in files:
            x=read(base+file);panels.append(x[['model','seed','ratio']].assign(study=study))
    x=read('external_validation/genetic_followup_20261203/results/fit_scores.csv')
    x['ratio']=x.model_mse/x.baseline_mse;panels.append(x[['model','seed','ratio']].assign(study='Atlas'))
    x=read('external_validation/native_completion_20261204/results/seed_scores.csv')
    x=x[x.model=='MAP'];assert x.complete.all() and len(x)==3
    x['ratio']=x.model_mse/x.baseline_mse;panels.append(x[['model','seed','ratio']].assign(study='Cellarity'))
    result=pd.concat(panels,ignore_index=True)
    assert len(result)==69 and result.model.nunique()==22
    assert not result.duplicated(['study','model','seed']).any()
    assert np.isfinite(result.ratio).all() and result.ratio.gt(0).all()
    result['assessment']='Primary external assessment'
    result.loc[(result.study=='Fergusson')&(result.model=='CMonge'),'assessment']='Earlier matched reference; not added to147 fits'
    result.to_csv(SOURCE/(NAME+'_seed_ratios.csv'),index=False)
    coverage=read('external_validation/native_completion_20261204/results/all24_model_coverage.csv')
    assert len(coverage)==24 and coverage.accepted_for_primary_external_summary.sum()==22
    coverage.to_csv(SOURCE/(NAME+'_coverage.csv'),index=False)
    return result,coverage

def forest(ax,data,models,study):
    part=data[data.study==study];lo=min(.75,part.ratio.min()*.82);hi=max(1.3,part.ratio.max()*1.25)
    ax.axvspan(lo,1,color='#E7F1EE');ax.axvline(1,color='#6B818A',ls=(0,(3,2)),lw=.8)
    for i,model in enumerate(models):
        values=part[part.model==model].set_index('seed').loc[list(SEEDS)]
        color=MODEL_COLORS[model]
        ax.plot([values.ratio.min(),values.ratio.max()],[i,i],lw=1.35,color=color)
        for j,(seed,marker) in enumerate(zip(SEEDS,['o','^','s'])):
            ax.scatter(values.loc[seed,'ratio'],i+(j-1)*.13,marker=marker,s=24,color=color,edgecolor='white',lw=.35,zorder=3)
    ax.set_xscale('log');ax.set_xlim(lo,hi);ax.set_ylim(max(len(models)-.4,1.1),-.7)
    labels=[m+('†' if m=='scVIDR' else '‡' if m in ['D-SPIN','scDiffusion'] else '*' if study=='Fergusson' and m=='CMonge' else '') for m in models]
    ax.set_yticks(range(len(models)),labels,fontweight='bold',fontsize=7.2)
    for tick,m in zip(ax.get_yticklabels(),models):tick.set_color(MODEL_COLORS[m])
    candidates=[.5,.75,1,1.25,1.5,2,2.5] if hi<2.6 else [.25,.5,1,2,4,10,40,100,400,1000]
    ticks=[v for v in candidates if lo<=v<=hi];ax.xaxis.set_major_locator(FixedLocator(ticks));ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'));ax.minorticks_off()
    ax.set_xlabel('MSE / matched strong baseline (×)',fontsize=7.2,fontweight='bold')
    ax.grid(axis='x',color='#E1E8EB',lw=.5);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)

def coverage_panel(ax,coverage):
    ax.set(xlim=(0,4),ylim=(7.1,-1.5));ax.axis('off')
    colors={'primary':'#D7E7E1','exploratory':'#F1DDC4','unavailable':'#E3E7EA'}
    for i,row in enumerate(coverage.itertuples()):
        col=i%4;line=i//4
        state='primary' if row.accepted_for_primary_external_summary else 'exploratory' if row.model=='CellOracle' else 'unavailable'
        ax.add_patch(Rectangle((col+.025,line+.035),.95,.87,facecolor=colors[state],edgecolor='white',lw=.6))
        ax.text(col+.5,line+.47,row.model,ha='center',va='center',fontsize=6.4,fontweight='bold',color='#294750')
    ax.text(0,-.85,'22 / 24',fontweight='bold',fontsize=18,color='#3F776D',va='center')
    ax.text(1.65,-.85,'primary-summary models\n135 scored native fits',fontsize=7.1,color='#405D69',va='center')
    ax.legend(handles=[Patch(facecolor=colors[k],label=t) for k,t in [('primary','Primary'),('exploratory','Exploratory'),('unavailable','Input gap')]],loc='lower center',bbox_to_anchor=(.5,-.01),ncol=3,frameon=False,fontsize=6.2,handlelength=.9,handletextpad=.3,columnspacing=.7)

def main():
    assert cns.__version__=='0.8.0','Use the pinned CNSPlots0.8.0 environment'
    data,coverage=load()
    with style_context():
        fig=cns.figure(180,235,unit='mm')
        fig.text(.5,.985,'External validation across native model tasks',ha='center',va='top',fontsize=11,fontweight='bold')
        axes=[fig.add_axes([x,y,.32,.16]) for y in [.75,.465,.18] for x in [.15,.64]]
        a,b,c,d,e,f=axes
        for letter,ax in zip('abcdef',axes):
            ax.text(-.29,1.26,letter,transform=ax.transAxes,fontsize=11,fontweight='bold')
        definitions=[(a,'Frozen model coverage','Latest completed external assessments'),(b,'New-donor stage prediction','Jerber · 12 test donors / 3 pools'),(c,'Drug-response assessment','TCDD · 15 treated mice + 3 shared vehicles'),(d,'Paired human response','Fergusson · 6 donors / rotating folds'),(e,'Genetic response prediction','Atlas · 8 test mice / one Flexpool'),(f,'New cell-line contexts','Cellarity · 8 plates / 4 cell lines')]
        for ax,title,subtitle in definitions:
            ax.set_title(title,loc='left',fontsize=8.6,fontweight='bold',pad=24)
            ax.text(0,1.06,subtitle,transform=ax.transAxes,fontsize=6.6,color='#526C78')
        coverage_panel(a,coverage)
        forest(b,data,['MIOFlow','PROFET','TIGON','scChronos','scNODE'],'Jerber')
        forest(c,data,['CPA','scPILOT','scVIDR','CMonge','CellOT','PRnet','chemCPA','D-SPIN','scDiffusion'],'TCDD')
        forest(d,data,['CMonge','CRISP'],'Fergusson')
        forest(e,data,['GEARS','GPerturb','PerturbNet','Squidiff','State','scDFM'],'Atlas')
        forest(f,data,['MAP'],'Cellarity')
        f.text(.02,.11,'Fixed CPU budget; native head not converged',transform=f.transAxes,fontsize=6.4,color='#946143')
        # Footer space is separate from native panel decorations.
        fig.legend(handles=[Line2D([],[],ls='',marker=m,color='#59727D',ms=3.6,label=str(s)) for s,m in zip(SEEDS,['o','^','s'])],ncol=3,loc='lower center',bbox_to_anchor=(.51,.062),frameon=False,fontsize=6.7,title='Computational seeds; lines = range, not confidence intervals',title_fontsize=6.5)
        fig.text(.5,.035,'† Development-data exposure disclosed   ‡ Seen-condition generation   * Earlier CMonge reference',ha='center',fontsize=6.2,color='#526C78')
        fig.text(.5,.014,'CellOracle remains exploratory; RegVelo lacks verified inputs. Compare ratios within each study.',ha='center',fontsize=6.3,color='#526C78')
        for ext in ['pdf','svg','png']:cns.savefig(OUT/(NAME+'.'+ext),fig=fig,dpi=600,bbox_inches=None)
        cns.savefig(OUT/'previews'/(NAME+'.png'),fig=fig,dpi=145,bbox_inches=None)
        size=fig.get_size_inches().tolist();plt.close(fig)
    assert '<image' not in (OUT/(NAME+'.svg')).read_text(encoding='utf-8')
    writer=PdfWriter();old=OUT/'main_figures.pdf';assert len(PdfReader(old).pages)==7
    writer.append(str(old),outline_item='Original Figures1–7');writer.append(str(OUT/(NAME+'.pdf')),outline_item='Figure8: multi-model external validation')
    with (OUT/'main_figures_with_external_v2.pdf').open('wb') as stream:writer.write(stream)
    INPUTS.add(Path(__file__).resolve());INPUTS.add(OUT/'common.py')
    manifest={'figure':NAME,'cnsplots':cns.__version__,'size_inches':size,'primary_models':22,'primary_native_fit_scores':135,'exploratory_models':['CellOracle'],'input_gap_models':['RegVelo'],'new_training':False,'new_statistical_tests':False,'new_score_calculation':False,'seed_points':69,'model_study_cases':23,'earlier_CMonge_reference_not_new_fits':True,'sources_sha256':{p.relative_to(REPO).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(INPUTS)}}
    (OUT/(NAME+'_manifest.json')).write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(json.dumps(manifest))

if __name__=='__main__':main()
