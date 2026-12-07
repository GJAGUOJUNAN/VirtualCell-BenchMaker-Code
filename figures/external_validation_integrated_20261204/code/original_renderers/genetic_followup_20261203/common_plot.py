"""cnsplots layout, fixed model language, source tables and editable vectors."""
import ast,contextlib,hashlib,json,shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
import numpy as np,pandas as pd,cnsplots as cns
OUT=Path(__file__).resolve().parent;ROOT=OUT.parent;REPO=ROOT.parents[1]
MODELS=['GEARS','GPerturb','PerturbNet','Squidiff','State','scDFM'];SEEDS=[11017,22039,33071]
tree=ast.parse((REPO/'figures/manuscript_main_v1/common.py').read_text(encoding='utf-8'))
COLORS=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='MODEL_COLORS' for t in n.targets))
CMAP=LinearSegmentedColormap.from_list('error_ratio',['#3B8A87','#F8FAFA','#B55E57']);CMAP.set_bad('#EDF0F2')
NORM=Normalize(-2,2)

@contextlib.contextmanager
def style():
    with cns.settings.context(font_family='sans-serif',font_sans_serif=['Arial'],svg_fonttype='none',pdf_fonttype=42,savefig_dpi=600,legend_fontsize=7,title_fontsize=9),plt.rc_context({
        'font.size':8,'axes.labelsize':7.5,'axes.labelweight':'bold','axes.titleweight':'bold','axes.linewidth':.65,'xtick.labelsize':7,'ytick.labelsize':7,'xtick.major.width':.6,'ytick.major.width':.6}):yield

def load(allow_partial=False):
    fits=pd.read_csv(ROOT/'results/fit_scores.csv');units=pd.read_csv(ROOT/'results/unit_scores.csv');cost=pd.read_csv(ROOT/'results/resource_costs.csv')
    assert not fits.duplicated(['model','seed']).any() and set(fits.model)<=set(MODELS)
    assert fits.independent_test_animals.eq(8).all() and fits.targets.eq(8).all()
    if not allow_partial:assert set(zip(fits.model,fits.seed))=={(m,s) for m in MODELS for s in SEEDS},'Wait for the18 frozen native fits; use --allow-partial only for labeled layout previews'
    fits['ratio']=fits.model_mse/fits.baseline_mse
    panel=json.loads((ROOT/'sources/Panel_Inventory.json').read_text(encoding='utf-8'))[0]
    animal=units.groupby(['model','seed','mouse'],as_index=False)[['model_mse','baseline_mse']].mean();animal['ratio']=animal.model_mse/animal.baseline_mse
    target=units.groupby(['model','seed','target'],as_index=False)[['model_mse','baseline_mse']].mean();target['ratio']=target.model_mse/target.baseline_mse
    return fits,animal,target,cost,panel

def tidy(ax,title):
    ax.set_title(title,loc='left',fontweight='bold',fontsize=8.5,pad=9);ax.spines[['top','right']].set_visible(False)

def model_ticks(ax):
    ax.set_yticks(np.arange(len(MODELS)),MODELS,fontweight='bold',fontsize=7.2)
    for label,model in zip(ax.get_yticklabels(),MODELS):label.set_color(COLORS[model])

def heatmap(ax,frame,key,columns):
    median=frame.groupby(['model',key]).ratio.median().unstack(key).reindex(index=MODELS,columns=columns)
    values=median.to_numpy();display=np.log2(np.maximum(values,np.finfo(float).tiny))
    mesh=ax.pcolormesh(np.arange(len(columns)+1),np.arange(len(MODELS)+1),np.ma.masked_invalid(display),cmap=CMAP,norm=NORM,edgecolors='white',linewidth=.65,rasterized=False)
    ax.set_xlim(0,len(columns));ax.set_ylim(len(MODELS),0);ax.set_yticks(np.arange(len(MODELS))+.5,MODELS,fontweight='bold',fontsize=7.2)
    for label,model in zip(ax.get_yticklabels(),MODELS):label.set_color(COLORS[model])
    for i,model in enumerate(MODELS):
        for j,column in enumerate(columns):
            value=values[i,j]
            if not np.isfinite(value):ax.text(j+.5,i+.53,'—',ha='center',va='center',fontsize=7,color='#9BA6AA');continue
            text=f'{value:.1f}' if value<10 else f'{value:.0f}'
            ax.text(j+.5,i+.54,text,ha='center',va='center',fontsize=6.8,color='white' if abs(display[i,j])>1.25 else '#26363D')
            seeds=frame[(frame.model==model)&(frame[key]==column)]
            if len(seeds)==3 and seeds.ratio.lt(.99).all():ax.plot(j+.83,i+.17,'o',ms=2,color='#172D32')
    ax.tick_params(length=0);ax.spines[:].set_visible(False)
    return mesh,median

def save(fig,name,inputs,partial=False):
    folder=OUT/'drafts' if partial else OUT;folder.mkdir(parents=True,exist_ok=True)
    if partial:fig.text(.5,.012,'IN PROGRESS — only available fits are shown',ha='center',color='#8C4D3D',fontsize=7,fontweight='bold')
    fig.canvas.draw()
    for ext in ['pdf','png']:cns.savefig(folder/(name+'.'+ext),fig=fig,bbox_inches=None,dpi=600)
    preview=folder/'previews';preview.mkdir(exist_ok=True)
    cns.savefig(preview/(name+'.png'),fig=fig,bbox_inches=None,dpi=130)
    mode='cnsplots' if shutil.which('mutool') else 'cnsplots public exporter, native Matplotlib SVG fallback'
    try:cns.savefig(folder/(name+'.svg'),fig=fig,bbox_inches=None)
    except FileNotFoundError as e:
        if e.filename and 'mutool' not in str(e.filename):raise
        fig.savefig(folder/(name+'.svg'),bbox_inches=None);mode='Matplotlib editable SVG; mutool unavailable'
    svg=(folder/(name+'.svg')).read_text(encoding='utf-8');assert '<image' not in svg,'Scientific panels must remain vector geometry'
    record=dict(figure=name,partial=partial,cnsplots=cns.__version__,svg_export=mode,dimensions_inches=fig.get_size_inches().tolist(),source_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    (folder/(name+'_provenance.json')).write_text(json.dumps(record,indent=2),encoding='utf-8');plt.close(fig);print(json.dumps(record),flush=True)
