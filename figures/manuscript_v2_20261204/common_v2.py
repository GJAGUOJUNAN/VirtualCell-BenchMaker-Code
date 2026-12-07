"""Shared visual language; all science inputs are read-only frozen files."""
from pathlib import Path
import ast,contextlib,hashlib,json,re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm,ListedColormap,Normalize
from matplotlib.patches import Rectangle,FancyBboxPatch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import cnsplots as cns

OUT=Path(__file__).resolve().parent;REPO=OUT/'inputs_repository' if (OUT/'inputs_repository').exists() else OUT.parents[1];V1=REPO/'figures/manuscript_main_v1'
SOURCE=OUT/'source_data';PREVIEW=OUT/'previews';SUPP=OUT/'supplementary'
for p in [SOURCE,PREVIEW,SUPP]:p.mkdir(parents=True,exist_ok=True)
tree=ast.parse((V1/'common.py').read_text(encoding='utf-8'))
def constant(name):return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
COLORS=constant('MODEL_COLORS');TASK_COLORS=constant('TASK_COLORS')
TASKS={'A':('Genetic',['GEARS','GPerturb','PerturbNet','Squidiff','State','scDFM']),
 'B':('Chemical / stimulus',['CMonge','CPA','CRISP','CellOT','MAP','PRnet','chemCPA','scPILOT','scVIDR']),
 'C':('Dynamics',['MIOFlow','PROFET','TIGON','scChronos','scNODE']),
 'D':('Regulatory',['CellOracle','D-SPIN','RegVelo','scDiffusion'])}
MODELS=[m for _,models in TASKS.values() for m in models]
DATASETS=['D029','D036','D045','D007','D012','D015','D048','D054','D008','D027','D046','D059','D065','D055','D060']
BIO_DATASETS=['D029','D036','D045','D007','D012','D015','D048','D054']
BOARDS=['best','budget'];BOARD_LABEL={'best':'12 h','budget':'30 min'};SEEDS=[11017,22039,33071]
INK='#253F4A';MUTED='#5C737D';GOOD='#3A8B80';BAD='#BA736C';MISSING='#E7EBED';PURPLE='#8C83AD'
RATIO=LinearSegmentedColormap.from_list('relative_error',[GOOD,'#FAFAF8',BAD]);RATIO.set_bad(MISSING)
GAP=RATIO.reversed();GAP.set_bad(MISSING)
READS=set();CATALOG=json.loads((OUT/'figure_catalog.json').read_text(encoding='utf-8')) if (OUT/'figure_catalog.json').exists() else []

def read(path):
    p=Path(path);p=p if p.is_absolute() else REPO/p;READS.add(p)
    log=OUT/'inputs_used.json';items=json.loads(log.read_text(encoding='utf-8')) if log.exists() else {}
    items[p.relative_to(REPO).as_posix()]=sha(p);log.write_text(json.dumps(items,indent=2),encoding='utf-8')
    return pd.read_csv(p)
def old(name):return read(V1/'source_data'/name)
def bio(name):return read('validation/biological/results/'+name)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
@contextlib.contextmanager
def style():
    assert cns.__version__=='0.8.0'
    with cns.settings.context(font_family='sans-serif',font_sans_serif=['Arial'],svg_fonttype='none',pdf_fonttype=42,savefig_dpi=600,legend_fontsize=7,title_fontsize=9),plt.rc_context({'font.size':8,'axes.labelsize':7.5,'axes.labelweight':'bold','axes.titleweight':'bold','axes.linewidth':.65,'xtick.labelsize':7,'ytick.labelsize':7,'xtick.major.width':.6,'ytick.major.width':.6,'legend.frameon':False}):yield
def figure(height,title):
    fig=cns.figure(180,height,unit='mm');fig.text(.5,.985,title,ha='center',va='top',fontsize=11,fontweight='bold',color=INK);return fig
def axis(fig,rect,letter,title):
    ax=fig.add_axes(rect);ax.text(-.10,1.10,letter,transform=ax.transAxes,fontsize=11,fontweight='bold',color=INK)
    ax.set_title(title,loc='left',fontsize=8.4,pad=13,color=INK);ax.spines[['top','right']].set_visible(False);return ax
def foot(fig,text,y=.018):fig.text(.5,y,text,ha='center',va='center',fontsize=6.5,color=MUTED)
def matrix(ax,values,rows,cols,cmap=RATIO,norm=None,annotate=False,fmt=None,fontsize=6,missing='—'):
    values=np.asarray(values,dtype=float);masked=np.ma.masked_invalid(values)
    cmap=cmap.copy();cmap.set_bad(MISSING)
    mesh=ax.pcolormesh(np.arange(len(cols)+1),np.arange(len(rows)+1),masked,cmap=cmap,norm=norm,edgecolors='white',linewidth=.45,rasterized=False)
    ax.set(xlim=(0,len(cols)),ylim=(len(rows),0));ax.set_xticks(np.arange(len(cols))+.5,cols);ax.set_yticks(np.arange(len(rows))+.5,rows);ax.tick_params(length=0);ax.spines[:].set_visible(False)
    if annotate:
        for i in range(len(rows)):
            for j in range(len(cols)):
                value=values[i,j]
                if np.isfinite(value):
                    text=fmt(value) if fmt else f'{value:.1f}';tone=norm(value) if norm else .5
                    ax.text(j+.5,i+.53,text,ha='center',va='center',fontsize=fontsize,color='white' if tone<.12 or tone>.88 else INK)
                elif missing:ax.text(j+.5,i+.53,missing,ha='center',va='center',fontsize=fontsize,color='#8D9DA4')
    return mesh
def ratio_matrix(ax,frame,rows,cols,annotate=True,upper=6,fontsize=5.5):
    vals=frame.reindex(index=rows,columns=cols).to_numpy(dtype=float)
    z=np.log2(vals);norm=TwoSlopeNorm(vmin=-1,vcenter=0,vmax=upper)
    mesh=matrix(ax,z,rows,cols,norm=norm,annotate=False)
    if annotate:
        for i in range(len(rows)):
            for j in range(len(cols)):
                v=vals[i,j]
                if np.isfinite(v):
                    t=f'{v:.2g}' if v<100 else f'{v:.0f}' if v<1000 else f'{v/1000:.1f}k'
                    color='white' if norm(z[i,j])<.12 or norm(z[i,j])>.88 else INK
                    ax.text(j+.5,i+.53,t,ha='center',va='center',fontsize=fontsize,color=color)
    return mesh
def colorbar(fig,mesh,rect,label,ticks=None,labels=None):
    cb=fig.colorbar(mesh,cax=fig.add_axes(rect),orientation='horizontal',extend='both')
    if ticks is not None:cb.set_ticks(ticks,labels=labels)
    cb.set_label(label,fontsize=6.5,labelpad=3);cb.ax.tick_params(labelsize=6,length=2);cb.outline.set_linewidth(.4)
    if cb.solids is not None:cb.solids.set_edgecolor('face');cb.solids.set_linewidth(.1);cb.solids.set_rasterized(False)
    return cb
def color_models(ax,models):
    for tick,model in zip(ax.get_yticklabels(),models):tick.set_color(COLORS[model]);tick.set_fontweight('bold')
def clean_text(text):
    text=re.sub(r'\b(The|the|These|these|full|another|same|least)(?=\d)',r'\1 ',str(text))
    names='|'.join(re.escape(m) for m in sorted(MODELS,key=len,reverse=True))
    text=re.sub(r'\b(and|or|for|of|in|the|same|earlier|Earlier|Both|both)(?=(?:'+names+r')\b)',r'\1 ',text)
    text=re.sub(r'\b(All|all|Top|top|Source|source|Every|every|Figure|Figures|Across|across|within|Within|Only|only)(?=\d)',r'\1 ',str(text))
    text=re.sub(r'(?<=\d)(?=(?:models|datasets|fits|comparisons|conditions|predictions|genes|records|repeats|programs|seeds|epochs|folds|points|iterations)\b)',' ',text)
    text=re.sub(r'\b(12|24)h\b',r'\1 h',text);text=re.sub(r'\b30min\b','30 min',text)
    return text
def save(fig,number,slug,title,claim,caption,panels,main=True):
    directory=OUT if main else SUPP;stem=f'fig{number}_{slug}' if main else f'subfig{number}_{slug}'
    for artist in fig.findobj():
        if hasattr(artist,'set_rasterized'):artist.set_rasterized(False)
        if isinstance(artist,matplotlib.text.Text):artist.set_text(clean_text(artist.get_text()))
    fig.canvas.draw()
    for ext in ['pdf','svg','png']:cns.savefig(directory/(stem+'.'+ext),fig=fig,dpi=600,bbox_inches=None)
    cns.savefig(PREVIEW/(stem+'.png'),fig=fig,dpi=135,bbox_inches=None)
    assert '<image' not in (directory/(stem+'.svg')).read_text(encoding='utf-8')
    CATALOG[:]=[x for x in CATALOG if (x['number'],x['main'])!=(str(number),main)]
    CATALOG.append(dict(number=str(number),main=main,stem=(directory/stem).relative_to(OUT).as_posix(),title=clean_text(title),claim=clean_text(claim),caption=clean_text(caption),panels=panels,size_mm=(fig.get_size_inches()*25.4).round(4).tolist()))
    plt.close(fig);(OUT/'figure_catalog.json').write_text(json.dumps(CATALOG,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Rendered',stem,flush=True)
