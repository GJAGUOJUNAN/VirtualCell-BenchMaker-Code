"""Fifteen former resource pages consolidated into five unfiltered atlases."""
from common_v2 import *
import supplement_visual_style as v
from supporting import resource_rows
from matplotlib.ticker import FuncFormatter

def render_group(n):
    v.OUTPUT_NUMBER=n;v.set_current(100+n)
    x=resource_rows();datasets=DATASETS[(n-28)*3:(n-27)*3]
    with v.style():
        fig=cns.figure(180,280,unit='mm')
        fig.text(.5,.985,f'S{n} | Complete measured resources: '+', '.join(datasets),ha='center',fontsize=14,fontweight='bold',color=v.INK)
        fig.text(.5,.957,'Supporting Fig. 6 · filled circles: 12 h; open triangles: 30 min',ha='center',fontsize=9,color=v.MUTED)
        fields=[('ratio','Relative MSE'),('charged_fit','Charged fit (s)'),('inference','Inference (s)'),('host_gib','Host RSS (GiB)'),('npu_gib','NPU tensors (GiB)')]
        for row,d in enumerate(datasets):
            part=x[x.dataset==d];models=[m for m in MODELS if m in set(part.model)];y=.71-row*.285
            fig.text(.035,y+.205,chr(97+row)+'  '+d+f'  |  {len(part)} recorded fits',fontsize=11.5,fontweight='bold',color=v.INK)
            for col,(field,label) in enumerate(fields):
                ax=fig.add_axes([.17+col*.164,y,.137,.168]);ax.set_title(label,fontsize=9,pad=10,fontweight='bold',color=v.INK)
                for i,m in enumerate(models):
                    for b,board in enumerate(BOARDS):
                        vals=part[(part.model==m)&(part.board==board)][field].dropna().to_numpy();yy=i+(b-.5)*.28
                        if len(vals):
                            ax.hlines(yy,vals.min(),vals.max(),color=v.COLORS[m],lw=.9)
                            ax.scatter(vals,yy+np.linspace(-.045,.045,len(vals)),s=19,marker='o' if b==0 else '^',facecolors=v.COLORS[m] if b==0 else 'white',edgecolors=v.COLORS[m],lw=.75,zorder=3)
                finite=part[field].dropna().to_numpy();pos=finite[finite>0]
                if len(pos):
                    if np.any(finite==0):ax.set_xscale('symlog',linthresh=max(pos.min()/2,1e-9))
                    else:ax.set_xscale('log')
                    lo=max(pos.min()*.65,1e-12);hi=pos.max()*1.6
                    ax.set_xlim(-lo*.05 if np.any(finite==0) else lo,hi)
                    exps=list(range(int(np.ceil(np.log10(lo))),int(np.floor(np.log10(hi)))+1))
                    if len(exps)>2:exps=[exps[0],exps[-1]]
                    ticks=[10.**e for e in exps];labels=[f'$10^{{{e}}}$' if abs(e)>1 else f'{10.**e:g}' for e in exps]
                    if not ticks:ticks=[float(np.median(pos))];labels=[f'{ticks[0]:.2g}']
                    if np.any(finite==0):ticks=[0,ticks[-1]];labels=['0',labels[-1]]
                    ax.set_xticks(ticks,labels)
                elif len(finite):ax.set_xlim(-.1,.5);ax.set_xticks([0])
                else:ax.text(.5,.5,'No\nrecord',transform=ax.transAxes,ha='center',fontsize=9);ax.set_xticks([])
                if field=='ratio':ax.axvline(1,color=v.MUTED,lw=.7,ls='--')
                ax.set(ylim=(len(models)-.35,-.65),yticks=range(len(models)),yticklabels=models if col==0 else [])
                if col==0:v.color_models(ax,models)
                ax.minorticks_off();ax.tick_params(labelsize=9);ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',color='#E4EBF0',lw=.5)
        fig.text(.5,.035,'Every seed and both budgets retained. Ranges = seed extrema, not confidence intervals.\nNative timing scopes; missing remains missing; recorded zeros remain zero.',ha='center',fontsize=9,color=v.MUTED)
        v.save(fig,100+n,'resources_'+'_'.join(datasets),'Complete measured resource atlas: '+', '.join(datasets),'Every recorded seed remains visible in a consolidated dataset atlas.','Three datasets per page, five measured endpoints per dataset. All model identities, computational seeds and both independent budgets are retained. Parent RSS and device allocated-tensor peaks have distinct scopes. Charged final-fit preparation and native inference intervals preserve frozen definitions; no hardware normalization or resource imputation. All 546 records are in all546_resource_and_performance_records.csv.',15,False)
