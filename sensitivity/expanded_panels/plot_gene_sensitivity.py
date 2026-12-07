"""Render every gene-panel case; intervals show seed extrema, not confidence limits."""
from pathlib import Path
import json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import cnsplots as cns
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;PREVIEW='--preview' in sys.argv
DATA=HERE/'qa_gene_preview' if PREVIEW else HERE/'results/gene_sensitivity';OUT=DATA/'figures' if PREVIEW else HERE/'figures';OUT.mkdir(exist_ok=True)
COLORS={'GEARS':'#1874CD','GPerturb':'#00A186'};INK='#193B56'
def main():
 assert cns.__version__=='0.8.0'
 if not PREVIEW:assert json.loads((DATA/'summary.json').read_text())['status']=='COMPLETED'
 data=pd.read_csv(DATA/'seed_metrics.csv');data=data[(data.scope=='full_panel')&(data.response_fraction==.05)]
 coverage=pd.read_csv(DATA/'program_coverage.csv')
 with cns.settings.context(font_family='sans-serif',font_sans_serif=['Arial'],svg_fonttype='none',pdf_fonttype=42,savefig_dpi=600,title_fontsize=11,legend_fontsize=8,multipanel_title_height_pad=22),plt.rc_context({'font.size':9,'axes.labelsize':9,'axes.labelweight':'bold','axes.titleweight':'bold','axes.linewidth':.8,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.frameon':False}):
  mp=cns.multipanel(max_width=510,title='Gene-panel sensitivity of prediction and response endpoints')
  metrics=[('a','Whole-panel expression error','mse_ratio','MSE / baseline',True),('b','Response-gene identification','recall_gain_pp','Recall gain (pp)',False),('c','Observed-response direction','direction_gain_pp','Direction gain (pp)',False),('d','Response-amplitude error','amplitude_mse_ratio','Amplitude MSE /\nbaseline',True),('e','Hallmark-program error','program_mse_ratio','Program MSE /\nbaseline',True)]
  axes=[]
  for letter,title,metric,ylabel,log in metrics:
   ax=mp.panel(letter,width=150,height=110,margin_left=3,margin_right=4,margin_top=13,margin_bottom=33,pad_top=7,pad_left=7);axes.append(ax);ax.set_title(title,loc='left',fontsize=9.2,pad=10,color=INK)
   for d in ['D036','D045']:
    for model in ['GEARS','GPerturb']:
     sub=data[(data.dataset==d)&(data.model==model)];group=sub.groupby('genes')[metric];mean=group.mean().dropna();low=group.min().reindex(mean.index);high=group.max().reindex(mean.index);x=mean.index.to_numpy(float)
     if len(x):ax.errorbar(x,mean,yerr=np.vstack([mean-low,high-mean]),color=COLORS[model],marker='o' if d=='D036' else '^',mfc=COLORS[model] if d=='D036' else 'white',ms=4,lw=1.1,ls='-' if d=='D036' else '--',elinewidth=.7,capsize=2,zorder=3)
   ax.set_xscale('log',base=2);ax.set_xticks([256,512,1000,2000],['256','512','1,000','2,000']);ax.set(xlabel='Output genes',ylabel=ylabel,xlim=(235,2200));ax.axhline(1 if log else 0,color='#9AABB8',ls='--',lw=.8,zorder=0)
   if log:ax.set_yscale('log')
   ax.spines[['right','top']].set_visible(False)
  ax=mp.panel('f',width=150,height=110,margin_left=3,margin_right=4,margin_top=13,margin_bottom=33,pad_top=7,pad_left=7);axes.append(ax);ax.set_title('Measured Hallmark coverage',loc='left',fontsize=9.2,pad=10,color=INK)
  for d in ['D036','D045']:
   sub=coverage[coverage.dataset==d];counts=sub.groupby('genes').eligible.sum();ax.plot(counts.index,counts,ls='-' if d=='D036' else '--',marker='o' if d=='D036' else '^',mfc=INK if d=='D036' else 'white',color=INK,ms=4,lw=1.2)
   if d=='D045':ax.annotate('1,187 genes',xy=(1187,counts.loc[1187]),xytext=(-5,-15),textcoords='offset points',ha='right',fontsize=8,color=INK)
  ax.set_xscale('log',base=2);ax.set_xticks([256,512,1000,2000],['256','512','1,000','2,000']);ax.set(xlabel='Output genes',ylabel='Eligible Hallmark sets\n(out of 50)',xlim=(235,2200),ylim=(0,52));ax.spines[['right','top']].set_visible(False)
  fig=axes[0].figure
  handles=[Line2D([],[],color=COLORS[m],marker='o' if d=='D036' else '^',mfc=COLORS[m] if d=='D036' else 'white',ls='-' if d=='D036' else '--',lw=1.1,ms=4,label=m+' · '+d) for d in ['D036','D045'] for m in ['GEARS','GPerturb']]
  ax.legend(handles=handles,ncol=1,loc='upper left',fontsize=7.1,frameon=False,handlelength=1.7,borderaxespad=.3,labelspacing=.2)
  for ext in ['pdf','svg','png']:cns.savefig(OUT/('gene_panel_sensitivity.'+ext),fig=fig,dpi=600,bbox_inches=None)
  receipt={'cnsplots_version':cns.__version__,'preview_only':PREVIEW,'figure':'gene_panel_sensitivity','panels':6,'physical_size_inches':fig.get_size_inches().tolist(),'intervals':'three-seed minima and maxima','response_fraction':.05,'models':['GEARS','GPerturb'],'datasets':['D036','D045'],'gene_panels':{'D036':[256,512,1000,2000],'D045':[256,512,1000,1187]}}
  (OUT/'gene_figure_receipt.json').write_text(json.dumps(receipt,indent=2));plt.close(fig);print(json.dumps(receipt))
if __name__=='__main__':main()
