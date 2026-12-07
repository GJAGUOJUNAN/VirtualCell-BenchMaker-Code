"""CNSPlots0.8.0 figure from the complete observed-response diagnostics."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cnsplots as cns
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;DATA=HERE/'results/response_diagnostics';OUT=HERE/'figures';OUT.mkdir(exist_ok=True)
STUDIES=['TCDD','Jerber','Atlas','Fergusson'];COLORS={'TCDD':'#16A6A0','Jerber':'#EF9B28','Atlas':'#2878D0','Fergusson':'#8B5BCB'};INK='#193B56'
def points(ax,groups,ylabel,log=False):
 rng=np.random.default_rng(3157)
 for i,study in enumerate(STUDIES):
  values=np.asarray(groups[study],dtype=float);values=values[np.isfinite(values)]
  ax.scatter(i+rng.uniform(-.18,.18,len(values)),values,s=12,color=COLORS[study],alpha=.48,edgecolor='none',zorder=2)
  q=np.percentile(values,[25,50,75]);ax.plot([i,i],q[[0,2]],lw=3,color=COLORS[study],zorder=3);ax.plot([i-.11,i+.11],[q[1]]*2,lw=1.8,color=INK,zorder=4)
 ax.set_xticks(range(4),STUDIES,rotation=18,ha='right');ax.set_ylabel(ylabel)
 if log:ax.set_yscale('log')
 ax.set_xlim(-.5,3.5)
def main():
 assert cns.__version__=='0.8.0'
 pairs=pd.read_csv(DATA/'replicate_pair_correlations.csv');unit=pd.read_csv(DATA/'response_unit_features.csv');linked=pd.read_csv(DATA/'response_features_linked_to_frozen_gains.csv');associations=pd.read_csv(DATA/'within_study_model_associations.csv')
 with cns.settings.context(font_family='sans-serif',font_sans_serif=['Arial'],svg_fonttype='none',pdf_fonttype=42,savefig_dpi=600,title_fontsize=11,legend_fontsize=8,multipanel_title_height_pad=22),plt.rc_context({'font.size':9,'axes.labelsize':9,'axes.labelweight':'bold','axes.titleweight':'bold','axes.linewidth':.8,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.frameon':False}):
  mp=cns.multipanel(max_width=510,title='Observed responses and predictive advantage')
  def panel(label,title):
   ax=mp.panel(label,width=154,height=138,margin_left=3,margin_right=4,margin_top=12,margin_bottom=38,pad_top=7,pad_left=7);ax.set_title(title,loc='left',fontsize=9.5,pad=10,color=INK);ax.spines[['right','top']].set_visible(False);return ax
  a=panel('a','Within-condition\nresponse agreement')
  points(a,{s:pairs.loc[pairs.study==s,'response_correlation'] for s in STUDIES},'Response-profile Pearson r');a.axhline(0,color='#9AABB8',lw=.7,zorder=0);a.set_ylim(-.85,1.04)
  b=panel('b','Residual error of\nthe simple reference')
  # Collapse duplicate model references and then summarize conditions within
  # each donor/animal, so each displayed dot is one biological unit.
  refs=linked.groupby(['study','unit','condition'],as_index=False).baseline_to_no_change_mse.mean().groupby(['study','unit']).baseline_to_no_change_mse.median()
  points(b,{s:refs.loc[s].values for s in STUDIES},'Reference MSE /\nno-change MSE',True);b.axhline(1,color='#738699',ls='--',lw=.8,zorder=0)
  c=panel('c','TCDD response magnitude\nby dose')
  tcdd=unit[unit.study=='TCDD'].copy();tcdd['dose']=tcdd.condition.str.split('_').str[-1].astype(float);dose=sorted(tcdd.dose.unique());med=tcdd.groupby('dose').control_standardized_rms.median()
  c.plot(dose,med.loc[dose],color=COLORS['TCDD'],lw=1.5,zorder=2)
  for d in dose:
   rows=tcdd[tcdd.dose==d].sort_values('fold');x=d*10**np.linspace(-.035,.035,len(rows));c.scatter(x,rows.control_standardized_rms,s=26,c=COLORS['TCDD'],edgecolor='white',linewidth=.5,zorder=3)
  c.set_xscale('log');c.set_xticks(dose,[f'{d:g}' for d in dose]);c.set(xlabel='TCDD dose (mg/kg)',ylabel='Change RMS /\nwithin-control SD',ylim=(0,None));c.text(.04,.96,'3 contrasts / dose',transform=c.transAxes,va='top',fontsize=8,color=INK)
  d=panel('d','Associations differ\nbetween models')
  subset=associations[(associations.feature=='control_standardized_rms')&(associations.endpoint=='gain_percent')]
  points(d,{s:subset.loc[subset.study==s,'spearman_rho'] for s in STUDIES},'Spearman ρ:\nresponse size vs MSE gain');d.axhline(0,color='#738699',ls='--',lw=.8,zorder=0);d.set_ylim(-1.05,1.05)
  for i,s in enumerate(STUDIES):d.text(i,.98,f'n = {len(subset[subset.study==s])}',transform=d.get_xaxis_transform(),va='top',ha='center',fontsize=8,color=COLORS[s])
  fig=a.figure
  for ext in ['pdf','svg','png']:cns.savefig(OUT/('observed_response_structure.'+ext),fig=fig,dpi=600,bbox_inches=None)
  fig.canvas.draw();receipt={'cnsplots_version':cns.__version__,'physical_size_inches':fig.get_size_inches().tolist(),'panels':4,'figure':'observed_response_structure','biological_units':[15,12,8,6],'raw_pairwise_records':[15,66,224,120],'complete_model_study_associations':len(subset),'statistical_tests':None}
  (OUT/'response_figure_receipt.json').write_text(json.dumps(receipt,indent=2));plt.close(fig);print(json.dumps(receipt))
if __name__=='__main__':main()
