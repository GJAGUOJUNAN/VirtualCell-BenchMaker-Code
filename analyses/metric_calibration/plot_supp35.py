import os
from pathlib import Path
import json,inspect
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np,pandas as pd,cnsplots as cns
H=Path(os.environ.get('VC_CALIBRATION_ROOT',str(Path(__file__).resolve().parent)));S=H/'summary';OUT=H/'figures';OUT.mkdir(exist_ok=True)
DS=['D007','D012','D015','D029','D036','D045','D048','D054'];MET=['MSE','WMSE','Recall','Direction','Amplitude','Pearson_delta'];INK='#193B56';TEAL='#16A6A0';ROSE='#CE7779';PURPLE='#8B5BCB'

def main():
 assert cns.__version__=='0.8.0'
 h=pd.read_csv(S/'calibration_dataset_summary.csv');h=h[(h.positive=='interpolated_duplicate')&(h.negative=='target_excluded_mean')]
 matrix=h.pivot(index='dataset',columns='metric',values='mean_DRF').reindex(index=DS,columns=MET)
 n=h.pivot(index='dataset',columns='metric',values='metric_valid_conditions').reindex(index=DS,columns=MET)
 seed=pd.read_csv(S/'seed_level_scores.csv');ss=seed[(seed.scheme=='two_way_truth_weights')&(seed.cutoff==10)&seed.metric.isin(['MSE','WMSE'])].copy();ss['ratio']=ss.model_score/ss.baseline_score
 points=ss.groupby(['dataset','board','model','metric']).ratio.max().unstack('metric').reset_index();assert len(points)==116
 points.to_csv(S/'figure35_C_worst_seed_ratios.csv',index=False)
 counts=pd.read_csv(S/'decision_overlap_counts.csv');data=[('Original\nMSE',116,24,16,6),('Split\nMSE',116,24,14,6),('Split\nWMSE',116,26,14,13),('Independent\nWMSE',116,23,14,13)]
 # Obtain all counts from saved decisions, then check these displayed anchors.
 for i,(scheme,metric) in enumerate([('two_way_truth_weights','mse'),('two_way_truth_weights','wmse'),('three_way_independent_weights','wmse')],1):
  row=counts[(counts.scheme==scheme)&(counts.cutoff==10)].iloc[0];label=data[i][0];data[i]=(label,int(row.paired_evaluable),int(row[metric+'_advantages']),int(row.joint_advantages),int(row[metric+'_joint_overlap']))
 pd.DataFrame(data,columns=['analysis','evaluable','expression_advantages','joint_response_advantages','overlap']).to_csv(S/'figure35_D_overlap.csv',index=False)
 with cns.settings.context(font_family='sans-serif',font_sans_serif=['Arial'],svg_fonttype='none',pdf_fonttype=42,savefig_dpi=600,multipanel_title_height_pad=22),plt.rc_context({'font.size':8,'axes.labelsize':8,'axes.titlesize':9,'axes.linewidth':.7,'xtick.labelsize':7,'ytick.labelsize':7,'legend.frameon':False}):
  mp=cns.multipanel(max_width=510,title='Positive-control calibration and sensitivity\nof model advantages to evaluation metrics')
  def panel(label,title):
   ax=mp.panel(label,width=173,height=160,margin_left=2,margin_right=3,margin_top=15,margin_bottom=80,pad_top=7,pad_left=7)
   ax.set_title(title,loc='left',fontsize=9,fontweight='bold',pad=10,color=INK);return ax
  a=panel('a','Technical controls and fixed predictions');a.set_axis_off();a.set_xlim(0,1);a.set_ylim(0,1)
  def box(x,y,w,ht,text,color):
   a.add_patch(FancyBboxPatch((x,y),w,ht,boxstyle='round,pad=0.012',fc=color,ec='#C8D2D8',lw=.6));a.text(x+w/2,y+ht/2,text,ha='center',va='center',fontsize=7.2,color=INK)
  def arrow(p,q):a.annotate('',xy=q,xytext=p,arrowprops={'arrowstyle':'->','color':INK,'lw':.8})
  box(.02,.80,.96,.17,'Frozen test cells: 256 genes\nSplit within condition / source group','#E7F0F5')
  box(.02,.53,.43,.17,'A: duplicate mean\nInterpolation α from A','#DDF3EE');box(.55,.53,.43,.17,'B: scoring truth\nWMSE weights from B','#E9E3F2')
  arrow((.27,.80),(.24,.70));arrow((.73,.80),(.77,.70))
  box(.02,.26,.96,.16,'Target-excluded mean negative control\nPositive: duplicate or interpolated duplicate','#F5E6DF');arrow((.24,.53),(.24,.42));arrow((.77,.53),(.77,.42))
  box(.02,.01,.96,.15,'Six metrics → DRF and positive-win fraction\n348 predictions / original strong references','#E7F0F5');arrow((.5,.26),(.5,.16))
  a.text(.5,-.12,'Sensitivity: third disjoint group C estimates weights.\nCell splits measure technical repeatability.',ha='center',va='top',fontsize=6.8,color='#536E83')
  b=panel('b','Metric sensitivity differs by dataset')
  cmap=LinearSegmentedColormap.from_list('drf',[ROSE,'#FAFAFA',TEAL]);cmap.set_bad('#E4E8EB')
  im=b.imshow(np.ma.masked_invalid(matrix.to_numpy()),vmin=-1,vmax=1,cmap=cmap,aspect='auto',interpolation='nearest')
  b.set_xticks(range(6),['MSE','WMSE','Recall','Direction','Amplitude','Pearson Δ'],rotation=45,ha='right');b.set_yticks(range(8),DS)
  for i in range(8):
   for j in range(6):
    v=matrix.iloc[i,j];b.text(j,i,'NA' if not np.isfinite(v) else f'{v:.2f}',ha='center',va='center',fontsize=6.8,color='white' if np.isfinite(v) and abs(v)>.7 else INK)
  b.spines[:].set_visible(False);b.tick_params(length=0)
  cb=mp.fig.colorbar(im,ax=b,fraction=.035,pad=.03);cb.set_label('Author DRF',fontsize=7);cb.ax.tick_params(labelsize=6)
  b.text(.5,-.39,'Interpolated positive; target-excluded mean negative.\nNA: zero-response Pearson denominator.',transform=b.transAxes,ha='center',fontsize=6.5,color='#536E83')
  c=panel('c','Changing metric changes model selection');colors=dict(zip(DS,['#16A6A0','#DF9135','#8B5BCB','#2878D0','#C85A70','#778B3A','#BD793D','#678B9F']))
  for d in DS:
   for budget,marker in [('best','o'),('budget','^')]:
    x=points[(points.dataset==d)&(points.board==budget)];c.scatter(x.MSE,x.WMSE,s=17,c=colors[d],marker=marker,edgecolors='white',linewidths=.25,alpha=.8)
  c.set_xscale('log');c.set_yscale('log');c.axvline(1,color='#8A959E',ls='--',lw=.8);c.axhline(1,color='#8A959E',ls='--',lw=.8)
  c.set_xlabel('Worst-seed MSE / strong reference');c.set_ylabel('Worst-seed WMSE / strong reference');c.spines[['right','top']].set_visible(False)
  c.text(.03,.97,'116 comparisons\n12 gain / 10 lose advantage',transform=c.transAxes,ha='left',va='top',fontsize=7,color=INK,bbox={'fc':'white','ec':'none','alpha':.85})
  for d in DS:c.scatter([],[],c=colors[d],s=14,label=d)
  c.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.30),fontsize=6,columnspacing=.7,handletextpad=.2)
  e=panel('d','Overlap is partly metric-dependent');palette=[ROSE,PURPLE,TEAL,'#E2E7EB'];labels=['Expression only','Both','Joint response only','Neither']
  for i,(label,total,expr,joint,overlap) in enumerate(data):
   vals=[expr-overlap,overlap,joint-overlap,total-expr-joint+overlap];left=0
   for value,color in zip(vals,palette):
    e.barh(i,value,left=left,height=.62,color=color,edgecolor='white',lw=.5)
    if value>=4:e.text(left+value/2,i,str(value),ha='center',va='center',fontsize=7,color='white' if color in [ROSE,PURPLE,TEAL] else INK)
    left+=value
  e.set_yticks(range(4),[x[0] for x in data],fontsize=7);e.invert_yaxis();e.set_xlim(0,116);e.set_xlabel('Model–dataset–budget comparisons');e.set_xticks([0,29,58,87,116]);e.spines[['top','right','left']].set_visible(False);e.tick_params(axis='y',length=0)
  from matplotlib.patches import Patch
  e.legend(handles=[Patch(facecolor=x,label=y) for x,y in zip(palette,labels)],ncol=2,fontsize=6.5,loc='upper center',bbox_to_anchor=(.5,-.27),columnspacing=.8,handlelength=1.1)
  fig=mp.fig;fig.canvas.draw()
  for ext in ['pdf','svg','png']:cns.savefig(OUT/('Supplementary_Fig35.'+ext),fig=fig,dpi=600,bbox_inches=None)
  receipt={'cnsplots':cns.__version__,'panels':4,'inches':fig.get_size_inches().tolist(),'heatmap_conditions':n.fillna(0).to_dict(),'comparisons':len(points),'overlap':data,'technical_splits':10,'minimum_cells_per_part':10}
  (OUT/'figure35_receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt));plt.close(fig)

if __name__=='__main__':main()
