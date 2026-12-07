"""Six main questions: frozen observations, stronger hierarchy, no new inference."""
import itertools,sys
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
from matplotlib.colors import to_rgb
from common_v2 import *
from main_comparisons import gains,classify
from main_priority import external_data,biology_decisions
from main_seven import fig1 as original_framework,axis,BOARD_MARK,board_key,log_axis

from main_visual_style import COLORS,TASK_COLORS,INK,MUTED,GOOD,BAD,PURPLE,style,figure,heading,foot,save,board_key,color_models

def strong(color):return color

def fig1():
    import main_seven
    previous=main_seven.save;main_seven.save=save
    try:original_framework()
    finally:main_seven.save=previous


def fig2():
    x=gains();allcases=old('figure_S1_all_model_conditions.csv');counts=old('figure_2_baseline_totals.csv')
    order=[];groups=[];pos=0
    for task,(name,models) in TASKS.items():
        start=pos
        for m in models:
            ds=[d for d in DATASETS if d in set(allcases.loc[allcases.model==m,'dataset'])]
            positions=[]
            for d in ds:order.append((m,d,pos,task));positions.append(pos);pos+=1
            groups.append((m,np.mean(positions)))
            pos+=.55
        order.append((None,None,pos,task));pos+=1.1
    exported=[]
    with style():
        fig=figure(220,'Strong baselines reshape model advantage')
        for k,board in enumerate(BOARDS):
            top=heading(fig,[.10,.72-k*.30,.85,.15],chr(97+k),BOARD_LABEL[board]+' · every native model–dataset definition')
            tail=fig.add_axes([.10,.63-k*.30,.85,.075]);tail.spines[['top','right']].set_visible(False)
            lookup=x[x.board==board].set_index(['model','dataset'])
            for ax in [top,tail]:
                for m,d,p,t in order:
                    if m is None:continue
                    if (m,d) not in lookup.index:
                        if ax is top:
                            row=allcases[(allcases.model==m)&(allcases.dataset==d)&(allcases.board==board)].iloc[0]
                            if 'native' in row.status.lower():ax.text(p,-.24,'×',ha='center',va='center',fontsize=9,color=MUTED)
                            else:ax.scatter(p,-.24,marker='D',s=20,facecolor='white',edgecolor=MUTED,lw=.6,zorder=5)
                        continue
                    r=lookup.loc[m,d];original=-np.log2(r.original_ratio);optimized=-np.log2(r.optimized_ratio)
                    ax.bar(p-.20,original,width=.36,facecolor='white',edgecolor='#778C96',lw=.5,zorder=2)
                    ax.bar(p+.20,optimized,width=.36,color=strong(COLORS[m]),edgecolor='none',zorder=3)
                    if ax is top:exported.append(dict(board=board,model=m,dataset=d,original_ratio=r.original_ratio,strong_ratio=r.optimized_ratio,original_display=original,strong_display=optimized,x_position=p))
                ax.set_xlim(-1,pos)
            top.axhline(0,color=INK,lw=.8);top.axhspan(0,4,color='#E8F0EB',zorder=0)
            top.set(ylim=(-4,4),yticks=[-4,-2,0,2,4],xticks=[]);top.spines['bottom'].set_visible(False)
            tail.set(ylim=(-18,-4),yticks=[-16,-8]);tail.set_xticks([p for _,p in groups],[m for m,_ in groups],rotation=90,ha='right',rotation_mode='anchor',fontsize=9)
            if k==0:tail.set_xticklabels([])
            for label,(m,_) in zip(tail.get_xticklabels(),groups):label.set_color(strong(COLORS[m]));label.set_fontweight('bold')
            for ax,yy in [(top,0),(tail,1)]:
                for xx in [0,1]:ax.plot([xx-.005,xx+.005],[yy-.016,yy+.016],transform=ax.transAxes,color=INK,lw=.7,clip_on=False)
            fig.text(.028,.72-k*.30,'−log2 relative MSE',rotation=90,va='center',fontsize=7,fontweight='bold')
            top.text(.99,.91,'Above 0: lower error than baseline',transform=top.transAxes,ha='right',fontsize=6.2,color=GOOD)
            for task,(name,models) in TASKS.items():
                ps=[p for m,d,p,t in order if m and t==task];tail.plot([min(ps)-.5,max(ps)+.5],[-17.5,-17.5],color=TASK_COLORS[task],lw=3,solid_capstyle='butt')
        c=heading(fig,[.16,.085,.31,.105],'c','Stable wins')
        for i,b in enumerate(BOARDS):
            vals=[int(counts[(counts.board==b)&(counts.baseline==kind)]['count'].iloc[0]) for kind in ['original','strong']]
            c.plot(vals,[i,i],color=INK,lw=1.4);c.scatter(vals,[i,i],s=55,c=['#C2CED4',GOOD],edgecolor='white',lw=.6,zorder=3)
            c.text(vals[0]+1,i,str(vals[0]),va='center',fontsize=8,fontweight='bold');c.text(vals[1]-1,i,str(vals[1]),ha='right',va='center',fontsize=8,fontweight='bold',color=GOOD)
        c.set(yticks=[0,1],yticklabels=['12 h · n=90','30 min · n=92'],ylim=(1.6,-.6),xlim=(0,32),xticks=[0,10,20,30],xlabel='Scored groups')
        d=heading(fig,[.65,.085,.29,.105],'d','Wins by task')
        for i,(t,(name,models)) in enumerate(TASKS.items()):
            for j,b in enumerate(BOARDS):
                block=x[(x.track==t)&(x.board==b)];n=int(block.optimized_gains.map(lambda v:(v>0).all()).sum());y=i+(j-.5)*.29
                d.barh(y,n,color=strong(TASK_COLORS[t]) if j==0 else 'white',edgecolor=strong(TASK_COLORS[t]),hatch=None if j==0 else '///',height=.26,lw=.6)
                if j==1:
                    prev=x[(x.track==t)&(x.board=='best')];nprev=int(prev.optimized_gains.map(lambda v:(v>0).all()).sum());d.text(max(n,nprev)+.3,i,f'{nprev}/{len(prev)} | {n}/{len(block)}',va='center',fontsize=9,color=INK)
        d.set(yticks=range(4),yticklabels=['Genetic','Chemical','Dynamics','Regulatory'],ylim=(3.6,-.6),xlim=(0,18),xticks=[0,5,10]);d.tick_params(axis='y',labelsize=6)
        fig.legend(handles=[Rectangle((0,0),1,1,facecolor='white',edgecolor='#778C96',label='Original baseline'),Rectangle((0,0),1,1,facecolor=INK,label='Strong baseline')],loc='center',bbox_to_anchor=(.5,.94),ncol=2,fontsize=7)
        fig.text(.5,.615,'Both boards share the model order labelled below the 30 min board',ha='center',fontsize=9,color=MUTED)
        foot(fig,'× Native NA · Hollow diamond: incomplete evaluation (cNA) · split at −4',.018)
        save(fig,2,'baseline_landscape','Strong baselines redefine the performance landscape','Stronger references reduce stable model advantages across all native tasks.',
             'a,b, All192 native definitions with182 scored groups, each displayed against both frozen original and strong baselines. The display coordinate is minus log2 of the original arithmetic seed-mean relative MSE; the zero line is baseline parity. Unfilled/filled bars are original/strong references. No cross-dataset averaging or ranking is introduced. Native and fair-condition missing scores remain unscored. c, All-seed advantages contract from27 to13 of90 at12h and27 to12 of92 at30min. d, The same rule by native task, with exact denominators. Full source positions and ratios are provided; thresholds and seed-common test scopes are unchanged.',4)
    pd.DataFrame(exported).to_csv(SOURCE/'fig2_six_complete_bar_positions.csv',index=False)

def flow(ax,transition):
    colors=[GOOD,'#F3B340',BAD];labels=['All improve','Mixed / zero','All worse'];gap=3.;total=90.
    left=transition.sum(axis=1);right=transition.sum(axis=0)
    def starts(n):return np.r_[0,np.cumsum(n[:-1])+gap*np.arange(1,3)]
    ls=starts(left);rs=starts(right);lc=ls.copy();rc=rs.copy()
    for i in range(3):
        for j in range(3):
            n=transition[i,j]
            if not n:continue
            y0=lc[i];y1=rc[j];verts=[(.13,y0),(.40,y0),(.60,y1),(.87,y1),(.87,y1+n),(.60,y1+n),(.40,y0+n),(.13,y0+n),(.13,y0)]
            path=MPath(verts,[MPath.MOVETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4,MPath.LINETO,MPath.CURVE4,MPath.CURVE4,MPath.CURVE4,MPath.CLOSEPOLY]);ax.add_patch(PathPatch(path,facecolor=colors[i],edgecolor='white',lw=.4,alpha=.87));lc[i]+=n;rc[j]+=n
    for side,values,start in [(0,left,ls),(1,right,rs)]:
        for i,(n,y) in enumerate(zip(values,start)):
            xp=.04 if side==0 else .87;ax.add_patch(Rectangle((xp,y),.09,n,facecolor=colors[i],edgecolor='white',lw=.5));ax.text(xp+.045,y+n/2,str(n),ha='center',va='center',fontsize=8,fontweight='bold',color='white' if i!=1 else INK)
    ax.set(xlim=(0,1),ylim=(total+2*gap,-1));ax.axis('off')
    ax.text(.08,1.045,'12 h',transform=ax.transAxes,ha='center',fontsize=8,fontweight='bold');ax.text(.92,1.045,'30 min',transform=ax.transAxes,ha='center',fontsize=8,fontweight='bold')

def ranks(ax,board,frame):
    ds=['D012','D015','D048','D054'];models=['CMonge','scVIDR','scPILOT','CPA','chemCPA','CRISP','PRnet','CellOT']
    for m in models:
        values=frame[(frame.model==m)&(frame.board==board)].set_index('dataset').loc[ds,'rank'].to_numpy()
        ax.plot(range(4),values,color=strong(COLORS[m]),lw=1.8,marker='o' if board=='best' else '^',ms=5,mfc=strong(COLORS[m]) if board=='best' else 'white')
        ax.text(3.10,values[-1],m,va='center',fontsize=9,color=strong(COLORS[m]),fontweight='bold')
    ax.set(xlim=(-.15,5.1),ylim=(8.5,.5),yticks=range(1,9),xticks=range(4),xticklabels=ds,ylabel='Rank · same 8 models');ax.tick_params(labelsize=9)
    ax.spines[['top','right']].set_visible(False)

def fig3():
    x=gains();x['state']=x.optimized_gains.map(classify);paired=x.pivot(index=['model','dataset'],columns='board',values='state').dropna();assert len(paired)==90
    transition=np.zeros((3,3),int)
    for row in paired.itertuples():transition[int(row.best),int(row.budget)]+=1
    rank=old('figure_4_display_ranks.csv');rev=old('figure_4_reversal_atlas.csv');assert rev.records.sum()==84
    totals=rev.groupby(['track','board']).records.sum();np.savetxt(SOURCE/'fig3_six_budget_transition.csv',transition,delimiter=',',fmt='%d')
    with style():
        fig=figure(235,'Advantages depend on budget and biological context')
        a=heading(fig,[.10,.63,.42,.235],'a','Budget transitions · 90 paired cases');flow(a,transition);a.set_ylim(102,-14)
        for t in a.texts[-2:]:t.set_y(.965);t.set_fontsize(10)
        a.legend(handles=[Rectangle((0,0),1,1,color=c,label=l) for c,l in zip([GOOD,'#F3B340',BAD],['All improve','Mixed / zero','All worse'])],loc='upper center',bbox_to_anchor=(.5,-.02),ncol=3,fontsize=9,columnspacing=.7,handlelength=.8)
        b=heading(fig,[.67,.66,.28,.19],'b','84 strict reversals')
        for i,(t,(name,_)) in enumerate(TASKS.items()):
            for j,board in enumerate(['12 h','30 min']):
                n=int(totals.get((t,board),0));b.bar(i+(j-.5)*.34,n,width=.31,color=TASK_COLORS[t] if j==0 else 'white',edgecolor=TASK_COLORS[t],hatch=None if j==0 else '///',lw=.9);b.text(i+(j-.5)*.34,n+1,str(n),ha='center',fontsize=10,fontweight='bold')
        b.set(xticks=range(4),xticklabels=['Genetic','Chemical','Dynamics','Regulatory'],ylim=(0,45),ylabel='Reversal records');b.tick_params(axis='x',rotation=32,labelsize=9)
        fig.text(.68,.585,'Gap 0 / 1 / 5 pp: 86 / 84 / 73',fontsize=9,color=MUTED)
        e=fig.add_axes([.09,.475,.86,.10]);e.axis('off');e.add_patch(FancyBboxPatch((0,.02),1,.96,boxstyle='round,pad=.005,rounding_size=.035',fc='#EFF5FC',ec='none'))
        e.text(.025,.76,'D065 · scChronos',fontsize=11,fontweight='bold',color=INK);e.text(.025,.49,'Improved donors / 12',fontsize=9,color=MUTED);e.text(.025,.20,'Seeds: 11017 / 22039 / 33071',fontsize=9,color=MUTED)
        # Equal-size glyphs encode the observed improved-donor fraction, not independent seed replication.
        for j,values in enumerate([[11,11,11],[11,0,0]]):
            e.text(.395+j*.31,.86,'12 h' if j==0 else '30 min',fontsize=10,fontweight='bold',ha='center',color=INK)
            for k,n in enumerate(values):
                xa=.305+j*.31+k*.09
                ax=fig.add_axes([.09+xa*.86,.485,.060,.057]);ax.pie([n,12-n] if n else [0,12],colors=[COLORS['scChronos'],'#DCE6F0'],startangle=90,counterclock=False,wedgeprops=dict(width=.28,edgecolor='white',linewidth=.4));ax.text(0,0,str(n),ha='center',va='center',fontsize=11,fontweight='bold',color=INK)
        c=heading(fig,[.14,.12,.34,.285],'c','Dataset ranks · 12 h');ranks(c,'best',rank)
        d=heading(fig,[.62,.12,.34,.285],'d','Same models · 30 min');ranks(d,'budget',rank)
        fig.legend(handles=[Rectangle((0,0),1,1,facecolor=INK,label='12 h'),Rectangle((0,0),1,1,facecolor='white',edgecolor=INK,hatch='///',label='30 min')],loc='center',bbox_to_anchor=(.78,.94),ncol=2,fontsize=9)
        foot(fig,'90 paired cases: 13 / 12 / 65 (12 h); 12 / 10 / 68 (30 min).',.055)
        foot(fig,'Ranks use test conditions shared by all 8 models. Donors and seeds are distinct units.',.028)
        save(fig,3,'context_dependence','Budget and dataset dependence','Stable advantage and model order depend on the evaluated context.',
             'a, Exact seed-state transitions for90 paired conditions. The two30min-only D045 scores remain outside this paired flow but in the full board. b, All84 strict1pp reversals by task and board;0/5pp sensitivities remain86/73. c,d, Unchanged ranks on the four datasets with the same eight models on both boards, selected by common model coverage. Lines connect categorical datasets. The donor strip shows existing scChronos improved-donor counts11/11/11 versus11/0/0; rings encode fraction of12 donors. The same11 donors improve at12h and pooled gain remains13.6539%. These are computational seeds within one held-out stage, not new biological replication. No result or threshold changes.',5)


def fig4():
    data,coverage=external_data();data.to_csv(SOURCE/'fig4_six_external_seed_ratios.csv',index=False)
    specs=[('C',[.18,.605,.28,.23],'a','Dynamics · Jerber'),('B',[.64,.495,.25,.34],'b','Chemical / stimulus'),('A',[.18,.265,.28,.24],'c','Genetic perturbation · Atlas'),('D',[.64,.25,.25,.17],'d','Regulatory')]
    with style():
        fig=figure(240,'External evidence across four task tracks')
        for task,rect,letter,title in specs:
            ax=heading(fig,rect,letter,title);models=TASKS[task][1];vv=[];labels=[]
            rows=[(m,study) for m in models for study in sorted(data.loc[data.model==m,'study'].unique())] if task=='B' else [(m,None) for m in models]
            for i,(m,study) in enumerate(rows):
                sub=data[(data.model==m)&(data.study.eq(study) if study else True)];suffix={'scVIDR':'†','D-SPIN':'‡','scDiffusion':'‡','CellOracle':'§','CMonge':'*' if study=='Fergusson' else ''}.get(m,'');labels.append(m+suffix)
                if m=='RegVelo':ax.axhspan(i-.45,i+.45,color=MISSING);ax.text(.5,i,'Unresolved S/U input',transform=ax.get_yaxis_transform(),ha='center',va='center',fontsize=6.1,color=MUTED);continue
                if m=='CellOracle':ax.axhspan(i-.45,i+.45,color='#F4E9D9',hatch='///',ec='#E0C7A0',lw=0)
                for k,r in enumerate(sub.sort_values('seed').itertuples()):
                    v=100*(1-r.ratio);vv.append(v);ax.barh(i+(k-1)*.18,v,height=.16,color=strong(COLORS[m]),edgecolor='white',lw=.25,zorder=2)
                if m!='CellOracle' and (sub.ratio<.99).all():ax.text(1.02,i,'●',transform=ax.get_yaxis_transform(),va='center',fontsize=7,color=GOOD)
                if task=='B':ax.text(1.06,i,sub.study.iloc[0],transform=ax.get_yaxis_transform(),va='center',fontsize=5.4,color=MUTED)
            ax.set_xscale('symlog',linthresh=2);ax.axvline(0,lw=.8,color=INK);ax.set(yticks=range(len(rows)),yticklabels=labels,ylim=(len(rows)-.35,-.7),xlabel='MSE gain (%)');ax.minorticks_off()
            if vv:ax.set_xlim(min(min(vv)*1.5,-3),max(max(vv)*1.5,3))
            for label,(m,study) in zip(ax.get_yticklabels(),rows):label.set_color(strong(COLORS[m]));label.set_fontweight('bold')
            if task=='C':ax.set_xticks([-100000,-1000,-10,0],['−100k','−1k','−10','0'])
            elif task=='A':ax.set_xticks([-1000,-100,-10,0],['−1k','−100','−10','0'])
            elif task=='B':ax.set_xticks([-1000,-10,0,10],['−1k','−10','0','10'])
            else:ax.set_xticks([-2,0,2,10],['−2','0','2','10'])
            ax.tick_params(labelsize=9)
        e=heading(fig,[.20,.10,.67,.075],'e','Assessment status · model counts')
        for i,(task,(name,models)) in enumerate(TASKS.items()):
            sub=coverage[coverage.model.isin(models)];counts=[int(sub.accepted_for_primary_external_summary.sum()),int((sub.model=='CellOracle').sum()),int((sub.model=='RegVelo').sum())];left=0
            for n,color,hatch in zip(counts,[GOOD,'#B8A071','#7A8C96'],[None,'///','xx']):
                e.barh(i,n,left=left,height=.67,color=color,hatch=hatch,edgecolor='white',lw=.5)
                if n:e.text(left+n/2,i,str(n),ha='center',va='center',fontsize=6.5,color='white' if color==GOOD else INK)
                left+=n
        e.set(yticks=range(4),yticklabels=['Genetic','Chemical','Dynamics','Regulatory'],ylim=(3.6,-.6),xlim=(0,10),xticks=[]);e.spines[:].set_visible(False);e.tick_params(labelsize=6)
        fig.text(.5,.945,'MSE gain vs matched baseline · positive = lower error · ● all-seed gain >1%' ,ha='center',fontsize=6.7,color=MUTED)
        fig.text(.5,.917,'Jerber: 12 donors / 3 pools · Atlas: 8 mice / 1 pool',ha='center',fontsize=6.2,color=MUTED)
        fig.text(.5,.893,'TCDD: 15 treated + 3 vehicle mice · Fergusson: 6 donors · MAP: 4 cell lines',ha='center',fontsize=9,color=MUTED)
        fig.legend(handles=[Rectangle((0,0),1,1,facecolor=c,hatch=h,label=l) for c,h,l in [(GOOD,None,'Primary assessment'),('#B8A071','///','Exploratory'),('#7A8C96','xx','Input gap')]],loc='center',bbox_to_anchor=(.5,.078),ncol=3,fontsize=6.3)
        foot(fig,'135 primary fits (22 models) · CellOracle: 12 exploratory fits · RegVelo: input gap',.061)
        foot(fig,'† Development exposure · ‡ Seen-condition generation · § Source QC unresolved',.037)
        foot(fig,'* Earlier CMonge reference · MAP: unconverged fixed-budget adaptation',.013)
        save(fig,4,'external_evidence','External assessment across biological contexts','Task-specific external evidence has explicit primary, exploratory and unresolved status.',
             'a–d, All72 cohort seed estimates, including earlier CMonge context, displayed as100×(1−frozen ratio) without refitting. Each group of three bars represents computational seeds; signed-log axes preserve large losses and modest gains. No study or negative outcome is excluded. Points identify the unchanged primary all-seed>1% numeric rule and do not include exploratory CellOracle. Native track meanings, shared controls/pools, paired donors, known-condition generation, scVIDR development exposure and unconverged MAP adaptation are retained. e,22 primary-summary models/135 fits, one exploratory model/12 fits, one input gap/no fit. Earlier CMonge is not added to147 new fits. No universal external-generalization or independent-replication claim is made.',5)

def fig5():
    d=biology_decisions();keys=['overall_mse_better_all_seeds','recall_decision','direction_decision','response_mse_decision'];names=['MSE','Recall','Direction','Amplitude']
    flags=np.column_stack([d[key].to_numpy(dtype=bool) if i==0 else d[key].eq('PASS').to_numpy() for i,key in enumerate(keys)])
    patterns=list(itertools.product([False,True],repeat=4));ns={p:int(np.all(flags==p,axis=1).sum()) for p in patterns};patterns.sort(key=lambda p:(-ns[p],-sum(p),p));assert sum(ns.values())==116
    mse=flags[:,0];joint=np.all(flags[:,1:],axis=1);assert (mse.sum(),joint.sum(),(mse&joint).sum())==(24,16,6)
    genetic=old('figure_6_direction_records.csv');genetic=genetic[genetic.fraction==.05];rep=bio('repeat_summary.csv');rep=rep[rep.fraction==.05].copy();rep['program_ratio']=rep.model_program_mse/rep.baseline_program_mse;programs=rep.groupby(['model','dataset','board'],as_index=False).program_ratio.mean();models=[m for m in MODELS if m in set(programs.loc[programs.program_ratio.notna(),'model'])]
    shown=[p for p in patterns if ns[p]>0]
    with style():
        fig=figure(240,'Expression accuracy and observed response recovery differ')
        a=heading(fig,[.32,.65,.63,.21],'a','Endpoint intersections · all 116 cases')
        for j,p in enumerate(shown):
            color=PURPLE if all(p) else '#2878D0' if p[0] else GOOD if all(p[1:]) else '#65BFC4' if any(p) else '#355D79';a.bar(j,ns[p],color=color,width=.77)
            a.text(j,ns[p]+.8,str(ns[p]),ha='center',fontsize=6.5,fontweight='bold',color=INK)
        a.set(xlim=(-.7,len(shown)-.3),ylim=(0,66),xticks=[],ylabel='Model–dataset–budget cases')
        mat=fig.add_axes([.32,.475,.63,.135]);mat.set(xlim=(-.7,len(shown)-.3),ylim=(3.5,-.5),xticks=[],yticks=range(4),yticklabels=names);mat.spines[:].set_visible(False);mat.tick_params(length=0,labelsize=7)
        for i in range(4):
            if i%2==0:mat.axhspan(i-.47,i+.47,color='#F0F3F4',zorder=0)
        for j,p in enumerate(shown):
            ids=np.where(p)[0];mat.scatter([j]*4,range(4),s=28,color='#CEDAE1')
            if len(ids):mat.plot([j,j],[min(ids),max(ids)],color=PURPLE if all(p) else INK,lw=1.2);mat.scatter([j]*len(ids),ids,s=50,color=PURPLE if all(p) else INK,zorder=3)
        total=fig.add_axes([.105,.475,.115,.135]);total.barh(range(4),flags.sum(axis=0),height=.60,color=['#2878D0','#16A6A0','#EF9B28','#8B5BCB']);total.set(ylim=(3.5,-.5),xlim=(36,0),yticks=[],xticks=[0,16,32]);total.spines[['top','right','left']].set_visible(False);total.tick_params(labelsize=6)
        for i,n in enumerate(flags.sum(axis=0)):total.text(n+.7,i,str(n),ha='right',va='center',fontsize=7,fontweight='bold')
        total.set_xlabel('All-seed passes',fontsize=6.5)
        b=heading(fig,[.12,.10,.33,.255],'b','Expression vs direction')
        for r in genetic.itertuples():b.scatter(r.mse_gain_pct,r.direction_gap_pp,s=32,marker=BOARD_MARK[r.board],facecolor=strong(COLORS[r.model]) if r.board=='best' else 'white',edgecolor=strong(COLORS[r.model]),lw=.6)
        b.axhline(0,color=MUTED,lw=.7);b.axvline(0,color=MUTED,lw=.7);b.set_xscale('symlog',linthresh=5);b.set_xticks([-10000,-100,-5,0,20],['−10k','−100','−5','0','20']);b.set(xlabel='MSE gain (%)',ylabel='Direction difference (pp)');b.minorticks_off()
        c=heading(fig,[.66,.095,.29,.27],'c','Program recovery')
        for i,m in enumerate(models):
            part=programs[(programs.model==m)&programs.program_ratio.notna()]
            for k,r in enumerate(part.itertuples()):c.scatter(r.program_ratio,i+(-.11 if r.board=='best' else .11)+(k%5-2)*.018,s=32,marker=BOARD_MARK[r.board],facecolor=strong(COLORS[m]) if r.board=='best' else 'white',edgecolor=strong(COLORS[m]),lw=.65)
        log_axis(c,programs.program_ratio.dropna(),'Program MSE / baseline');c.set_xlim(min(.7,programs.program_ratio.min()*.8),programs.program_ratio.max()*1.25);c.set(yticks=range(len(models)),yticklabels=models,ylim=(len(models)-.3,-.7));c.tick_params(axis='y',labelsize=5.8);color_models(c,models)
        for xx,n,label,color,tint in [(.16,24,'MSE wins','#2878D0','#E9F2FD'),(.50,16,'Joint-response\nwins',GOOD,'#E5F7F1'),(.84,6,'Overlap',PURPLE,'#F1E9FB')]:
            fig.patches.append(FancyBboxPatch((xx-.14,.900),.28,.058,boxstyle='round,pad=.003,rounding_size=.012',transform=fig.transFigure,fc=tint,ec='none'))
            fig.text(xx-.075,.927,str(n),fontsize=23,fontweight='bold',color=color,ha='center',va='center');fig.text(xx+.045,.927,label,fontsize=10,color=INK,ha='center',va='center')
        fig.text(.5,.435,'All 116 cases shown · 59 pass none · 7 other patterns have zero cases',ha='center',fontsize=9,color=MUTED)
        board_key(fig,.30,.397)
        foot(fig,'102 matched genetic summaries; GPerturb D045 retains 672 conditions.',.049)
        foot(fig,'Programs: original 3-seed means; ≥10 genes / 10% coverage. D015 unscorable.',.025)
        save(fig,5,'biological_fidelity','Expression accuracy and observed response recovery differ','Lower mean RNA MSE does not guarantee improved recovery of observed RNA responses.',
             'a, Exact UpSet-style counts from the frozen116-comparison endpoint decisions. All9 observed combinations are shown, including59 all-false cases, which a union-only set plot would omit. The remaining seven combinations have zero cases and remain in the complete16-pattern source table. Rows encode all-three-seed improvement in MSE, recall, direction and amplitude. Marginals24/27/30/33 and intersections retain the same strict rules. Joint response requires recall,direction,amplitude;16 satisfy it and6 also satisfy MSE. b, All102 primary genetic-direction summaries; scope remains distinct from the response-profile module and672 GPerturb conditions are not replaced with678 expression-main conditions. c, Every eligible model–dataset–board program mean, with the original arithmetic mean of three saved seed ratios. No model is filtered, no new average across datasets or programs is introduced and original program eligibility is unchanged. These observed RNA-response endpoints do not establish independently replicated DEG significance.',3)
    pd.DataFrame([dict(zip(names,p),count=ns[p]) for p in patterns]).to_csv(SOURCE/'fig5_six_all16_intersections.csv',index=False)

def fig6():
    costs=old('figure_7_all_observed_costs.csv');front=old('figure_7_pareto_points.csv');ds=['D029','D048','D065','D055'];best=costs[(costs.board=='best')&costs.dataset.isin(ds)];assert len(best)==24 and best.model.nunique()==24
    with style():
        fig=figure(250,'Measured resources and prediction accuracy')
        rows=best.set_index('model').loc[MODELS]
        for j,(field,title,lower,upper) in enumerate([('charged_training_s','Charged fit (s)','training_min','training_max'),('inference_s','Inference (s)','inference_min','inference_max'),('peak_host_gib','Host RSS (GiB)',None,None)]):
            ax=heading(fig,[.22+j*.255,.49,.215,.365],'a' if j==0 else '',title)
            if j:ax.texts[0].set_visible(False)
            for i,(m,r) in enumerate(rows.iterrows()):
                if field=='peak_host_gib':ax.barh(i,r[field],color=COLORS[m],height=.67,edgecolor='white',lw=.3)
                else:
                    ax.hlines(i,r[lower],r[upper],color=COLORS[m],lw=1.3);ax.scatter(r[field],i,s=42,color=COLORS[m],edgecolor='white',lw=.4,zorder=3)
            ax.set(ylim=(23.7,-.7),yticks=range(24),yticklabels=[f'{i+1:02d} {m}' for i,m in enumerate(MODELS)] if j==0 else [])
            if j==0:color_models(ax,MODELS)
            if field!='peak_host_gib':
                ax.set_xscale('log');lo=rows[lower].min()*.7;hi=rows[upper].max()*1.5;ax.set_xlim(lo,hi)
                exp=np.arange(np.ceil(np.log10(lo)),np.floor(np.log10(hi))+1);ax.set_xticks([10.**e for e in exp[::max(1,int(np.ceil(len(exp)/3)))]])
            else:ax.set_xlim(0,rows[field].max()*1.15);ax.set_xticks([0,10,20])
            ax.minorticks_off();ax.tick_params(labelsize=9)
            for line in [5.5,14.5,19.5]:ax.axhline(line,color='#C9D5DE',lw=.8)
        for k,(dataset,task) in enumerate(zip(ds,TASKS)):
            ax=heading(fig,[.11+k*.225,.12,.17,.225],chr(98+k),TASKS[task][0].replace('Chemical / stimulus','Chemical'))
            part=best[best.dataset==dataset];ax.set_xscale('log');ax.set_yscale('log')
            for r in part.itertuples():
                ax.scatter(r.charged_training_s,r.ratio,s=60,marker='o' if r.hardware=='CPU' else 'D',color=COLORS[r.model],edgecolor='white',lw=.5,zorder=3)
                code=MODELS.index(r.model)+1;off={'GEARS':(3,4),'GPerturb':(3,-10),'State':(-14,-11),'CMonge':(-14,5),'scVIDR':(2,-11),'CRISP':(3,-10),'chemCPA':(-13,6),'MIOFlow':(2,-11),'scNODE':(2,5),'scChronos':(-14,4),'D-SPIN':(-14,-12)}.get(r.model,(3,4))
                ax.annotate(f'{code:02d}',(r.charged_training_s,r.ratio),xytext=off,textcoords='offset points',fontsize=9,color=COLORS[r.model],fontweight='bold')
            for hw,group in front[(front.dataset==dataset)&(front.board=='best')&(front.phase=='charged_training_s')].groupby('hardware'):
                g=group.sort_values('cost');ax.step(g.cost,g.relative_mse,where='post',color=INK,lw=1.1,ls='-' if hw=='CPU' else '--')
            ax.axhline(1,color=MUTED,lw=.7,ls=':');ax.set_xlim(part.charged_training_s.min()*.55,part.charged_training_s.max()*2.8);ax.set_ylim(min(.6,part.ratio.min()*.8),part.ratio.max()*1.6)
            lo,hi=ax.get_xlim();exp=np.arange(np.ceil(np.log10(lo)),np.floor(np.log10(hi))+1);ax.set_xticks([10.**e for e in exp[::max(1,int(np.ceil(len(exp)/3)))]])
            ax.minorticks_off();ax.tick_params(labelsize=9);ax.set_xlabel('Charged fit (s)\n'+dataset,fontsize=9)
            if k==0:ax.set_ylabel('MSE / baseline',fontsize=10)
            for v in part.charged_training_s:assert ax.get_xlim()[0]<=v<=ax.get_xlim()[1]
            for v in part.ratio:assert ax.get_ylim()[0]<=v<=ax.get_ylim()[1]
        fig.text(.5,.935,'24 models · 4 native-task examples · 72 repeats · 12 h board',ha='center',fontsize=10,color=MUTED)
        fig.text(.5,.90,'Resource points and bars: three-seed means; intervals: seed extrema',ha='center',fontsize=9,color=MUTED)
        fig.legend(handles=[Line2D([],[],ls='',marker='o',color=INK,label='CPU',ms=6),Line2D([],[],ls='',marker='D',color=INK,label='CPU + NPU',ms=6),Line2D([],[],color=INK,label='Pareto frontier')],loc='center',bbox_to_anchor=(.55,.415),ncol=3,fontsize=9)
        fig.text(.5,.385,'Lower panels: model IDs match the resource rows above',ha='center',fontsize=9,color=MUTED)
        foot(fig,'Compare within native dataset, board and hardware. RSS is host-process memory.',.043)
        foot(fig,'Single-final-fit costs within native clock scopes; hardware-specific comparisons.',.020)
        save(fig,6,'computational_efficiency','Measured resources and prediction quality','Native resource requirements accompany prediction accuracy.',
             'a, Complete native charged training, inference and host RSS for the same four pre-existing task examples,24 models and72 repeats; points/bars are original seed means and timing ranges are original extrema. RSS is a recorded process peak summary, not total device memory. b–e, Unchanged per-task error/cost points and frozen within-hardware frontier memberships. IDs map directly to resource rows; point shape identifies CPU versusCPU+NPU only in these lower panels. All native charge definitions, workloads, missingness and comparison boundaries are preserved. No fit, model-selection rule, frontier or hardware-normalized cost is newly estimated.',5)
    best.to_csv(SOURCE/'fig6_six_native_cost_examples.csv',index=False)


if __name__=='__main__':
    for n in (sys.argv[1:] or [str(i) for i in range(1,7)]):globals()['fig'+n]()
