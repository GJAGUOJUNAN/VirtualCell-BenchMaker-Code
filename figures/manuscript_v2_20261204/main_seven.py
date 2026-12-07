"""Seven-question main narrative. Frozen scores only; no new statistical tests."""
import sys
from common_v2 import *
from main_comparisons import gains, legacy_main
from main_priority import external_data, biology_decisions

BOARD_MARK={'best':'o','budget':'^'}
_axis=axis
def axis(fig,rect,letter,title):
    ax=_axis(fig,rect,letter,title)
    ax.texts[0].set_position((-.10,1.055))
    return ax

def board_key(fig,x=.5,y=.94):
    fig.legend(handles=[Line2D([],[],marker=BOARD_MARK[b],ls='',color=INK,mfc=INK if b=='best' else 'white',label=BOARD_LABEL[b],markersize=4) for b in BOARDS],loc='center',bbox_to_anchor=(x,y),ncol=2,fontsize=7)

def log_axis(ax,values,label):
    values=np.asarray(values,dtype=float);values=values[np.isfinite(values)&(values>0)]
    ax.set_xscale('log');ax.set_xlim(min(.7,values.min()/.85),max(1.3,values.max()*1.2));ax.axvline(1,color=MUTED,lw=.7,ls='--',zorder=0);ax.minorticks_off();ax.set_xlabel(label,fontsize=7)

def fig1():
    # Preserve the original horizontal five-stage pipeline and framed rule cards.
    sys.path.insert(0,str(V1));import common as legacy
    namespace={'__file__':str(V1/'figure_1.py'),'__name__':'original_workflow'}
    code=(V1/'figure_1.py').read_text(encoding='utf-8').replace('Select from 3 candidates','Validation-based selection')
    exec(compile(code,namespace['__file__'],'exec'),namespace)
    with style():
        fig=cns.figure(180,166,unit='mm');ax=fig.add_axes([0,0,1,1],xlim=(0,180),ylim=(0,166));ax.axis('off')
        namespace['workflow'](ax)
        # Keep the accepted five-stage layout; make validation availability explicit.
        for t in ax.texts:
            if t.get_text()=='Independent\nselection':t.set_text('Configuration')
            if t.get_text()=='3 candidates per board':t.set_text('Select / default')
        from caption_figure_corrections import comparison_rules
        comparison_rules(ax,namespace)
        section=namespace['section'];card=namespace['labeled_card'];center=namespace['center'];chip=namespace['chip']
        section(ax,55,'Three linked evidence layers','d')
        entries=[(5,'Benchmark','24 models · 15 datasets','546 scored repeats','Baselines · seeds · budgets','#D1E6F8'),
                 (63,'External assessment','Four native task tracks','Primary / exploratory / input gap','135 primary + 12 exploratory fits','#DCE9D8'),
                 (121,'Biological response','Model predictions','Genes · direction · amplitude','Functional programs · coverage','#F3D6DF')]
        for x,title,line1,line2,line3,fill in entries:
            card(ax,x,12,54,39,title)
            chip(ax,x+3,33.5,48,7,line1,fill,size=6.6,weight='bold')
            center(ax,x+27,27,line2,size=6.5);center(ax,x+27,20.5,line3,size=5.8)
        center(ax,90,7,'96 definitions · 92 applicable · 4 native NA · 6 incomplete evaluations (cNA)',size=6.2)
        center(ax,90,2.5,'Default configuration: D008, D027, D048 and D059 (no independent validation set).',size=6.1)
        save(fig,1,'study_framework','Study framework','Task-matched comparison links three distinct evidence layers.',
             'The original five-stage horizontal workflow and framed comparison-rule layout are retained. Each budget independently selects among three validation candidates and evaluates three computational seeds. The benchmark, external assessment and biological-response layers retain separate frozen inputs and denominators. There are 96 definitions,92 native-applicable combinations and546/552 scored repeats; four native exclusions and six D045 fair-condition NA are distinct. Biological grouping follows documented source metadata; pooled data do not gain invented donor identities. Final fairness audit status is unchanged.',4)

def fig2():
    x=gains();counts=old('figure_2_baseline_totals.csv');records=[]
    with style():
        fig=figure(225,'Global benchmark landscape: strong baselines narrow model advantage');board_key(fig,.41,.935)
        a=axis(fig,[.22,.17,.43,.71],'a','Every scored model–dataset group')
        for i,m in enumerate(MODELS):
            part=x[x.model==m];datasets=[d for d in DATASETS if d in set(part.dataset)]
            for r in part.itertuples():
                offset=(datasets.index(r.dataset)-(len(datasets)-1)/2)*.075+(-.11 if r.board=='best' else .11)
                a.scatter(r.optimized_ratio,i+offset,s=22,marker=BOARD_MARK[r.board],facecolor=COLORS[m] if r.board=='best' else 'white',edgecolor=COLORS[m],lw=.8,zorder=3)
            if i%2==0:a.axhspan(i-.47,i+.47,color='#F3F5F5',zorder=0)
        log_axis(a,x.optimized_ratio,'Three-seed mean MSE / strong baseline')
        a.set(ylim=(23.7,-.7),yticks=range(24),yticklabels=MODELS);color_models(a,MODELS)
        start=0
        for task,(name,models) in TASKS.items():
            end=start+len(models);a.axhline(end-.5,color='white',lw=3)
            a.text(-.40,(start+end-1)/2,name,transform=a.get_yaxis_transform(),rotation=90,va='center',ha='center',fontsize=7,color=TASK_COLORS[task],fontweight='bold');start=end
        b=axis(fig,[.77,.64,.18,.21],'b','Stable wins shrink')
        for i,board in enumerate(BOARDS):
            values=[int(counts[(counts.board==board)&(counts.baseline==base)]['count'].iloc[0]) for base in ['original','strong']]
            b.plot([0,1],values,color=GOOD if i==0 else PURPLE,lw=1.3,marker=BOARD_MARK[board],ms=5)
            for j,v in enumerate(values):b.text(j+(-.09 if j==0 else .09),v+(-1.8 if i==0 else 1.8),str(v),ha='right' if j==0 else 'left',fontsize=8,fontweight='bold',color=GOOD if i==0 else PURPLE)
        b.set(xticks=[0,1],xticklabels=['Original','Strong'],xlim=(-.27,1.27),ylim=(5,33),yticks=[10,20,30]);b.set_ylabel('All-three-seed wins',fontsize=7);b.tick_params(axis='x',labelsize=6.5)
        c=axis(fig,[.77,.26,.18,.24],'c','Wins by native task')
        for k,(task,(name,models)) in enumerate(TASKS.items()):
            for j,board in enumerate(BOARDS):
                part=x[(x.track==task)&(x.board==board)];n=int(part.optimized_gains.map(lambda v:(v>0).all()).sum());total=len(part);y=k+(j-.5)*.3
                c.barh(y,n/total,color=TASK_COLORS[task] if j==0 else 'white',edgecolor=TASK_COLORS[task],height=.27,hatch=None if j==0 else '///',lw=.7)
                c.text(n/total+.025,y,f'{n}/{total}',va='center',fontsize=6.2,color=INK);records.append(dict(track=task,board=board,wins=n,scored=total))
        c.set(yticks=range(4),yticklabels=['Genetic','Chemical','Dynamics','Regulatory'],ylim=(3.6,-.6),xlim=(0,.9),xticks=[0,.25,.5,.75]);c.tick_params(axis='y',labelsize=6.2);c.set_xlabel('Fraction of scored groups',fontsize=6.4)
        foot(fig,'182 scored groups · each point is one dataset and budget; all 24 models remain visible.',.09)
        foot(fig,'Native applicability and six fair-condition NA remain explicit in Supplementary Figs. S20–23 and S35.',.059)
        foot(fig,'Model-specific seed-common scopes support baseline comparisons; pair-common scopes support Fig. 4.',.028)
        save(fig,2,'baseline_landscape','Global benchmark landscape','Stronger simple references reduce the breadth of stable model advantage.',
             'a, All182 scored model–dataset–board groups, with the original arithmetic three-seed mean relative MSE and no cross-dataset averaging. Native task groups retain all24 model identities. Filled circles and open triangles denote independent12h and30min boards. b, Frozen original-to-strong all-seed win counts:27 to13 of90 at12h and27 to12 of92 at30min. c, The same all-seed rule stratified by native track; numerator and denominator are printed. Dot separation only identifies dataset/budget observations. No statistical testing, model ranking across tasks or missing-value imputation is added. Complete matrices and all seeds remain supplementary.',3)
    pd.DataFrame(records).to_csv(SOURCE/'fig2_task_win_counts.csv',index=False)

def fig3():
    x=gains();paired=x[x.board=='best'].merge(x[x.board=='budget'],on=['track','dataset','model'],suffixes=('_best','_budget'));assert len(paired)==90
    stable=x[x.optimized_gains.map(lambda v:(v>0).all())][['track','model','dataset']].drop_duplicates();stable['order']=stable.model.map({m:i for i,m in enumerate(MODELS)});stable=stable.sort_values(['order','dataset']);assert len(stable)==14
    with style():
        fig=figure(225,'Stability depends on both computational seeds and independent budgets')
        a=axis(fig,[.13,.57,.46,.32],'a','The same 90 conditions under two budgets')
        for r in paired.itertuples():
            a.plot([min(r.optimized_ratios_budget),max(r.optimized_ratios_budget)],[r.optimized_ratio_best]*2,color='#C5CFD2',lw=.45,zorder=0)
            a.plot([r.optimized_ratio_budget]*2,[min(r.optimized_ratios_best),max(r.optimized_ratios_best)],color='#C5CFD2',lw=.45,zorder=0)
        for task in TASKS:
            part=paired[paired.track==task];cns.scatterplot(part,x='optimized_ratio_budget',y='optimized_ratio_best',s=19,color=TASK_COLORS[task],ax=a,legend=False,zorder=3)
        hi=max(paired.optimized_ratio_best.max(),paired.optimized_ratio_budget.max())*1.8;a.plot([.5,hi],[.5,hi],ls='--',lw=.7,color=MUTED);a.axvline(1,lw=.6,color=MUTED);a.axhline(1,lw=.6,color=MUTED)
        a.set(xscale='log',yscale='log',xlim=(.5,hi),ylim=(.5,hi),xlabel='30 min · MSE / strong baseline',ylabel='12 h · MSE / strong baseline');a.minorticks_off()
        b=axis(fig,[.74,.65,.20,.17],'b','Full-board seed agreement')
        labels=['All improve','Mixed / zero','All worse'];colors=[GOOD,'#C4B394',BAD]
        for i,board in enumerate(BOARDS):
            part=x[x.board==board];v=part.optimized_gains;ns=[int(v.map(lambda a:(a>0).all()).sum()),int(v.map(lambda a:not((a>0).all() or (a<0).all())).sum()),int(v.map(lambda a:(a<0).all()).sum())];left=0
            for n,color in zip(ns,colors):b.barh(i,n,left=left,color=color,height=.48);b.text(left+n/2,i,str(n),ha='center',va='center',fontsize=7,color=INK);left+=n
        b.set(yticks=[0,1],yticklabels=['12 h','30 min'],ylim=(1.65,-.65),xlim=(0,96),xlabel='Scored groups',xticks=[0,30,60,90]);b.tick_params(labelsize=6.5)
        b.legend(handles=[Rectangle((0,0),1,1,color=c,label=l) for c,l in zip(colors,labels)],loc='upper left',bbox_to_anchor=(-.10,-.36),fontsize=6.2)
        c=axis(fig,[.27,.12,.66,.31],'c','All 14 conditions with stable advantage on at least one board')
        selected=[]
        for i,r in enumerate(stable.itertuples()):
            for j,board in enumerate(BOARDS):
                part=x[(x.model==r.model)&(x.dataset==r.dataset)&(x.board==board)]
                if part.empty:continue
                values=part.iloc[0].optimized_ratios;y=i+(j-.5)*.29;selected.extend(values)
                c.hlines(y,min(values),max(values),color=COLORS[r.model],lw=.8)
                c.scatter(values,[y]*3,s=16,marker=BOARD_MARK[board],facecolor=COLORS[r.model] if j==0 else 'white',edgecolor=COLORS[r.model],lw=.6,zorder=3)
        log_axis(c,selected,'MSE / strong baseline · points are individual computational seeds')
        c.set_xticks([.5,.75,1,2,4,8],['0.5','0.75','1','2','4','8'])
        c.set(ylim=(13.7,-.7),yticks=range(14),yticklabels=[r.model+' / '+r.dataset for r in stable.itertuples()]);color_models(c,stable.model.tolist());board_key(fig,.76,.48)
        foot(fig,'Ranges show computational-seed variation, not confidence intervals. Independently selected budgets are not a learning curve.',.025)
        fig.legend(handles=[Line2D([],[],marker='o',ls='',color=TASK_COLORS[t],label=name,markersize=4) for t,(name,_) in TASKS.items()],loc='upper center',bbox_to_anchor=(.47,.956),ncol=4,fontsize=6.5)
        save(fig,3,'budget_seed_stability','Stability across seeds and budgets','A favourable result on one board does not establish stable advantage.',
             'a, All90 scored model–dataset conditions common to both independent budget boards. Points are three-seed mean error ratios; thin horizontal and vertical ranges retain each board’s seed extrema. b, Complete counts:13/12/65 at12h and12/10/70 at30min for all improve/mixed or zero/all worse. c, The pre-existing14-condition subset defined by all-three-seed improvement on at least one board, retaining every available seed on both boards. The complete benchmark, not this subset, defines panels a,b. All92 applicable definitions, native NA and conditional NA remain in supplementary matrices.',3)

def fig4():legacy_main(4)

def fig5():
    d=old('figure_5_donors.csv');models=TASKS['C'][1];names=[f'Donor {i:02d}' for i in range(1,13)]
    values=lambda r:np.array([r[f'mse_seed_{s}']/r.baseline_mse for s in SEEDS])
    d['values']=d.apply(values,axis=1);case=d[d.model=='scChronos'];wins={b:np.sum(np.vstack(case[case.board==b]['values'])<1,axis=0) for b in BOARDS}
    with style():
        fig=figure(210,'Donor-resolved evidence reveals a budget-dependent scChronos advantage')
        a=axis(fig,[.16,.50,.77,.37],'a','The same 12 biological donors · paired budget outcomes')
        for i,name in enumerate(names):
            rows=case[case.donor==name].set_index('board');v=rows.loc['best','values'];w=rows.loc['budget','values']
            if i%2==0:a.axhspan(i-.47,i+.47,color='#F2F5F5',zorder=0)
            for k in range(3):
                y=i+(k-1)*.17;a.plot([v[k],w[k]],[y,y],color=COLORS['scChronos'],alpha=.40,lw=.7)
                a.scatter(v[k],y,marker=['o','s','^'][k],s=23,color=COLORS['scChronos'],zorder=3)
                a.scatter(w[k],y,marker=['o','s','^'][k],s=23,facecolor='white',edgecolor=COLORS['scChronos'],lw=.8,zorder=3)
        log_axis(a,np.concatenate(case['values'].tolist()),'Donor MSE / strong baseline');a.set(yticks=range(12),yticklabels=[f'D{i:02d}' for i in range(1,13)],ylim=(11.7,-.7));a.set_xticks([.75,1,2,4,8],['0.75','1','2','4','8'])
        fig.legend(handles=[Line2D([],[],ls='',marker=m,color=COLORS['scChronos'],label=str(s),markersize=4) for m,s in zip(['o','s','^'],SEEDS)],loc='center',bbox_to_anchor=(.35,.935),ncol=3,fontsize=6.5)
        fig.text(.72,.935,'Filled: 12 h   Open: 30 min',ha='center',fontsize=6.8,color=MUTED)
        b=axis(fig,[.22,.17,.35,.20],'b','All five models · every donor')
        for i,m in enumerate(models):
            for j,board in enumerate(BOARDS):
                part=d[(d.model==m)&(d.board==board)].set_index('donor').loc[names]
                for k,r in enumerate(part.itertuples()):
                    y=i+(j-.5)*.31+(k-5.5)*.018
                    b.scatter(np.mean(r.values),y,s=16,marker=BOARD_MARK[board],facecolor=COLORS[m] if j==0 else 'white',edgecolor=COLORS[m],lw=.65,alpha=.9)
        log_axis(b,d.mean_ratio,'Seed-mean donor MSE ratio');b.set(yticks=range(5),yticklabels=models,ylim=(4.6,-.6));color_models(b,models)
        c=axis(fig,[.72,.17,.22,.20],'c','Donors improved · scChronos')
        for j,board in enumerate(BOARDS):
            xpos=np.arange(3)+(j-.5)*.28;c.bar(xpos,wins[board],width=.25,color=COLORS['scChronos'] if j==0 else 'white',edgecolor=COLORS['scChronos'],hatch=None if j==0 else '///',lw=.8)
            for p,n in zip(xpos,wins[board]):c.text(p,n+.35,str(n),ha='center',fontsize=7,fontweight='bold',color=INK)
        c.set(xticks=range(3),xticklabels=['11017','22039','33071'],ylim=(0,14),yticks=[0,6,12],ylabel='Donors');c.tick_params(axis='x',labelsize=6)
        foot(fig,'D065 · one held-out stage · 12 h: the same 11/12 donors improve in all seeds; pooled MSE gain 13.6539%.',.08)
        foot(fig,'Biological units ≠ computational seeds. This within-dataset donor analysis is distinct from external validation.',.04)
        save(fig,5,'donor_consistency','Donor-resolved validation','The scChronos advantage is localized to donors and depends on the independently selected budget.',
             'a, All72 scChronos donor/budget/seed values. Lines connect the same donor and seed between the12h filled point and30min open point; shapes identify computational seeds, not independent donors. b, All120 donor–model–budget arithmetic seed means for all five models, without filtering. c, Improved-donor counts per computational seed:11/11/11 at12h versus11/0/0 at30min. D065 provides12 held-out donors in one stage. The13.6539% pooled improvement is the existing12h overall score; it is not the mean of donor ratios or evidence of universal external validation.',3)

def fig6():
    data,coverage=external_data();data.to_csv(SOURCE/'fig6_external_seed_ratios.csv',index=False);coverage.to_csv(SOURCE/'fig6_external_status.csv',index=False)
    specs=[('C',[.17,.65,.30,.21],'a','Dynamics · Jerber'),('B',[.65,.53,.25,.33],'b','Chemical / stimulus'),('A',[.17,.29,.30,.24],'c','Genetic perturbation · Atlas'),('D',[.65,.29,.25,.17],'d','Regulatory')]
    with style():
        fig=figure(245,'External validation across four task tracks: evidence and limits')
        for task,rect,letter,title in specs:
            models=TASKS[task][1];ax=axis(fig,rect,letter,title);vals=[];labels=[]
            for i,m in enumerate(models):
                part=data[data.model==m];labels.append(m+({'scVIDR':'†','D-SPIN':'‡','scDiffusion':'‡','CellOracle':'§','CMonge':'*'}.get(m,'')))
                if m=='RegVelo':ax.axhspan(i-.43,i+.43,color=MISSING);ax.text(.5,i,'Unresolved genuine S/U input',transform=ax.get_yaxis_transform(),ha='center',va='center',fontsize=6,color=MUTED);continue
                if m=='CellOracle':ax.axhspan(i-.43,i+.43,facecolor='#F3E9DA',hatch='///',edgecolor='#D8C6AA',lw=0)
                for study,part2 in part.groupby('study'):
                    v=part2.ratio.to_numpy();vals.extend(v);ax.hlines(i,v.min(),v.max(),color=COLORS[m],lw=1)
                    ax.scatter(v,i+np.array([-.10,0,.10]),s=19,color=COLORS[m],marker='D' if m=='CellOracle' else 'o',edgecolor='white',lw=.3,zorder=3)
                    if m!='CellOracle' and (v<.99).all():ax.scatter(np.median(v),i,s=60,facecolor='none',edgecolor=GOOD,lw=1.2,zorder=4)
                    if task=='B':ax.text(1.02,i,study,transform=ax.get_yaxis_transform(),va='center',fontsize=5.7,color=MUTED)
            log_axis(ax,vals,'Cohort MSE / matched strong baseline');ax.set(yticks=range(len(models)),yticklabels=labels,ylim=(len(models)-.3,-.7))
            for tick,m in zip(ax.get_yticklabels(),models):tick.set_color(COLORS[m]);tick.set_fontweight('bold')
            if task=='C':ax.text(0,-.36,'12 test donors / 3 shared pools; observed stages',transform=ax.transAxes,fontsize=6,color=MUTED)
            if task=='A':ax.text(0,-.25,'8 test mice / one Flexpool; no aggregate advantage',transform=ax.transAxes,fontsize=6,color=MUTED)
        e=axis(fig,[.20,.105,.64,.075],'e','Assessment status by native track · model counts')
        for y,(task,(name,models)) in enumerate(TASKS.items()):
            part=coverage[coverage.model.isin(models)];accepted=int(part.accepted_for_primary_external_summary.sum());explore=int((part.model=='CellOracle').sum());gap=len(part)-accepted-explore;left=0
            for n,color,hatch in [(accepted,'#91B9AE',None),(explore,'#DABD93','///'),(gap,'#BBC4C9','xx')]:
                e.barh(y,n,left=left,color=color,height=.64,hatch=hatch,edgecolor='white',lw=.6)
                if n:e.text(left+n/2,y,str(n),ha='center',va='center',fontsize=6.5,color=INK)
                left+=n
        e.set(yticks=range(4),yticklabels=['Genetic','Chemical','Dynamics','Regulatory'],ylim=(3.6,-.6),xlim=(0,10),xticks=[]);e.spines[:].set_visible(False);e.tick_params(labelsize=6)
        fig.legend(handles=[Rectangle((0,0),1,1,facecolor=c,hatch=h,label=l) for c,h,l in [('#91B9AE',None,'Primary assessment'),('#DABD93','///','Exploratory'),('#BBC4C9','xx','Input gap')]],loc='center',bbox_to_anchor=(.53,.055),ncol=3,fontsize=6.3)
        fig.text(.50,.93,'Points: three computational seeds · ranges: seed extrema · green ring: all seeds >1% gain',ha='center',fontsize=6.5,color=MUTED)
        fig.text(.50,.905,'TCDD: 15 treated + 3 vehicle mice · Fergusson: 6 paired donors · MAP: 4 cell lines / 8 plates',ha='center',fontsize=6.1,color=MUTED)
        foot(fig,'22 primary-summary models / 135 fits; CellOracle: 12 exploratory fits; RegVelo: no fit. Acceptance ≠ predictive advantage.',.027)
        foot(fig,'† Development-data exposure  ‡ Seen-condition generation  * Earlier CMonge context  § Source QC unresolved; MAP unconverged.',.011)
        save(fig,6,'external_evidence','External validation across task tracks','External evidence remains task-specific and its assessment status is explicit.',
             'a–d, All available model–study cohort ratios:23 models with results and the explicit RegVelo input gap. Every three-seed cohort estimate is plotted; horizontal ranges are seed extrema, not confidence intervals. Dynamic, chemical/stimulus, genetic and regulatory tracks retain native task meanings. A green ring denotes the frozen all-seed>1% numeric advantage rule, excluding exploratory CellOracle. Chemical rows identify studies; TCDD has15 treated mice and3 shared vehicle mice, Fergusson6 paired donors and MAP4 cell lines/8 plates/2 known drugs. scVIDR development exposure, D-SPIN/scDiffusion seen-condition generation, earlier CMonge context and MAP fixed-budget nonconvergence remain explicit. e,22 primary-summary models/135 fits, one exploratory model/12 fits, one input gap/no fit. The earlier CMonge reference is not added to147 new fits. No cross-study absolute-MSE ranking or newly trained result is introduced.',5)

def fig7():
    genetic=old('figure_6_direction_records.csv');genetic=genetic[genetic.fraction==.05].copy();assert len(genetic)==102
    d=biology_decisions();rep=bio('repeat_summary.csv');rep=rep[rep.fraction==.05].copy();rep['program_ratio']=rep.model_program_mse/rep.baseline_program_mse
    programs=rep.groupby(['dataset','board','model'],as_index=False).program_ratio.mean();models=[m for m in MODELS if m in set(d.model)]
    joint=d.gene_joint_decision.eq('PASS');mse=d.overall_mse_better_all_seeds;assert (len(d),mse.sum(),joint.sum(),(mse&joint).sum())==(116,24,16,6)
    with style():
        fig=figure(240,'Lower expression error does not guarantee biological-response fidelity')
        a=axis(fig,[.12,.61,.48,.28],'a','Expression accuracy versus response direction')
        a.axhline(0,color=MUTED,lw=.6);a.axvline(0,color=MUTED,lw=.6)
        for r in genetic.itertuples():a.scatter(r.mse_gain_pct,r.direction_gap_pp,s=19,marker=BOARD_MARK[r.board],facecolor=COLORS[r.model] if r.board=='best' else 'white',edgecolor=COLORS[r.model],lw=.6,zorder=3)
        focus=genetic[(genetic.model=='GPerturb')&(genetic.dataset=='D045')];a.scatter(focus.mse_gain_pct,focus.direction_gap_pp,s=58,facecolor='none',edgecolor=INK,lw=.8,zorder=4)
        a.set_xscale('symlog',linthresh=5);a.set_xlabel('MSE gain versus strong baseline (%)',fontsize=7);a.set_ylabel('Direction-accuracy difference (pp)',fontsize=7);a.minorticks_off()
        a.set_xticks([-10000,-100,-5,0,5,20],['−10,000','−100','−5','0','5','20'])
        a.text(.02,.05,'102 matched genetic summaries\nRing: GPerturb / D045; 672 conditions',transform=a.transAxes,fontsize=6,color=MUTED)
        c=axis(fig,[.77,.65,.18,.17],'b','MSE–response overlap')
        for i,(vals,colors) in enumerate([([6,18],[GOOD,'#B5C4CC']),([10,82],[GOOD,'#E2E7E9'])]):
            left=0
            for n,color in zip(vals,colors):c.barh(i,n,left=left,height=.45,color=color);c.text(left+n/2,i,str(n),ha='center',va='center',fontsize=8,color=INK,fontweight='bold');left+=n
        c.set(yticks=[0,1],yticklabels=['MSE wins','Other cases'],ylim=(1.7,-.7),xlim=(0,94),xticks=[0,24,60,92]);c.tick_params(labelsize=6);c.set_xlabel('Complete 116 comparisons',fontsize=6.5)
        c.legend(handles=[Rectangle((0,0),1,1,color=GOOD,label='Joint response passes')],loc='upper left',bbox_to_anchor=(-.1,-.34),fontsize=6)
        b=axis(fig,[.22,.16,.34,.33],'c','All models: response-endpoint outcomes')
        keys=['overall_mse_better_all_seeds','recall_decision','direction_decision','response_mse_decision']
        summary=[]
        for i,m in enumerate(models):
            part=d[d.model==m];total=len(part)
            for j,key in enumerate(keys):
                n=int(part[key].sum()) if j==0 else int(part[key].eq('PASS').sum());b.scatter(j,i,s=10+115*n/total,facecolor=GOOD if n else 'white',edgecolor=GOOD if n else '#C4CED1',lw=.7);b.text(j+.19,i,f'{n}/{total}',va='center',fontsize=5.8,color=INK);summary.append(dict(model=m,endpoint=key,passes=n,scored=total))
        b.set(xticks=range(4),xticklabels=['MSE','Recall','Direction','Amplitude'],yticks=range(len(models)),yticklabels=models,xlim=(-.45,3.73),ylim=(len(models)-.3,-.7));b.tick_params(axis='x',labelsize=6);color_models(b,models);b.spines[:].set_visible(False)
        b.text(0,-.17,'Bubble area: fraction with all-three-seed improvement\nText: pass / scored; joint rule requires all three gene endpoints',transform=b.transAxes,fontsize=6,color=MUTED)
        e=axis(fig,[.73,.17,.22,.30],'d','Program recovery')
        for i,dataset in enumerate(BIO_DATASETS):
            part=programs[(programs.dataset==dataset)&programs.program_ratio.notna()]
            for k,r in enumerate(part.itertuples()):
                y=i+(models.index(r.model)-(len(models)-1)/2)*.024+(-.09 if r.board=='best' else .09)
                e.scatter(r.program_ratio,y,s=18,marker=BOARD_MARK[r.board],facecolor=COLORS[r.model] if r.board=='best' else 'white',edgecolor=COLORS[r.model],lw=.7)
            if part.empty:e.text(.98,i,'Mapping unavailable' if dataset=='D015' else 'No eligible set',transform=e.get_yaxis_transform(),ha='right',va='center',fontsize=5.6,color=MUTED)
        log_axis(e,programs.program_ratio.dropna(),'Program-change MSE / baseline');e.set(yticks=range(8),yticklabels=BIO_DATASETS,ylim=(7.6,-.6));e.tick_params(labelsize=6)
        board_key(fig,.5,.94)
        foot(fig,'Only 6 of 24 all-seed MSE wins also pass the joint response-gene rule; 16 of 116 pass the joint rule overall.',.048)
        foot(fig,'Programs retain ≥10 genes and ≥10% coverage. Displayed ratios are the original arithmetic three-seed means.',.022)
        save(fig,7,'biological_fidelity','Biological fidelity beyond MSE','Expression accuracy, gene-response recovery and functional programs are distinct endpoints.',
             'a, All102 primary top5% genetic direction summaries plotted without fitting a new relationship; the signed symlog MSE axis preserves extreme negative gains. Ringed GPerturb D045 retains672 matched conditions and the direction-only scope, distinct from the678-condition expression table and the response-profile module. b, Complete116-case MSE/joint-response overlap:6 joint+MSE,18 MSE-only,10 joint-only,82 neither. Green is joint response passing, not a significance test. c, All15 evaluated models: all-three-seed passes/scored for overall MSE, observed-response recall, direction and amplitude; bubbles encode the displayed fractions and zero counts remain hollow. All348 underlying predictions and complete116 per-case decisions remain supplementary. d, Every eligible model–dataset–board program ratio, retaining arithmetic three-seed means, native gene axes and minimum10 genes/10% coverage. D015 mapping is unavailable; zero eligible sets are not failures. Top10% sensitivity, full response matrices, individual genes/programs and already-recorded correlations remain supplementary. No new test, resampling or outcome filtering is performed.',4)
    pd.DataFrame(summary).to_csv(SOURCE/'fig7_all_model_endpoint_counts.csv',index=False)
    programs.to_csv(SOURCE/'fig7_all_program_seed_means.csv',index=False)

if __name__=='__main__':
    for n in (sys.argv[1:] or [str(i) for i in range(1,8)]):globals()['fig'+n]()
