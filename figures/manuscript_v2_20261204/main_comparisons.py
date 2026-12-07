"""Complete baseline, stability, direction and measured-cost displays."""
import ast,importlib,sys
from common_v2 import *

def gains():
    x=read('output/model_gains.csv')
    for key in ['original','optimized']:
        x[key+'_gains']=x['seed_gain_'+key+'_pp'].map(lambda s:np.array(ast.literal_eval(s),dtype=float))
        x[key+'_ratios']=x[key+'_gains'].map(lambda v:1-v/100)
        x[key+'_ratio']=x[key+'_ratios'].map(np.mean)
    return x

def fig2():
    x=old('figure_S1_all_model_conditions.csv');counts=old('figure_2_baseline_totals.csv');x.to_csv(SOURCE/'fig2_all192_cells.csv',index=False)
    with style():
        fig=figure(235,'Strong baselines reshape the complete model-performance landscape')
        for k,(task,(name,models)) in enumerate(TASKS.items()):
            sub=x[x.track==task];datasets=[d for d in DATASETS if d in set(sub.dataset)];cols=[b+' / '+d for b in BOARDS for d in datasets]
            sub=sub.assign(col=sub.board+' / '+sub.dataset);tab=sub.pivot(index='model',columns='col',values='relative_mse').reindex(index=models,columns=cols)
            ax=axis(fig,[.17+(k%2)*.47,.62-(k//2)*.35,.35,.235],chr(97+k),name)
            mesh=ratio_matrix(ax,tab,models,cols,upper=18,fontsize=5.6);color_models(ax,models)
            ax.set_xticklabels([c.split(' / ')[1] for c in cols],rotation=90,fontsize=6.1)
            ax.axvline(len(datasets),color=INK,lw=1)
            ax.text(.25,1.04,'12 h',ha='center',transform=ax.transAxes,fontsize=6.7,color=MUTED);ax.text(.75,1.04,'30 min',ha='center',transform=ax.transAxes,fontsize=6.7,color=MUTED)
            for r in sub.itertuples():
                if r.status!='scored':
                    i=models.index(r.model);j=cols.index(r.col);conditional='conditional' in r.status.lower() or 'fair' in r.status.lower()
                    ax.text(j+.5,i+.53,'cNA' if conditional else 'NA',ha='center',va='center',fontsize=5.4,color='#9C6462' if conditional else MUTED)
        colorbar(fig,mesh,[.27,.205,.53,.01],'Seed-mean MSE / strong baseline (log2 colour; numbers retain full magnitude)',[-1,0,4,10,18],['≤0.5','1','16','1024','≥262k'])
        e=axis(fig,[.22,.07,.69,.07],'e','All-seed improvement counts: original versus strong baseline')
        e.spines[['top','right','left']].set_visible(False)
        for i,board in enumerate(BOARDS):
            for j,base in enumerate(['original','strong']):
                row=counts[(counts.board==board)&(counts.baseline==base)].iloc[0];pos=i*3+j
                e.bar(pos,row['count'],color='#B3C9CD' if base=='original' else GOOD,width=.7);e.text(pos,row['count']+.9,f"{row['count']}/{row.scored}",ha='center',fontsize=7,color=INK,fontweight='bold')
        e.set_xticks([0,1,3,4],['Original\n12 h','Strong\n12 h','Original\n30 min','Strong\n30 min'],fontsize=6.4);e.set_ylim(0,34);e.set_yticks([0,15,30]);e.set_ylabel('Conditions',fontsize=6.8)
        foot(fig,'All182 scored groups are retained. NA = native exclusion; cNA = fair-condition missing. Full seed values are supplementary.',.013)
        save(fig,2,'baseline_landscape','Strong-baseline performance landscape','The advantage count contracts under matched strong baselines across the complete frozen benchmark.',
             'a–d, All192 predefined model–dataset–board cells arranged by native task. Numbers are arithmetic computational-seed mean MSE ratios relative to the frozen strong baseline. Each task contains both independent budget boards, separated by a vertical line. All182 scored groups are shown; native NA and fair-condition cNA have no numerical score. Colours encode log2 ratios, clipped only for display; annotations retain the numerical magnitude. e, Existing all-three-seed improvement counts under original versus strong baselines:27/90 versus13/90 for12h, and27/92 versus12/92 for30min. Frozen model-specific seed-common test units are retained. Direct model-pair claims instead use the pair-common scope in Figure4. All original-baseline and individual-seed values are provided in supplementary tables.',5)

def classify(v):return 0 if (v>0).all() else 2 if (v<0).all() else 1
def fig3():
    x=gains();x['seed_class']=x.optimized_gains.map(classify);x['case']=x.dataset+' / '+x.model
    stats=old('figure_3_seed_classes.csv');pairs=x.pivot(index='case',columns='board',values='seed_class').dropna();assert len(pairs)==90
    transition=np.zeros((3,3),int)
    for row in pairs.itertuples():transition[int(row.best),int(row.budget)]+=1
    labels=['All improve','Mixed / zero','All worse'];palette=[GOOD,'#C4B394',BAD]
    x.drop(columns=['original_gains','optimized_gains','original_ratios','optimized_ratios']).to_csv(SOURCE/'fig3_complete_seed_states.csv',index=False)
    with style():
        fig=figure(225,'Budgets and computational seeds define different stability regimes')
        a=axis(fig,[.13,.73,.34,.15],'a','Seed agreement on each full budget board')
        for i,b in enumerate(BOARDS):
            left=0
            for cat,label,color in zip(range(3),labels,palette):
                row=stats[(stats.board==b)&(stats.category==label)].iloc[0];a.barh(i,row['count'],left=left,color=color,height=.53);a.text(left+row['count']/2,i,str(row['count']),ha='center',va='center',fontsize=7,color='white' if cat!=1 else INK);left+=row['count']
            a.text(left+.8,i,f'n={left}',fontsize=6.3,va='center',color=MUTED)
        a.set_yticks([0,1],['12 h','30 min']);a.set_xlim(0,108);a.set_ylim(1.7,-.7);a.set_xlabel('Scored model–dataset groups');fig.legend(handles=[Rectangle((0,0),1,1,color=c,label=l) for c,l in zip(palette,labels)],ncol=3,loc='lower center',bbox_to_anchor=(.52,.625),fontsize=6.5)
        b=axis(fig,[.65,.73,.29,.15],'b','The same90 conditions across budgets')
        mesh=matrix(b,transition,labels,labels,cmap=LinearSegmentedColormap.from_list('count',['#F2F5F5','#739E94']),norm=Normalize(0,max(transition.max(),1)),annotate=True,fmt=lambda v:str(int(v)),fontsize=10)
        for t in b.texts:
            if t.get_text().isdigit():t.set_color(INK)
        b.tick_params(labelsize=6.2);b.set_xlabel('30 min state',fontsize=7);b.set_ylabel('12 h state',fontsize=7)
        c=axis(fig,[.25,.14,.62,.43],'c','Every model: counts of datasets in each agreement state')
        cols=[b+' / '+str(i) for b in BOARDS for i in range(3)];tab=np.zeros((24,6),int)
        for i,m in enumerate(MODELS):
            for j,(b,cat) in enumerate((b,c) for b in BOARDS for c in range(3)):tab[i,j]=((x.model==m)&(x.board==b)&(x.seed_class==cat)).sum()
        matrix(c,tab,MODELS,cols,cmap=LinearSegmentedColormap.from_list('density',['#F4F6F6','#6D9B90']),norm=Normalize(0,5),annotate=True,fmt=lambda v:str(int(v)),fontsize=6.8);color_models(c,MODELS)
        for text in c.texts:
            if text.get_text().isdigit():text.set_color(INK)
        c.set_xticklabels(['Improve','Mixed','Worse']*2,rotation=0,fontsize=6.3);c.axvline(3,color=INK,lw=.8);c.text(.25,1.005,'12 h',transform=c.transAxes,ha='center',fontsize=7);c.text(.75,1.005,'30 min',transform=c.transAxes,ha='center',fontsize=7)
        foot(fig,'14 model–dataset conditions improve in every seed on at least one board; complete task-specific seed matrices retain all results.',.045)
        foot(fig,'Budgets use independently selected configurations. Seeds describe numerical variation, not biological replication.',.018)
        save(fig,3,'budget_seed_stability','Budget and computational-seed stability','Seed direction and budget-dependent advantage vary across the complete scored conditions.',
             'a, The original full-board agreement counts are retained:13/12/65 at12h with90 scored groups and12/10/70 at30min with92 groups. Categories are all seeds improve, mixed/zero, and all seeds worse. b, A descriptive cross-tabulation of the same90 dual-board conditions using these unchanged categories; two budget-only D045 groups are excluded from this paired display but remain in a,c and the source tables. c, Dataset counts in each category for every model and budget, including zeros. These are counts rather than rates across unequal native model applicability. Four task-specific supplementary matrices show every seed. The previously defined14-condition advantage subset is retained in source data. No independent-budget results are interpreted as continuous training trajectories or causal budget effects.',3)

def fig6():
    x=old('figure_6_direction_records.csv');primary=x[x.fraction==.05].copy();models=TASKS['A'][1];cols=[d+' / '+b for d in ['D029','D036','D045'] for b in BOARDS]
    primary['case']=primary.dataset+' / '+primary.board;means=primary.groupby(['model','case'])[['relative_mse','direction_gap_pp']].mean()
    selected=x[(x.model=='GPerturb')&(x.dataset=='D045')].copy();assert set(selected.conditions)=={672}
    with style():
        fig=figure(200,'Lower genetic expression error can coexist with incorrect response direction')
        a=axis(fig,[.17,.61,.35,.25],'a','Matched-condition expression error')
        ma=ratio_matrix(a,means.relative_mse.unstack(),models,cols,upper=7,fontsize=6.5);color_models(a,models);a.set_xticklabels([d.split(' / ')[0]+' '+BOARD_LABEL[d.split(' / ')[1]] for d in cols],rotation=90,fontsize=6)
        b=axis(fig,[.65,.61,.30,.25],'b','Observed direction gap')
        vals=means.direction_gap_pp.unstack().reindex(index=models,columns=cols);norm=TwoSlopeNorm(vmin=-30,vcenter=0,vmax=70)
        mb=matrix(b,vals,models,cols,cmap=GAP,norm=norm,annotate=True,fmt=lambda v:f'{v:.1f}',fontsize=6.2);b.set_yticklabels([]);b.set_xticklabels([d.split(' / ')[0]+' '+BOARD_LABEL[d.split(' / ')[1]] for d in cols],rotation=90,fontsize=6)
        colorbar(fig,ma,[.21,.49,.27,.012],'MSE / strong baseline',[-1,0,3,7],['≤0.5','1','8','≥128'])
        colorbar(fig,mb,[.66,.49,.27,.012],'Accuracy gap (percentage points)',[-30,0,35,70],['−30','0','35','70'])
        c=axis(fig,[.22,.14,.29,.23],'c','GPerturb: MSE improvement')
        d=axis(fig,[.66,.14,.28,.23],'d','Same predictions: direction differences')
        names=[]
        for i,(board,seed) in enumerate((b,s) for b in BOARDS for s in SEEDS):
            part=selected[(selected.board==board)&(selected.seed==seed)].set_index('fraction');gain=part.loc[.05,'mse_gain_pct'];names.append(BOARD_LABEL[board]+' / '+str(seed))
            c.barh(i,gain,color=COLORS['GPerturb'],height=.55);c.text(gain+.04,i,f'{gain:.2f}%',va='center',fontsize=6)
            five=part.loc[.05,'direction_gap_pp'];ten=part.loc[.1,'direction_gap_pp'];d.plot([five,ten],[i,i],color='#ABB8BD',lw=1)
            d.scatter(five,i,color=COLORS['GPerturb'],s=24,marker='o');d.scatter(ten,i,facecolor='white',edgecolor=COLORS['GPerturb'],s=24,marker='s')
        c.set(ylim=(5.7,-.7),xlim=(0,2.7));c.set_yticks(range(6),names,fontsize=6.2);c.set_xlabel('MSE improvement (%)')
        d.set(ylim=(5.7,-.7),xlim=(-1.55,.05));d.set_yticks([]);d.axvline(0,color=MUTED,lw=.6,ls='--');d.set_xlabel('Direction-accuracy gap (pp)')
        d.legend(handles=[Line2D([],[],marker='o',ls='',color=COLORS['GPerturb'],label='Top5%'),Line2D([],[],marker='s',ls='',mfc='white',color=COLORS['GPerturb'],label='Top10%')],loc='upper center',bbox_to_anchor=(.5,-.28),ncol=2,fontsize=6.5)
        foot(fig,'GPerturb uses672 matched conditions: its1.30–1.94% MSE improvement coexists with negative direction gaps.',.032)
        save(fig,6,'expression_direction','Expression error and observed-response direction','The paired genetic case separates numerical expression improvement from observed-change direction recovery.',
             'a,b, Every genetic model–dataset–budget group in the frozen top5% direction analysis. Heatmap values are arithmetic means of the same three computational seeds; numerical annotations show MSE ratios and direction-accuracy differences, respectively. The102 underlying summaries are all retained, including the unscored D04512h model cells. c,d, All six GPerturb D045 budget/seed instances on672 common conditions. MSE improves1.3036–1.9426%, while top5% direction gaps remain−0.6868 to−1.3278 percentage points and top10% gaps−0.3606 to−0.7383. Filled circles and open squares identify the unchanged gene-fraction sensitivity. These matched-condition MSE values are not replaced by the678-condition expression-main-table values. Gene selection, tie and zero-change rules remain frozen; these are descriptive observed-change endpoints, not independently validated DEG scores.',4)

def fig7():
    costs=old('figure_7_all_observed_costs.csv');front=old('figure_7_pareto_points.csv');best=costs[costs.board=='best']
    with style():
        fig=figure(245,'Measured resources shape the practical cost of model performance')
        for j,(field,title) in enumerate([('charged_training_s','Training + charged preparation'),('inference_s','Recorded inference')]):
            ax=axis(fig,[.20+j*.43,.56,.34,.33],chr(97+j),title)
            vals=best.pivot(index='model',columns='dataset',values=field).reindex(index=MODELS,columns=DATASETS)
            z=np.log10(vals);mesh=matrix(ax,z,MODELS,DATASETS,cmap=LinearSegmentedColormap.from_list('time',['#F2F5F5','#88AFAA','#3E6979']),norm=Normalize(-3,5),annotate=False)
            ax.set_xticklabels(DATASETS,rotation=90,fontsize=5.8)
            if j==0:color_models(ax,MODELS)
            else:ax.set_yticklabels([])
        colorbar(fig,mesh,[.28,.475,.58,.011],'Recorded seconds, log10 colour; full three-seed costs and both budgets are supplementary',[-3,-1,1,3,5],['0.001','0.1','10','1000','100000'])
        for i,dataset in enumerate(['D029','D048','D065','D055']):
            ax=axis(fig,[.12+i*.22,.19,.18,.18],chr(99+i),dataset)
            part=best[best.dataset==dataset]
            ax.set_xscale('log');ax.set_yscale('log');ax.axhline(1,color=MUTED,lw=.6,ls='--')
            for row in part.itertuples():ax.scatter(row.charged_training_s,row.ratio,s=20+15*row.peak_host_gib,marker='o' if row.hardware=='CPU' else 'D',color=COLORS[row.model],edgecolor='white',lw=.4,zorder=3)
            for hardware,group in front[(front.dataset==dataset)&(front.board=='best')&(front.phase=='charged_training_s')].groupby('hardware'):
                g=group.sort_values('cost');ax.step(g.cost,g.relative_mse,where='post',color='#6C848F',lw=.8,ls='-' if hardware=='CPU' else '--')
            ax.set_xlabel('Charged fit time (s)',fontsize=6);ax.tick_params(labelsize=5.7);ax.minorticks_off()
            if i==0:ax.set_ylabel('MSE / strong baseline',fontsize=6.3)
            else:ax.set_ylabel('')
        foot(fig,'12 h board · four native task examples · circles: CPU; diamonds: CPU + NPU; area: recorded parent RSS',.115)
        foot(fig,'Frontiers reuse the existing finite-run, within-dataset / board / hardware decisions; no cross-hardware frontier.',.083)
        foot(fig,'Both budgets and all546 fits are retained in the resource atlas. Parent RSS and device allocator peaks differ.',.045)
        save(fig,7,'computational_efficiency','Measured computational efficiency','Resource requirements and finite-run trade-offs must be read within native task and hardware boundaries.',
             'a,b, Training/preparation and inference heatmaps for every scored12h model–dataset group, with absent/native/fair-condition entries left grey. Values are the original means of the three fit records and timing retains native charge definitions; no new clock is invented. c–f, The same four task-specific examples used previously: D029,D048,D065,D055, covering all24 model identities and72 repeats. Points use existing seed means; area is parent-process RSS and shape is CPU or CPU+NPU allocation. Lines reuse only the already computed nondominated finite-run points within dataset, budget and hardware. These do not establish speed rankings across datasets or hypothetical intermediate configurations. The15-dataset atlas displays every seed, both budgets, actual host/device memory and all546 fits. Recorded device zeros remain zeros; missing fields remain missing. No energy or price values are imputed.',6)

def legacy_main(number):
    # Reuse the already appropriate rank-trajectory and donor-resolved geometry.
    sys.path.insert(0,str(V1));import common as legacy
    legacy.OUT=OUT;legacy.SOURCE=SOURCE;legacy.style_context=style;legacy.MODEL_COLORS=COLORS;legacy.TASK_COLORS=TASK_COLORS
    captions=json.loads((V1/'captions.json').read_text(encoding='utf-8'));entry=next(r for r in captions if r['number']==number)
    def exporter(fig,stem):
        fig.text(.5,.988,entry['title'],ha='center',va='top',fontsize=10.5,fontweight='bold',color=INK)
        save(fig,number,'dataset_reversals' if number==4 else 'donor_consistency',entry['title'],entry['result_cn'],entry['caption'],entry['panels'])
    legacy.export=exporter
    code=(V1/('figure_'+str(number)+'.py')).read_text(encoding='utf-8')
    if number==5:code=code.replace('["#4C859F","#F8F9FA","#B77D50"]','[GOOD,"#FAFAF8",BAD]')
    namespace={'__file__':str(V1/('figure_'+str(number)+'.py')),'__name__':'legacy_render','GOOD':GOOD,'BAD':BAD}
    exec(compile(code,namespace['__file__'],'exec'),namespace);namespace['main']()
    for p in V1.joinpath('source_data').glob('figure_'+str(number)+'*.csv'):read(p)

if __name__=='__main__':
    raise SystemExit('Use main_seven.py for current main figures, or extended_support.py for complete supporting matrices.')
