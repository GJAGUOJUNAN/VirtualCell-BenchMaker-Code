"""Framework, complete external evidence and biological fidelity from frozen tables."""
from common_v2 import *

def box(ax,rect,heading,body,color='#E8F0F6',fs=8):
    x,y,w,h=rect;ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.008,rounding_size=.012',facecolor=color,edgecolor='white',lw=.8))
    ax.text(x+w/2,y+h*.68,heading,ha='center',va='center',fontweight='bold',fontsize=fs,color=INK)
    ax.text(x+w/2,y+h*.28,body,ha='center',va='center',fontsize=fs-1,color=INK,linespacing=1.5)
def arrow(ax,x,y1,y2):ax.annotate('',xy=(x,y2),xytext=(x,y1),arrowprops=dict(arrowstyle='->',lw=.8,color=MUTED))

def fig1():
    coverage=old('figure_1_coverage.csv');coverage.to_csv(SOURCE/'fig1_frozen_coverage.csv',index=False)
    with style():
        fig=figure(225,'A staged benchmark links prediction, transfer and biological fidelity')
        ax=fig.add_axes([.045,.12,.58,.81]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
        stages=[(.91,'1  Benchmark scope','24 models · 15 datasets · 4 native task tracks'),(.79,'2  Task-matched preparation','Native inputs · matched queries · frozen gene axes'),(.67,'3  Frozen data partitions','Training → validation → held-out testing\nDonor / animal / experimental unit where available')]
        for y,h,b in stages:box(ax,(.02,y-.075,.94,.085),h,b,fs=8)
        for a,b in [(.83,.81),(.71,.69),(.59,.57)]:arrow(ax,.49,a,b)
        box(ax,(.02,.475,.445,.085),'12 h board','3 candidates; validation selection',color='#D9E7E3',fs=7.4)
        box(ax,(.515,.475,.445,.085),'30 min board','3 candidates; validation selection',color='#E5DDEB',fs=7.4)
        arrow(ax,.49,.465,.435)
        box(ax,(.02,.34,.94,.085),'4  Computational repeats','Selected configuration · 3 seeds per board',fs=8)
        arrow(ax,.49,.33,.30)
        box(ax,(.02,.20,.94,.09),'5  Frozen test evaluation','RNA MSE · matched strong baselines\nSeed agreement · training / inference · memory',fs=8)
        arrow(ax,.49,.19,.16)
        box(ax,(.02,.035,.445,.115),'External assessment','Model-specific external studies\nFour tracks; status-aware results\nFigure 8',color='#DFEAE7',fs=7.3)
        box(ax,(.515,.035,.445,.115),'Biological fidelity','Existing frozen predictions\nResponse genes and programs\nFigures 6 and 9',color='#F0E2DD',fs=7.3)
        ax.text(-.015,1.025,'a',fontweight='bold',fontsize=11,color=INK);ax.text(.06,1.025,'Frozen experimental workflow',fontweight='bold',fontsize=8.5,color=INK)
        b=fig.add_axes([.68,.64,.28,.28]);b.axis('off');b.text(-.13,1.02,'b',fontweight='bold',fontsize=11,color=INK)
        b.text(0,.94,'Native task coverage',fontweight='bold',fontsize=9,color=INK)
        for i,(t,(name,models)) in enumerate(TASKS.items()):
            box(b,(.01,.69-i*.20,.96,.15),name,f'{len(models)} models · '+{'A':'3','B':'5','C':'5','D':'2'}[t]+' datasets',color={'A':'#DDEAE7','B':'#E2E8F1','C':'#EAE3EE','D':'#F0E5D6'}[t],fs=7.5)
        c=fig.add_axes([.69,.39,.26,.20]);c.axis('off');c.text(-.15,1.04,'c',fontweight='bold',fontsize=11,color=INK)
        c.text(0,.95,'Frozen benchmark coverage',fontweight='bold',fontsize=8.2,color=INK)
        for y,num,label in [(.70,'96','model–dataset definitions'),(.43,'92','native-applicable definitions'),(.16,'546 / 552','scored repeat outputs')]:
            c.text(0,y,num,fontsize=16,fontweight='bold',color=GOOD);c.text(0,y-.115,label,fontsize=6.8,color=MUTED)
        d=fig.add_axes([.69,.12,.26,.20]);d.axis('off');d.text(-.15,1.06,'d',fontweight='bold',fontsize=11,color=INK)
        d.text(0,.96,'Three evidence levels',fontweight='bold',fontsize=8.5,color=INK)
        for y,label,detail in [(.70,'Core comparison','546 scored repeats'),(.43,'External assessment','135 primary + 12 exploratory fits'),(.16,'Biological response','348 predictions · 116 comparisons')]:
            d.text(0,y,label,fontsize=7.2,fontweight='bold',color=INK);d.text(0,y-.13,detail,fontsize=6.6,color=MUTED)
        foot(fig,'4 native exclusions and 6 fair-condition NA remain distinct. Computational seeds are not biological replicates.',.065)
        foot(fig,'All follow-up panels use existing frozen outputs. The final fairness audit remains pending.',.032)
        save(fig,1,'study_framework','Study framework','A frozen task-matched design connects comparison, transfer and biological-response evidence.',
             'a, Full staged workflow. The12h and30min boards independently select among three configurations on validation data, followed by three selected-configuration computational seeds. Input partitions retain available donor/animal/experimental-unit identities; pooled panels retain their documented hierarchy. b, Native model/task coverage. c,96 predefined combinations,92 applicable and546 of552 planned repeat scores. Four native exclusions and six user-designated D045 fair-condition NA remain separate. d, The three evidence modules: original benchmark, model-matched external assessments and biological-response rescoring of existing predictions. External primary acceptance denotes completion of the fixed task/input criteria, not predictive advantage. No new training or biological experiment is performed.',4)

def external_data():
    x=read('figures/external_validation_integrated_20261204/source_data/EXT01_frozen_seed_ratios.csv')
    c=read('external_validation/native_completion_20261204/results/all24_model_coverage.csv')
    assert x.model.nunique()==23 and len(c)==24 and c.accepted_for_primary_external_summary.sum()==22
    return x,c

def fig8():
    data,coverage=external_data();studies=['Jerber','TCDD','Fergusson','Atlas','Cellarity','Tcf4']
    med=data.groupby(['model','study']).ratio.median().unstack().reindex(index=MODELS,columns=studies)
    data.to_csv(SOURCE/'fig8_all_frozen_seed_ratios.csv',index=False);coverage.to_csv(SOURCE/'fig8_status.csv',index=False)
    with style():
        fig=figure(245,'External evidence is task-specific and differs in assessment status')
        a=axis(fig,[.10,.74,.84,.18],'a','Study units and the supported transfer regime');a.axis('off')
        entries=[('Jerber','12 donors / 3 pools','New donor; observed stage'),('TCDD','15 treated + 3 vehicle mice','Dose-matched response / generation'),('Fergusson','6 paired human donors','Paired response; rotating folds'),('Atlas','8 test mice / one Flexpool','Genetic response; known targets'),('Cellarity','8 plates / 4 cell lines','Known drugs; new cell-line context'),('Tcf4','All9 deposited libraries','Exploratory; source QC unresolved')]
        for i,(s,n,t) in enumerate(entries):
            y=.91-i*.155;a.text(0,y,s,fontsize=7.5,fontweight='bold',color=INK);a.text(.23,y,n,fontsize=7,color=MUTED);a.text(.60,y,t,fontsize=6.7,color=INK)
        b=axis(fig,[.23,.245,.69,.405],'b','All four tracks: model × external study')
        mesh=ratio_matrix(b,med,MODELS,studies,annotate=True,upper=5,fontsize=6.6);color_models(b,MODELS)
        b.set_xticklabels(['Jerber','TCDD†‡','Fergusson*','Atlas','Cellarity','Tcf4§'],rotation=0,fontsize=6.7)
        start=0
        for task,(name,models) in TASKS.items():
            stop=start+len(models);b.axhline(stop,color='white',lw=2)
            b.text(-.235,(start+stop)/2,name,transform=b.get_yaxis_transform(),rotation=90,va='center',ha='center',fontsize=6.4,fontweight='bold',color=TASK_COLORS[task]);start=stop
        i=MODELS.index('CellOracle');b.add_patch(Rectangle((5,i),1,1,facecolor='none',edgecolor='#8B674C',hatch='////',lw=.8))
        i=MODELS.index('RegVelo');b.add_patch(Rectangle((0,i),6,1,facecolor='#DDE2E5',edgecolor='white',lw=.6));b.text(3,i+.5,'INPUT GAP — genuine S/U not verified',ha='center',va='center',fontsize=6.2,color=MUTED)
        for (model,study),g in data.groupby(['model','study']):
            if study!='Tcf4' and len(g)==3 and (g.ratio<.99).all():b.add_patch(Rectangle((studies.index(study),MODELS.index(model)),1,1,facecolor='none',edgecolor=GOOD,lw=1.3))
        colorbar(fig,mesh,[.30,.188,.56,.012],'Median seed MSE ratio; numeric annotations retain values outside0.5–32',[-1,0,1,3,5],['≤0.5','1','2','8','≥32'])
        c=axis(fig,[.12,.072,.78,.065],'c','Completed assessment is distinct from predictive advantage')
        for y,(task,(name,models)) in enumerate(TASKS.items()):
            block=coverage[coverage.model.isin(models)];accepted=int(block.accepted_for_primary_external_summary.sum());explore=int((block.model=='CellOracle').sum());gap=len(block)-accepted-explore
            left=0
            for val,color in [(accepted,'#91B9AE'),(explore,'#DABD93'),(gap,'#BBC4C9')]:c.barh(y,val,left=left,color=color,height=.67);left+=val
            c.text(left+.15,y,f'{accepted} primary / {len(block)}',va='center',fontsize=6.5,color=INK)
        c.set_yticks(range(4),['Genetic','Chemical / stimulus','Dynamics','Regulatory'],fontsize=6.2);c.set(xlim=(0,11),ylim=(3.6,-.7));c.set_xticks([]);c.spines[:].set_visible(False)
        foot(fig,'22 primary-summary models /135 fits · CellOracle:12 exploratory fits · RegVelo:0 fits; input unresolved',.028)
        foot(fig,'† scVIDR development exposure  ‡ Seen-condition generators  * Earlier CMonge reference  § Exploratory only',.012)
        save(fig,8,'external_evidence','External validation across all four tracks','External coverage is broad while task, biological-unit strength and completion status remain distinct.',
             'a, Study-specific experimental units and transfer regimes. b, Every available model–study case, grouped by the original four native tracks. Each coloured cell is the median of the same three frozen computational-seed MSE ratios; exact values, including values outside the colour range, are printed. Blank grey cells denote no assessed model–study pairing, not prediction failure. Outlines identify all-seed improvement>1% under the existing numerical rule. CellOracle is hatched exploratory and is excluded from primary acceptance and advantage counts. RegVelo is an unresolved genuine-spliced/unspliced input gap. The full72 seed estimates include earlier CMonge context and12 exploratory CellOracle fits; neither is silently added to the135 primary fits. c, Primary acceptance by native track. There are22 accepted models, one exploratory model and one unrun model. Acceptance is not universal biological validation. TCDD was used in scVIDR development; D-SPIN/scDiffusion support seen-condition generation; earlier CMonge outcomes were known before CRISP fitting. MAP remains unconverged under its fixed CPU budget. No cross-study absolute-MSE ranking is made.',3)

def biology_decisions(fraction=.05):
    d=bio('endpoint_decisions.csv');d=d[d.fraction==fraction].copy();assert len(d)==116
    d['case']=d.dataset+' / '+d.board;return d

def endpoint_tiles(ax,data,cols,models):
    cmap=ListedColormap([BAD,GOOD,MISSING]);keys=['overall_mse_better_all_seeds','recall_decision','direction_decision','response_mse_decision']
    lookup=data.set_index(['model','case']);ax.set(xlim=(0,len(cols)),ylim=(len(models),0))
    for i,m in enumerate(models):
        for j,col in enumerate(cols):
            if (m,col) not in lookup.index:ax.add_patch(Rectangle((j,i),1,1,facecolor=MISSING,edgecolor='white',lw=.4));continue
            row=lookup.loc[m,col]
            for k,key in enumerate(keys):
                passed=bool(row[key]) if k==0 else row[key]=='PASS';x=j+(k%2)*.5;y=i+(k//2)*.5
                ax.add_patch(Rectangle((x,y),.5,.5,facecolor=GOOD if passed else '#D9B2AB',edgecolor='white',lw=.3))
            ax.add_patch(Rectangle((j,i),1,1,facecolor='none',edgecolor='white',lw=.75))
    ax.set_xticks(np.arange(len(cols))+.5,[c.split(' / ')[0]+' '+BOARD_LABEL[c.split(' / ')[1]] for c in cols],rotation=90,fontsize=5.7)
    ax.set_yticks(np.arange(len(models))+.5,models,fontsize=6.3);color_models(ax,models);ax.tick_params(length=0);ax.spines[:].set_visible(False)

def fig9():
    d=biology_decisions();models=[m for m in MODELS if m in set(d.model)];cols=[s+' / '+b for s in BIO_DATASETS for b in BOARDS]
    joint=d.gene_joint_decision.eq('PASS');mse=d.overall_mse_better_all_seeds
    assert (len(d),int(mse.sum()),int(joint.sum()),int((mse&joint).sum()))==(116,24,16,6)
    repeat=bio('repeat_summary.csv');repeat=repeat[repeat.fraction==.05].copy();repeat['case']=repeat.dataset+' / '+repeat.board
    repeat['program_ratio']=repeat.model_program_mse/repeat.baseline_program_mse
    program=repeat.groupby(['model','case']).program_ratio.mean().unstack().reindex(index=models,columns=cols)
    coverage=bio('pathway_coverage.csv');n=coverage.groupby(['dataset','board']).eligible.sum().unstack().reindex(BIO_DATASETS)
    d.to_csv(SOURCE/'fig9_all116_frozen_decisions.csv',index=False);repeat.to_csv(SOURCE/'fig9_all348_repeat_metrics.csv',index=False)
    with style():
        fig=figure(245,'Expression accuracy and biological-response fidelity are distinct')
        a=axis(fig,[.16,.74,.31,.16],'a','All116 comparisons: two different outcomes')
        counts=np.array([[int((mse&joint).sum()),int((mse&~joint).sum())],[int((~mse&joint).sum()),int((~mse&~joint).sum())]])
        matrix(a,counts,['MSE improves','MSE advantage\nnot established'],['Joint response\nimproves','Joint response\nnot established'],cmap=LinearSegmentedColormap.from_list('counts',['#EEF3F4','#86AEA4']),norm=Normalize(0,82),annotate=True,fmt=lambda v:str(int(v)),fontsize=14)
        for text in a.texts:
            if text.get_text() in ['6','18','10','82']:text.set_color(INK)
        a.tick_params(labelsize=6.3);a.text(.5,-.35,'24 MSE wins · 16 joint-response wins · 6 overlap',transform=a.transAxes,ha='center',fontsize=6.5,color=MUTED)
        b=axis(fig,[.64,.745,.30,.15],'b','What each endpoint-matrix cell means');b.axis('off')
        colors=[GOOD,'#D9B2AB'];labels=['All3 seeds improve','Criterion not established']
        for k,label in enumerate(['Overall MSE','Response recall','Direction','Response amplitude']):
            x=(k%2)*.5;y=.57-(k//2)*.45;b.add_patch(Rectangle((x,y),.45,.36,facecolor='#DCEAE5',edgecolor='white'));b.text(x+.225,y+.18,label,ha='center',va='center',fontsize=6.3,fontweight='bold',color=INK)
        for i,(color,label) in enumerate(zip(colors,labels)):b.text(0,-.16-i*.16,'■ '+label,color=color,fontsize=6.4)
        c=axis(fig,[.20,.38,.74,.27],'c','Complete endpoint map: every model–dataset–budget combination')
        endpoint_tiles(c,d,cols,models)
        e=axis(fig,[.20,.105,.74,.18],'d','Eligible functional programs: model / baseline change-score MSE')
        mesh=ratio_matrix(e,program,models,cols,annotate=False,upper=5);e.set_xticklabels([s.split(' / ')[0]+' '+BOARD_LABEL[s.split(' / ')[1]] for s in cols],rotation=90,fontsize=5.7);e.set_yticklabels(models,fontsize=6.2);color_models(e,models)
        for j,col in enumerate(cols):
            dataset,board=col.split(' / ');num=int(n.loc[dataset,board]);e.text(j+.5,-.5,str(num),ha='center',va='center',fontsize=5.8,color=MUTED)
        colorbar(fig,mesh,[.31,.043,.54,.011],'Seed-mean program error ratio; grey = unscorable / no eligible program',[-1,0,1,3,5],['≤0.5','1','2','8','≥32'])
        foot(fig,'Program counts above d follow the original ≥10 genes and ≥10% coverage rule; D015 orthologue mapping is unavailable.',.013)
        save(fig,9,'biological_fidelity','Expression accuracy and biological fidelity','Improved overall MSE neither guarantees nor fully captures gene-response and program recovery.',
             'a, Complete frozen116-comparison contingency:24 combinations improve overall MSE in all three seeds;16 pass all three primary gene-response endpoints; six satisfy both. The remaining cells are18 MSE-only,10 joint-response-only and82 neither. These are descriptive counts, not new statistical tests. b, Cell-key for c: top-left overall MSE, top-right response-gene recall, bottom-left direction and bottom-right response-amplitude error. c, Every available model–dataset–budget case, including all negative results, using the unchanged all-three-seed decision for the top5% observed-response gene set. Missing model/dataset pairings are grey. d, Arithmetic computational-seed mean program change-score MSE ratios on eligible programs; counts above columns show original program coverage. Undefined or unscorable values remain grey. The D015 mouse panel lacks independently documented orthologue mapping; zero eligible programs are not failures. Program evaluation follows frozen gene axes, minimum10 genes and10% full-set coverage. All348 prediction instances, eight datasets,15 models and116 comparisons retain their original equal-condition aggregation. These descriptive observed RNA-response endpoints do not establish independently replicated DEG significance or clinical function. The10% sensitivity and per-program results are supplementary.',4)

if __name__=='__main__':
    raise SystemExit('Use main_seven.py for current main figures, or extended_support.py for complete supporting matrices.')
