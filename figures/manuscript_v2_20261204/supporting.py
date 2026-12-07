"""Complete unfiltered seed/resource/sensitivity support; frozen decisions only."""
import gzip,sys,importlib
from common_v2 import *
from main_comparisons import gains
from main_priority import endpoint_tiles,biology_decisions

def baseline_support():
    x=gains()
    with style():
        fig=figure(245,'Original and strong baseline references across every native task')
        specs=[(.76,.15),(.49,.18),(.27,.14),(.075,.12)]
        for i,(task,(name,models)) in enumerate(TASKS.items()):
            datasets=[d for d in DATASETS if d in set(x.loc[x.track==task,'dataset'])];cols=[b+' / '+d for b in BOARDS for d in datasets]
            for j,kind in enumerate(['original','optimized']):
                ax=axis(fig,[.17+j*.47,specs[i][0],.34,specs[i][1]],chr(97+2*i+j),name+' / '+('original' if j==0 else 'strong'))
                sub=x[x.track==task].assign(col=lambda z:z.board+' / '+z.dataset);tab=sub.pivot(index='model',columns='col',values=kind+'_ratio')
                mesh=ratio_matrix(ax,tab,models,cols,upper=18,fontsize=5.8);color_models(ax,models);ax.set_xticklabels([c.split(' / ')[1] for c in cols],rotation=90,fontsize=5.4);ax.axvline(len(datasets),color=INK,lw=.7)
        foot(fig,'Columns within each panel:12 h, then30 min. All ratios use their original frozen baseline and test scope.',.026)
        save(fig,1,'both_baselines','Both baseline references','The original and optimized reference results are both retained for every scored group.',
             'Eight task/reference matrices display all182 scored model–dataset–budget groups under their frozen original and optimized baselines. Numeric annotations are arithmetic three-seed mean ratios. Column halves are12h and30min. Empty cells retain native applicability and fair-condition missingness; the complete192-cell status inventory and all546 individual ratios are source data. No model or dataset is selected by observed performance.',8,False)

def direction_support():
    x=old('figure_6_direction_records.csv');x=x[x.fraction==.1].copy();x['case']=x.dataset+' / '+x.board;cols=[d+' / '+b for d in ['D029','D036','D045'] for b in BOARDS];models=TASKS['A'][1]
    means=x.groupby(['model','case'])[['relative_mse','direction_gap_pp']].mean()
    with style():
        fig=figure(140,'Top10% observed-change sensitivity: complete genetic results')
        for j,field in enumerate(['relative_mse','direction_gap_pp']):
            ax=axis(fig,[.17+j*.47,.31,.34,.48],chr(97+j),'Expression error' if j==0 else 'Direction-accuracy difference')
            if j==0:mesh=ratio_matrix(ax,means[field].unstack(),models,cols,upper=7,fontsize=6)
            else:mesh=matrix(ax,means[field].unstack().reindex(index=models,columns=cols),models,cols,cmap=GAP,norm=TwoSlopeNorm(vmin=-30,vcenter=0,vmax=70),annotate=True,fmt=lambda v:f'{v:.1f}',fontsize=6)
            color_models(ax,models);ax.set_xticklabels([d.split(' / ')[0]+' '+BOARD_LABEL[d.split(' / ')[1]] for d in cols],rotation=90,fontsize=5.8)
        foot(fig,'All102 top10% summaries retain the direction analysis’s matched conditions, gene selection and zero rules.',.045)
        save(fig,2,'direction_top10','Direction sensitivity','The top10% analysis retains the same qualitative paired-endpoint distinction.',
             'All102 top10% frozen genetic model–budget–seed summaries are represented by model–dataset–budget arithmetic seed means. The complete204-row file also preserves top5%. MSE and direction use this analysis’s common condition scope, including672 GPerturb D045 conditions, rather than the expression-main-table scope. Missing cells are unscored; no test or gene-selection rule changes.',2,False)

def memory_support():
    sys.path.insert(0,str(V1));import common as legacy
    legacy.OUT=OUT;legacy.SOURCE=SOURCE;legacy.style_context=style;legacy.MODEL_COLORS=COLORS;legacy.TASK_COLORS=TASK_COLORS
    def exporter(fig,stem):
        fig.text(.5,.995,'Measured memory and record coverage',ha='center',va='top',fontsize=10.5,fontweight='bold',color=INK)
        save(fig,3,'memory_records','Measured memory and record coverage','All546 repeat-level records and missing device fields remain visible.',
            'a,b, Every recorded repeat-level parent RSS and NPU allocated-tensor peak, with original budget lanes and model colours. Host RSS is available for546 repeats and NPU fields for414, including recorded zeros. Missing fields do not receive values. c, Original field coverage. Parent RSS and allocated tensor peaks are distinct from whole-machine and total device memory. Raw CPU process time,8-core leases and NPU assignments remain source data.',3,False)
    legacy.export=exporter;module=importlib.import_module('supplementary');module.memory_records()
    old('figure_S3_recorded_resources.csv')

def resource_rows():
    path=REPO/'figures/source_data/recorded_compute_metadata.json.gz'
    log=OUT/'inputs_used.json';items=json.loads(log.read_text(encoding='utf-8'));items[path.relative_to(REPO).as_posix()]=sha(path);log.write_text(json.dumps(items,indent=2),encoding='utf-8')
    with gzip.open(path,'rt',encoding='utf-8') as stream:records=json.load(stream)['records']
    rows=[];base=gains()
    ratios={(r.board,r.dataset,r.model,seed):value for r in base.itertuples() for seed,value in zip(SEEDS,r.optimized_ratios)}
    for r in records:
        f=r['fit'];charge=f.get('cold_encoding_charge_seconds',f.get('frozen_feature_preparation_charged_seconds',0)) or 0
        included=bool(f.get('frozen_preparation_charge')) and r['model']=='MAP'
        rows.append(dict(dataset=r['dataset'],model=r['model'],board=r['board'],seed=r['seed'],ratio=ratios[r['board'],r['dataset'],r['model'],r['seed']],charged_fit=f['training_seconds']+(0 if included else charge),inference=f['inference_seconds'],host_gib=f['peak_rss_kib']/1024**2,npu_gib=f.get('peak_npu_allocated_bytes')/1024**3 if f.get('peak_npu_allocated_bytes') is not None else np.nan,cpu_cores=len(r['cpu_resource_lease']['cores']),npu_assigned=f.get('card') is not None))
    x=pd.DataFrame(rows);assert len(x)==546;x.to_csv(SOURCE/'all546_resource_and_performance_records.csv',index=False);return x

def resource_atlas(only=None):
    x=resource_rows()
    for index,dataset in enumerate(DATASETS,4):
        if only is not None and dataset!=only:continue
        part=x[x.dataset==dataset].copy();models=[m for m in MODELS if m in set(part.model)]
        with style():
            fig=figure(210,dataset+' | Complete seed-level performance and resource records')
            fields=[('ratio','RNA error ratio'),('charged_fit','Charged fit time (s)'),('inference','Inference time (s)'),('host_gib','Parent RSS (GiB)'),('npu_gib','NPU allocated tensors (GiB)')]
            for j,(field,title) in enumerate(fields):
                ax=axis(fig,[.20+(j%2)*.45,.70-(j//2)*.29,.31,.17],chr(97+j),title)
                for i,m in enumerate(models):
                    for b,board in enumerate(BOARDS):
                        sub=part[(part.model==m)&(part.board==board)].sort_values('seed');v=sub[field].dropna().to_numpy();y=i+(b-.5)*.26
                        if len(v):
                            ax.hlines(y,min(v),max(v),color=COLORS[m],lw=.65,alpha=.6)
                            ax.scatter(v,y+np.linspace(-.045,.045,len(v)),s=17,marker='o' if b==0 else '^',facecolor=COLORS[m] if b==0 else 'white',edgecolor=COLORS[m],lw=.65,zorder=3)
                finite=part[field].dropna().to_numpy()
                if field=='ratio':
                    ax.set_xscale('log');ax.axvline(1,color=MUTED,lw=.7,ls='--');ax.set_xlim(min(.7,min(finite)/1.15),max(1.3,max(finite)*1.2))
                elif len(finite):
                    positive=finite[finite>0];threshold=max(positive.min()/2,.000001) if len(positive) else .01
                    if np.all(finite>0):
                        ax.set_xscale('log');ax.set_xlim(min(finite)/1.3,max(finite)*1.5)
                    else:
                        ax.set_xscale('symlog',linthresh=threshold);ax.set_xlim(-threshold*.06,max(finite)*1.5 if max(finite)>0 else threshold*1.5)
                    if len(positive):
                        exponents=np.arange(np.floor(np.log10(positive.min())),np.ceil(np.log10(positive.max()))+1)
                        chosen=exponents[::max(1,int(np.ceil(len(exponents)/4)))];ticks=[10.**v for v in chosen]
                        if np.any(finite==0):ticks=[0]+[v for v in ticks if v>=threshold]
                        ax.set_xticks(ticks)
                    else:ax.set_xticks([0])
                else:ax.text(.5,.5,'No recorded field',ha='center',transform=ax.transAxes,fontsize=7,color=MUTED)
                ax.set(yticks=range(len(models)),yticklabels=models,ylim=(len(models)-.35,-.65));color_models(ax,models);ax.minorticks_off();ax.tick_params(axis='x',labelsize=5.7)
            f=fig.add_axes([.65,.10,.31,.18]);f.axis('off');f.text(-.10,1.10,'f',fontweight='bold',fontsize=11,color=INK)
            for y,text in [(.94,'Recorded scope'),(.72,f'{len(part)} scored repeat records'),(.50,'Filled circle:12 h; open triangle:30 min'),(.29,'Ranges: seed extrema; every seed plotted'),(.08,'Missing fields blank; recorded zeros retained')]:f.text(0,y,text,fontsize=7 if y==.94 else 6.3,color=INK if y==.94 else MUTED,fontweight='bold' if y==.94 else 'normal')
            foot(fig,'Resource axes use log scales; signed-log where a recorded zero is present. Units remain native to each panel.',.025)
            save(fig,index,'resources_'+dataset,'Resource atlas: '+dataset,'Every available seed retains its actual measured resource and prediction value.',
                 f'All{len(part)} completed repeat records for{dataset}; no outcome filtering. a, Native RNA MSE/strong baseline. b, Original final-fit training/preparation charge, preserving MAP already-included preparation and CRISP encoding charges. c, Native inference interval. d, Parent-process peak RSS. e, Recorded NPU allocated-tensor peak. Every seed is a point, connected ranges show computational extrema, not confidence intervals; budget marker and fill differ. Missing fields are not zeros. Resource axes use signed-log display to retain actual recorded zeros; no cost is imputed, normalized across hardware or recomputed. The546-row source includes8-core leases and optional NPU assignment. Complete measured-efficiency summary and existing finite-run frontier decisions are in S38 and S19.',6,False)


def frontier_support():
    f=old('figure_7_pareto_points.csv');cost=old('figure_7_all_observed_costs.csv')
    with style():
        fig=figure(220,'Existing finite-run frontier membership across all comparable conditions')
        for j,board in enumerate(BOARDS):
            ax=axis(fig,[.20+j*.43,.22,.34,.64],chr(97+j),BOARD_LABEL[board])
            vals=pd.DataFrame(np.nan,index=MODELS,columns=DATASETS)
            for row in cost[(cost.board==board)&cost.common_workload].itertuples():vals.loc[row.model,row.dataset]=len(f[(f.board==board)&(f.dataset==row.dataset)&(f.model==row.model)])
            matrix(ax,vals,MODELS,DATASETS,cmap=ListedColormap(['#FAFAF8','#ADC9BF',GOOD]),norm=Normalize(0,2),annotate=True,fmt=lambda v:str(int(v)),fontsize=5.2,missing='');color_models(ax,MODELS);ax.set_xticklabels(DATASETS,rotation=90,fontsize=5.8)
            for text in ax.texts:
                if text.get_text().isdigit():text.set_color(INK)
        foot(fig,'0 = neither phase; 1 = one phase; 2 = both charged-fit and inference frontiers. Grey = no common comparison.',.09)
        foot(fig,'The188 existing frontier memberships retain their original dataset / board / hardware and common-workload scope.',.045)
        save(fig,19,'frontier_membership','Complete existing frontier membership','The full finite-run frontier decisions remain accessible without repeating60 scatter panels.',
             'Every existing nondominated-point membership is retained from the frozen188-row frontier table. Cells count charged-training and inference memberships for the model’s assigned hardware, giving0,1 or2. Grey cells lack the required common workload or applicability; D036 and D045 do not acquire artificial frontiers. CPU and CPU+NPU decisions remain separate in the source table. No frontier is recomputed, extrapolated or interpreted across hardware.',2,False)

def seed_support(only=None):
    x=gains()
    for number,(task,(name,models)) in enumerate(TASKS.items(),20):
        if only is not None and task!=only:continue
        datasets=[d for d in DATASETS if d in set(x.loc[x.track==task,'dataset'])];pairs=[(m,d) for m in models for d in datasets];labels=[m+' / '+d for m,d in pairs];cols=[b+' / '+str(s) for b in BOARDS for s in SEEDS]
        vals=pd.DataFrame(np.nan,index=labels,columns=cols)
        for r in x[x.track==task].itertuples():
            for seed,value in zip(SEEDS,r.optimized_ratios):vals.loc[r.model+' / '+r.dataset,r.board+' / '+str(seed)]=value
        vals.to_csv(SOURCE/f'subfig{number}_all_seed_values.csv')
        with style():
            fig=figure(245 if len(labels)>30 else 200,'Complete computational seeds | '+name)
            ax=axis(fig,[.28,.16,.62,.70],'a','Every predefined model–dataset condition')
            mesh=ratio_matrix(ax,vals,labels,cols,upper=18,fontsize=5.8);ax.set_yticklabels(labels,fontsize=5.7)
            for text,(m,d) in zip(ax.get_yticklabels(),pairs):text.set_color(COLORS[m])
            ax.set_xticklabels([str(s) for s in SEEDS]*2,fontsize=6.7);ax.axvline(3,color=INK,lw=1);ax.text(.25,1.005,'12 h',transform=ax.transAxes,ha='center',fontsize=8);ax.text(.75,1.005,'30 min',transform=ax.transAxes,ha='center',fontsize=8)
            for i,(m,d) in enumerate(pairs):
                for j,col in enumerate(cols):
                    if pd.isna(vals.iloc[i,j]):ax.text(j+.5,i+.53,'cNA' if d=='D045' and col.startswith('best') else 'NA',ha='center',va='center',fontsize=5.3,color=MUTED)
            colorbar(fig,mesh,[.35,.075,.48,.012],'MSE / strong baseline; all individual seeds',[-1,0,4,10,18],['≤0.5','1','16','1024','≥262k'])
            foot(fig,'Original seed-common test units and native applicability are preserved. No high-performing subset is selected.',.022)
            save(fig,number,'all_seeds_'+task,'All seed results: '+name,'The complete seed-by-condition view preserves both positive and negative results.',
                 'All predefined model–dataset rows in this native task, with three seeds per independent budget board. Ratios are reconstructed from the original stored per-seed strong-baseline gains solely for display, exactly as in prior figures. Native NA and D04512h fair-condition cNA remain distinct. No score is imputed and no condition is removed by observed outcome. Across the four task pages there are546 scored seed values.',1,False)

def biological_support(only=None):
    d=biology_decisions(.1);models=[m for m in MODELS if m in set(d.model)];cols=[s+' / '+b for s in BIO_DATASETS for b in BOARDS]
    if only!=33:
        with style():
            fig=figure(210,'Top10% response-gene sensitivity across all116 comparisons')
            ax=axis(fig,[.20,.27,.74,.56],'a','Frozen all-seed endpoint decisions');endpoint_tiles(ax,d,cols,models)
            foot(fig,'Quadrants: overall MSE / response recall / direction / amplitude, as defined in Supplementary Figure S40. All116 cases remain.',.12)
            foot(fig,'The10% response-gene sensitivity retains the same condition weights, tie handling and strict all-seed decisions.',.075)
            save(fig,32,'biology_top10','Response-gene sensitivity','The unchanged top10% endpoint evaluation is retained for the full experiment.',
                 'Every top10% model–dataset–budget decision, with the same four-quadrant cell convention as Supplementary Figure S40. Green denotes all three seeds improving, rose criterion not established and grey no model–dataset assessment. No threshold, condition weighting, zero rule or gene-rank tie rule changes. This profile-based response analysis is distinct from the earlier genetic direction-only summary.',1,False)
    if only==32:return
    coverage=bio('pathway_coverage.csv');program=bio('pathway_model_scores.csv');paths=sorted(coverage.pathway.unique());ids={p:f'P{i+1:02d}' for i,p in enumerate(paths)}
    pd.DataFrame([dict(id=v,pathway=k) for k,v in ids.items()]).to_csv(SOURCE/'pathway_id_mapping.csv',index=False)
    coverage['case']=coverage.dataset+' / '+coverage.board
    mat=coverage.pivot(index='case',columns='pathway',values='eligible').reindex(index=cols,columns=paths).astype(float)
    mat.loc[[s for s in cols if s.startswith('D015')],:]=np.nan
    program['case']=program.model+' / '+program.board;program['program_id']=program.dataset+' / '+program.pathway.map(ids);program['ratio']=program.model_program_mse/program.baseline_program_mse
    rowlabels=[m+' / '+b for m in models for b in BOARDS];collabels=sorted(program.program_id.unique());ratios=program.groupby(['case','program_id']).ratio.mean().unstack().reindex(index=rowlabels,columns=collabels)
    with style():
        fig=figure(245,'Program eligibility and complete measured-program recovery')
        a=axis(fig,[.20,.69,.74,.18],'a','All50 Hallmark sets: source-backed eligibility')
        matrix(a,mat,cols,[ids[p] for p in paths],cmap=ListedColormap(['#E5CFCA',GOOD]),norm=Normalize(0,1),annotate=False);a.set_xticklabels([ids[p] if i%5==0 else '' for i,p in enumerate(paths)],rotation=0,fontsize=5.5);a.set_yticklabels([s.split(' / ')[0]+' '+BOARD_LABEL[s.split(' / ')[1]] for s in cols],fontsize=5.5)
        b=axis(fig,[.26,.16,.68,.41],'b','Every eligible program, model and budget')
        mesh=ratio_matrix(b,ratios,rowlabels,collabels,upper=6,fontsize=5.2);b.set_yticklabels([s.split(' / ')[0]+' '+BOARD_LABEL[s.split(' / ')[1]] for s in rowlabels],fontsize=5.2);b.set_xticklabels(collabels,rotation=90,fontsize=5.2)
        colorbar(fig,mesh,[.34,.07,.50,.011],'Seed-mean program-change MSE / strong baseline',[-1,0,2,4,6],['≤0.5','1','4','16','≥64'])
        foot(fig,'P01–P50 map to full Hallmark names in source_data/pathway_id_mapping.csv. Source804 per-seed records are retained.',.02)
        save(fig,33,'program_detail','Complete functional-program evidence','Eligibility limits and every measured-program outcome remain visible together.',
             'a, The original eligibility matrix for all50 fixed Hallmark sets on every dataset/board: at least10 measured genes and10% full-set coverage. The D015 mouse panel is unscorable because source-backed human-orthologue mapping is unavailable. b, Every eligible dataset/program/model/budget cell, shown as the arithmetic mean of its three existing seed ratios. All804 per-seed program-score rows remain source data. P identifiers are display-only aliases with a full-name mapping; no program is selected by prediction outcome. Missing, ineligible and unscorable entries are not assigned a failure score.',2,False)

def change_agreement():
    x=bio('repeat_summary.csv');x=x[x.fraction==.05].copy();x['case']=x.dataset+' / '+x.board
    models=[m for m in MODELS if m in set(x.model)];cases=[d+' / '+b for d in BIO_DATASETS for b in BOARDS]
    cols=[case+' / '+str(seed) for case in cases for seed in SEEDS];x['column']=x['case']+' / '+x.seed.astype(str)
    with style():
        fig=figure(235,'Expression-change correlation: every recorded computational seed')
        for j,field in enumerate(['model_delta_pearson','baseline_delta_pearson']):
            ax=axis(fig,[.20,.57-j*.39,.74,.25],chr(97+j),'Model prediction' if j==0 else 'Matched strong baseline')
            tab=x.pivot(index='model',columns='column',values=field).reindex(index=models,columns=cols)
            mesh=matrix(ax,tab,models,cols,cmap=GAP,norm=Normalize(-1,1),annotate=False);color_models(ax,models)
            ax.set_xticks(np.arange(16)*3+1.5,[d.split(' / ')[0]+' '+BOARD_LABEL[d.split(' / ')[1]] for d in cases],rotation=90,fontsize=5.5)
            for k in range(3,48,3):ax.axvline(k,color='white',lw=1)
        colorbar(fig,mesh,[.32,.085,.50,.012],'Recorded delta-profile Pearson correlation',[-1,-.5,0,.5,1],['−1','−0.5','0','0.5','1'])
        foot(fig,'Each case has3 adjacent seed columns (11017/22039/33071). Undefined zero-variance scores remain grey.',.025)
        save(fig,34,'delta_profile_agreement','Full expression-change agreement','Every already-recorded change-profile correlation remains visible without a new summary estimator.',
             'All348 prediction instances across116 model–dataset–budget cases. Each case contains three adjacent computational-seed columns in11017/22039/33071 order, for model and matched-baseline delta-profile Pearson coefficients. The underlying frozen scores retain equal perturbation-condition weights on256 genes. Undefined zero-variance values stay missing; no new correlation, averaging rule, regression, p-value or resampling is introduced. Missing coefficients do not remove predictions from the other response endpoints.',2,False)

if __name__=='__main__':
    funcs={'baseline':baseline_support,'direction':direction_support,'memory':memory_support,'atlas':resource_atlas,'frontier':frontier_support,'seeds':seed_support,'biology':biological_support,'agreement':change_agreement}
    for key in (sys.argv[1:] or list(funcs)):funcs[key]()
