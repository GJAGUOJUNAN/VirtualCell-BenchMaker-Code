"""Additional review of existing outputs. Never imports a model or edits scores."""
from pathlib import Path
import sys,json,gzip,hashlib,itertools,collections
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
REPO=OUT.parents[2];SUITE=OUT.parent
sys.path.insert(0,str(REPO))
from pipeline.analyze_cross_dataset_advantage import analyze,compare_datasets,common_units,macro,SEEDS

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,rows):pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')
def main():
    with gzip.open(REPO/'data/score_snapshot.json.gz','rt',encoding='utf-8') as f:snapshot=json.load(f)
    groups={(t,b,d):{m:{int(s):{u:tuple(v) for u,v in units.items()} for s,units in seeds.items()} for m,seeds in models.items()} for t,b,d,models in snapshot['groups']}
    model,pairs=analyze(groups);assert len(model)==182
    thresholds=[]
    for tau in [0.,1.,5.]:
        for board in ['best','budget']:
            rs=[r for r in model if r['board']==board]
            for ref in ['original','optimized']:
                wins=sum(min(r['seed_gain_'+ref+'_pp'])>tau for r in rs)
                thresholds.append(dict(board=board,threshold_pct=tau,baseline=ref,stable_wins=wins,scored_groups=len(rs)))
    write('threshold_sensitivity_core.csv',thresholds)
    ext=pd.read_csv(SUITE/'source_data/fig4_six_external_seed_ratios.csv');ext['gain']=100*(1-ext.ratio)
    extrows=[]
    for tau in [0.,1.,5.]:
        for (study,m,cls),r in ext.groupby(['study','model','classification']):
            extrows.append(dict(study=study,model=m,classification=cls,threshold_pct=tau,min_gain_pct=r.gain.min(),max_gain_pct=r.gain.max(),all_seeds_pass=bool(r.gain.min()>tau)))
    write('threshold_sensitivity_external.csv',extrows)
    commonrows=[];rankrows=[];denoms=[];allcommon={}
    for key,models in groups.items():
        track,board,d=key;all_units=common_units([z for seeds in models.values() for z in seeds.values()]);allcommon[key]={m:{s:{u:z[u] for u in all_units} for s,z in seeds.items()} for m,seeds in models.items()}
        for m,seeds in models.items():
            own=common_units(list(seeds.values()));ref=seeds[SEEDS[0]]
            commonrows.append(dict(track=track,board=board,dataset=d,model=m,own_seed_common_units=len(own),all_model_common_units=len(all_units),identical_own_and_all_common=own==all_units,common_ids='|'.join(all_units)))
            for kind,k in [('original',1),('strong',2)]:
                b=macro(ref,own,k);rr=[macro(seeds[s],own,0)/b for s in SEEDS]
                denoms.append(dict(track=track,board=board,dataset=d,model=m,baseline=kind,baseline_macro_mse=b,model_macro_mse_seed_mean=np.mean([macro(seeds[s],own,0) for s in SEEDS]),minimum_unit_baseline_mse=min(ref[u][k] for u in own),mean_relative_mse=np.mean(rr),mean_absolute_mse_excess=np.mean([macro(seeds[s],own,0)-b for s in SEEDS]),**{'positive_macro_le_'+str(eps):bool(0<b<=eps) for eps in [1e-8,1e-6,1e-4,1e-3]}))
        if track=='B' and d in ['D012','D015','D048','D054']:
            keep=['CMonge','CPA','CRISP','CellOT','PRnet','chemCPA','scPILOT','scVIDR']
            us=common_units([z for m in keep for z in models[m].values()]);rs={m:np.mean([macro(models[m][s],us,0)/macro(models[m][SEEDS[0]],us,2) for s in SEEDS]) for m in keep};ranks=pd.Series(rs).rank(method='min')
            original=pd.read_csv(SUITE/'source_data/figure_4_display_ranks.csv')
            for m in keep:
                old=original[(original.board==board)&(original.dataset==d)&(original.model==m)].iloc[0]
                rankrows.append(dict(dataset=d,board=board,model=m,all_eight_common_units=len(us),common_scope_ratio=rs[m],original_ratio=old.ratio,common_scope_rank=ranks[m],original_rank=old['rank'],rank_unchanged=bool(ranks[m]==old['rank']),ratio_unchanged=bool(np.isclose(rs[m],old.ratio,rtol=1e-10,atol=1e-12))))
    write('all_model_common_scope.csv',commonrows);write('ranking_common_scope.csv',rankrows);write('baseline_denominators.csv',denoms)
    sensitivity=[]
    common_model,common_pairs=analyze(allcommon)
    for tau in [0.,1.,5.]:
        _,rev=compare_datasets(pairs,tau);_,rev2=compare_datasets(common_pairs,tau)
        sensitivity.append(dict(threshold_pp=tau,pair_common_reversals=len(rev),all_model_common_reversals=len(rev2)))
    write('reversal_scope_sensitivity.csv',sensitivity)
    missing=[]
    for tau in [0.,1.,5.]:
        for board in ['best','budget']:
            full=[r for r in model if r['board']==board]
            equal=[r for r in full if (r['dataset'],r['model']) not in [('D045','Squidiff'),('D045','scDFM')]]
            nod045=[r for r in full if r['dataset']!='D045']
            for label,rs in [('available',full),('paired_model_dataset_set',equal),('exclude_D045',nod045)]:
                missing.append(dict(board=board,threshold_pct=tau,scope=label,scored_groups=len(rs),stable_wins=sum(min(r['seed_gain_optimized_pp'])>tau for r in rs)))
        n=sum(min(r['seed_gain_optimized_pp'])>tau for r in model if r['board']=='best')
        missing.append(dict(board='best',threshold_pct=tau,scope='missing_outcome_count_bound_no_imputation',scored_groups=92,stable_wins=n,upper_wins=n+2))
    write('missingness_sensitivity.csv',missing)
    with gzip.open(REPO/'figures/source_data/recorded_compute_metadata.json.gz','rt',encoding='utf-8') as f:resources=json.load(f)['records']
    costs=[]
    for r in resources:
        f=r['fit'];cap=f.get('budget_cap_seconds',43200 if r['board']=='best' else 1800);charge=f.get('cold_encoding_charge_seconds',f.get('frozen_feature_preparation_charged_seconds',0)) or 0
        total=f.get('total_seconds');train=f.get('training_seconds');validation=f.get('validation_seconds');inference=f.get('inference_seconds')
        costs.append(dict(model=r['model'],dataset=r['dataset'],board=r['board'],seed=r['seed'],candidate=r['candidate'],hardware='CPU' if f.get('card') is None else 'CPU+NPU',recorded_cap_s=cap,nominal_cap_s=43200 if r['board']=='best' else 1800,training_s=train,validation_s=validation,inference_s=inference,reported_total_s=total,preparation_charge_s=charge,clock_scope=f.get('budget_clock_scope','UNSPECIFIED_IN_RECORD'),stop_reason=f.get('stop_reason','UNRECORDED'),reported_total_over_nominal=total/(43200 if r['board']=='best' else 1800) if total is not None else None,total_below_training=bool(total is not None and train is not None and total+1e-6<train),total_excludes_any_preparation_warning=bool(charge>0),adapter_sha256=f.get('adapter_sha256',''),fit_sha256=r['fit_sha256']))
    write('fit_clock_and_hardware_546.csv',costs)
    cost=pd.DataFrame(costs);summary=cost.groupby(['model','board','hardware'],dropna=False).agg(records=('seed','size'),training_min_s=('training_s','min'),training_max_s=('training_s','max'),reported_total_min_s=('reported_total_s','min'),reported_total_max_s=('reported_total_s','max'),nominal_overrun_records=('reported_total_over_nominal',lambda x:int((x>1).sum())),internally_nonadditive_total_records=('total_below_training','sum')).reset_index();summary.to_csv(OUT/'clock_summary.csv',index=False,encoding='utf-8-sig')
    # Conditional paired donor bootstrap: fixed fitted predictions, no resampling of seeds or cells.
    with gzip.open(REPO/'data/donor_scores.json.gz','rt',encoding='utf-8') as f:donor=pd.DataFrame(json.load(f))
    rng=np.random.default_rng(20261204);boots=[]
    for (board,m),r in donor[donor.baseline=='optimized'].groupby(['board','model']):
        b=r.baseline_mse.to_numpy();e=r[[f'mse_seed_{s}' for s in SEEDS]].mean(axis=1).to_numpy();ids=rng.integers(0,len(r),size=(20000,len(r)));v=100*(1-e[ids].sum(axis=1)/b[ids].sum(axis=1));q=np.quantile(v,[.025,.975])
        boots.append(dict(dataset='D065',board=board,model=m,donors=len(r),bootstrap_draws=20000,point_gain_pct=100*(1-e.sum()/b.sum()),conditional_lower_pct=q[0],conditional_upper_pct=q[1],scope='Conditional fixed predictions; donor IID assumption; pool dependence unverified; not population-confirmatory CI'))
    write('D065_conditional_donor_bootstrap.csv',boots)
    (OUT/'D065_bootstrap_provenance.json').write_text(json.dumps(dict(
        source='data/donor_scores.json.gz',source_sha256=sha(REPO/'data/donor_scores.json.gz'),
        generator='NumPy default_rng PCG64',seed=20261204,draws=20000,confidence_level=.95,
        interval='percentile',quantiles=[.025,.975],quantile_method='linear',
        seed_handling='Average the three paired model-error values within donor before bootstrap',
        statistic='100*(1-sum(resampled seed-mean model MSE)/sum(resampled baseline MSE))',
        processing_order='Sorted board/model pandas groupby order; shared RNG stream, source donor-row order',
        scope='Conditional fixed fits; donor exchangeability; pool dependence unresolved'),indent=2),encoding='utf-8')
    result=dict(status='EXISTING_OUTPUT_REVIEW_COMPLETED_NOT_FINAL_FAIRNESS_ACCEPTANCE',ranking_rows=len(rankrows),all_64_ranks_unchanged=all(r['rank_unchanged'] and r['ratio_unchanged'] for r in rankrows),baseline_macro_min=min(r['baseline_macro_mse'] for r in denoms),denominator_counts={str(eps):sum(r['baseline_macro_mse']<=eps for r in denoms) for eps in [1e-8,1e-6,1e-4,1e-3]},nonpositive_baseline_macros=sum(r['baseline_macro_mse']<=0 for r in denoms),reported_total_below_training_records=int(cost.total_below_training.sum()),reported_total_over_nominal_records=int((cost.reported_total_over_nominal>1).sum()),reversal_scope_sensitivity=sensitivity,new_model_fits=0,inputs_sha256={p:sha(REPO/p) for p in ['data/score_snapshot.json.gz','data/donor_scores.json.gz','figures/source_data/recorded_compute_metadata.json.gz']})
    (OUT/'audit_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
