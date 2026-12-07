"""Score frozen held-out units only; no model selection or fit retries."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from common import ROOT,read,write,sha
from fit_baselines import load_role

def csvfile(path,rows):
    if not rows:return
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    unitrows=[];fitrows=[];costrows=[];vectors=[];expected={}
    folder=ROOT/'results';folder.mkdir(exist_ok=True)
    for inventory in sorted((ROOT/'sources').glob('*_Panel_Inventory.json')):
        panels=json.loads(inventory.read_text());model=panels[0]['model'];expected[model]=len(panels)*3
        for panel in panels:
            basefolder=ROOT/'baselines'/panel['dataset']
            if not (basefolder/'selection.json').exists():continue
            choice=json.loads((basefolder/'selection.json').read_text());base=read(basefolder/'predictions.npz')
            test=load_role(panel,'test');q=load_role(panel,'query');targets=panel['targets'];units=panel['test_units']
            truth=np.array([[test['x'][(test['unit']==unit)&(test['label']==label)].mean(0,dtype=np.float64) for label in targets] for unit in units])
            baseline=base['all_candidates'][:,:,choice['selected_candidate']]
            assert np.array_equal(base['units'],np.array(units)) and np.array_equal(base['genes'],test['genes'])
            assert not set(panel['train_units'])&set(panel['test_units']) and not set(panel['val_units'])&set(panel['test_units'])
            for path in sorted((ROOT/'work'/(model+'_cpu')).glob('runs/budget/'+panel['dataset']+'_'+model+'/repeat*/fit.json')):
                fit=json.loads(path.read_text());predfile=path.parent/'predictions.npz'
                if not predfile.exists():continue
                p=read(predfile);assert np.array_equal(p['genes'],test['genes']) and np.array_equal(p['query_cell_id'],q['cell_id'])
                assert np.array_equal(p['query_control'],q['x']) and np.array_equal(p['query_unit'],q['unit'])
                labels=list(map(str,p['labels']));assert set(labels)==set(targets)
                prediction=[]
                for unit in units:
                    mask=q['unit']==unit if panel['paired_training_units'] else np.ones(len(q['x']),bool)
                    prediction.append([p['pred'][labels.index(label),mask].mean(0,dtype=np.float64) for label in targets])
                prediction=np.array(prediction);assert np.isfinite(prediction).all()
                errors=((prediction-truth)**2).mean(2);be=((baseline-truth)**2).mean(2)
                for i,unit in enumerate(units):
                    for j,target in enumerate(targets):unitrows.append(dict(model=model,dataset=panel['dataset'],fold=panel['fold'],seed=int(fit['seed']),unit=unit,target=target,
                        model_mse=float(errors[i,j]),baseline_mse=float(be[i,j]),gain_percent=float(100*(1-errors[i,j]/be[i,j])),baseline=choice['selected_name']))
                fitrows.append(dict(model=model,dataset=panel['dataset'],fold=panel['fold'],seed=int(fit['seed']),test_units=len(units),targets=len(targets),
                    model_mse=float(errors.mean()),baseline_mse=float(be.mean()),gain_percent=float(100*(1-errors.mean()/be.mean())),baseline=choice['selected_name'],
                    fit_sha256=sha(path),predictions_sha256=sha(predfile)))
                name=panel['dataset']+'_'+model+'_'+str(fit['seed']);launch=ROOT/'logs'/(name+'.result.json')
                observed=json.loads(launch.read_text()) if launch.exists() else {}
                charge=fit.get('frozen_feature_cache_receipt',{}).get('cold_feature_preparation_seconds',0.)
                startup=ROOT/'logs/import_failure_before_CANN_environment'/(name+'.result.json')
                startup_cost=json.loads(startup.read_text()).get('launch_to_exit_wall_seconds',0.) if startup.exists() else 0.
                costrows.append(dict(model=model,dataset=panel['dataset'],fold=panel['fold'],seed=int(fit['seed']),backend='cpu',
                    launch_to_exit_wall_seconds=observed.get('launch_to_exit_wall_seconds'),training_seconds=fit['training_seconds']-charge,validation_seconds=fit['validation_seconds'],
                    inference_seconds=fit.get('inference_seconds'),total_seconds_native_field=fit['total_seconds'],peak_rss_kib=fit['peak_rss_kib'],
                    peak_device_allocated_bytes=None,epochs=fit.get('epochs'),steps=fit.get('steps'),stop_reason=fit['stop_reason'],
                    native_charged_training_seconds=fit['training_seconds'],frozen_feature_budget_charge_seconds=charge,
                    actual_feature_cache_access_seconds=fit.get('frozen_feature_cache_access_seconds'),
                    cpu_process_seconds=fit.get('cpu_process_seconds'),
                    earlier_import_failure_wall_seconds=startup_cost,
                    all_attempts_wall_seconds=observed['launch_to_exit_wall_seconds']+startup_cost if 'launch_to_exit_wall_seconds' in observed else None))
                costrows[-1]['wall_observation_polling_interval_seconds']=2
                vectors.append(dict(model=model,dataset=panel['dataset'],fold=panel['fold'],seed=int(fit['seed']),units=units,targets=targets,genes=list(map(str,test['genes'])),
                    truth=truth.tolist(),prediction=prediction.tolist(),baseline=baseline.tolist()))
    seedrows=[];models=[]
    for model,planned in expected.items():
        rows=[r for r in unitrows if r['model']==model]
        for seed in [11017,22039,33071]:
            part=[r for r in rows if r['seed']==seed]
            if not part:continue
            mm=float(np.mean([r['model_mse'] for r in part]));bm=float(np.mean([r['baseline_mse'] for r in part]));fits=[r for r in fitrows if r['model']==model and r['seed']==seed]
            seedrows.append(dict(model=model,seed=seed,completed_folds=len(fits),planned_folds=planned//3,model_mse=mm,baseline_mse=bm,gain_percent=100*(1-mm/bm),complete=len(fits)==planned//3))
        completed=[r for r in fitrows if r['model']==model];seeds=[r for r in seedrows if r['model']==model]
        models.append(dict(model=model,completed_fits=len(completed),planned_fits=planned,complete=len(completed)==planned,
            aggregate_seed_gains=[r['gain_percent'] for r in seeds],
            numerical_rule_pass=(all(r['gain_percent']>1 for r in seeds) if len(completed)==planned else None),
            assessment_classification='EXPLORATORY_ALL_ACCESSION_SOURCE_QC_REVIEW_REQUIRED' if model=='CellOracle' else 'FIXED_NATIVE_EXTERNAL_CASE',
            accepted_for_primary_external_summary=False if model=='CellOracle' else len(completed)==planned,
            biological_units='4 mutant cortex libraries plus4 WT reference libraries; shared numeric suffix is conservative blocking, not verified pairing' if model=='CellOracle' else '8 culture plates across4 held-out cell-line contexts; no independent-donor claim'))
    for name,rows in [('unit_scores',unitrows),('fit_scores',fitrows),('seed_scores',seedrows),('resource_costs',costrows)]:csvfile(folder/(name+'.csv'),rows)
    with gzip.open(folder/'score_vectors.json.gz','wt',encoding='utf-8') as stream:json.dump(dict(records=vectors),stream)
    write(folder/'scoring_receipt.json',dict(status='SCORED_AVAILABLE_FIXED_NATIVE_FITS',native_fits=len(fitrows),model_summaries=models,
        original_results_modified=False,source_scope='Separate new completion round; no missing folds discarded from the planned model-level rule'))
    print(json.dumps(dict(native_fits=len(fitrows),model_summaries=models)),flush=True)

if __name__=='__main__':main()
