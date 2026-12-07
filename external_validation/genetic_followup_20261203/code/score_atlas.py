"""Held-out animal scoring, compact source tables; never selects configurations."""
from collections import defaultdict
from datetime import datetime,timezone
import csv,gzip,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def read(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)
def write_csv(path,rows):
    if rows:
        with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    panel=json.loads((ROOT/'sources/Panel_Inventory.json').read_text())[0];test=read(panel['roles']['test']['path']);q=read(panel['roles']['query']['path']);tr=read(panel['roles']['train']['path'])
    choice=json.loads((ROOT/'baselines/Atlas2026/selection.json').read_text());base=read(ROOT/'baselines/Atlas2026/predictions.npz')
    animals=list(map(str,base['animals']));targets=list(map(str,base['labels']));genes=base['genes']
    assert animals==panel['test_mice'] and set(animals).isdisjoint(panel['train_mice']+panel['val_mice'])
    assert np.array_equal(test['genes'],genes) and np.array_equal(q['genes'],genes)
    truth=np.array([[test['x'][(test['mouse']==m)&(test['label']==t)].mean(0,dtype=np.float64) for t in targets] for m in animals])
    for m in animals:
        assert np.sum(q['mouse']==m)==32
        for t in targets:assert np.sum((test['mouse']==m)&(test['label']==t))==32
    output=ROOT/'results';output.mkdir(exist_ok=True)
    np.savez_compressed(output/'frozen_mean_expression.npz',truth=truth,animals=np.array(animals),labels=np.array(targets),genes=genes,all_baselines=base['all_candidates'])
    compact=dict(animals=animals,targets=targets,genes=genes.tolist(),truth=truth.tolist(),baseline_candidates=base['all_candidates'].tolist(),baseline_selection=choice,predictions=[])
    unit=[];cost=[];fitrows=[];predsource=[];training_control=tr['x'][tr['label']=='control'].mean(0,dtype=np.float64)
    for file in sorted((ROOT/'work').glob('*/runs/budget/*/repeat*/fit.json')):
        fit=json.loads(file.read_text());model=fit['model'];seed=int(fit['seed']);predpath=file.parent/'predictions.npz'
        if not predpath.exists():continue
        p=read(predpath);labels=list(map(str,p['labels']));assert np.array_equal(p['genes'],genes)
        assert np.array_equal(p['query_control'],q['x']) and np.array_equal(p['query_cell_id'],q['cell_id']) and np.array_equal(p['query_mouse'],q['mouse'])
        assert p['pred'].shape==(len(labels),len(q['x']),len(genes)) and np.isfinite(p['pred']).all()
        scope='TF_targets' if model=='CellOracle' else 'all_targets';assert set(labels)==set(choice[scope]['targets'])
        indices=[targets.index(t) for t in labels];selected=choice[scope]['selected_candidate']
        mu=np.array([[p['pred'][i,q['mouse']==m].mean(0,dtype=np.float64) for i,t in enumerate(labels)] for m in animals])
        b=base['all_candidates'][:,indices,selected,:];actual=truth[:,indices,:]
        errors=((mu-actual)**2).mean(2);be=((b-actual)**2).mean(2)
        for i,m in enumerate(animals):
            for j,t in enumerate(labels):unit.append(dict(model=model,seed=seed,mouse=m,target=t,scope=scope,model_mse=float(errors[i,j]),baseline_mse=float(be[i,j]),baseline=choice[scope]['selected_name'],gain_percent=float(100*(1-errors[i,j]/be[i,j]))))
        gain=100*(1-float(errors.mean())/float(be.mean()))
        fitrows.append(dict(model=model,seed=seed,scope=scope,independent_test_animals=8,targets=len(labels),model_mse=float(errors.mean()),baseline_mse=float(be.mean()),gain_percent=gain,fit_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),prediction_sha256=hashlib.sha256(predpath.read_bytes()).hexdigest()))
        safe=model+'_s'+str(seed);np.savez_compressed(output/(safe+'_mean_prediction.npz'),prediction=mu,animals=np.array(animals),labels=np.array(labels),genes=genes)
        predsource.append(dict(model=model,seed=seed,file=safe+'_mean_prediction.npz',baseline_scope=scope,source_fit=str(file.relative_to(ROOT))))
        compact['predictions'].append(dict(model=model,seed=seed,labels=labels,prediction=mu.tolist(),baseline_scope=scope))
        backend='npu' if '_npu' in str(file.relative_to(ROOT)) else 'cpu';launch=ROOT/'logs'/(model+'_'+backend+'_'+str(seed)+'.result.json')
        wall=json.loads(launch.read_text()).get('wall_seconds') if launch.exists() else None
        cost.append(dict(model=model,seed=seed,backend=backend,launch_to_exit_wall_seconds=wall,training_seconds=fit.get('training_seconds'),validation_seconds=fit.get('validation_seconds'),inference_seconds=fit.get('inference_seconds'),total_seconds_native_field=fit.get('total_seconds'),peak_rss_kib=fit.get('peak_rss_kib'),peak_npu_allocated_bytes=fit.get('peak_npu_allocated_bytes'),steps=fit.get('steps'),epochs=fit.get('epochs'),stop_reason=fit.get('stop_reason'),convergence_claim=fit.get('convergence_claim'),scope=scope,predicted_cells=len(q['x'])*len(labels)))
    summary=[]
    for model in sorted({r['model'] for r in fitrows}):
        rows=[r for r in fitrows if r['model']==model];gains=[r['gain_percent'] for r in rows];seeds=sorted(r['seed'] for r in rows)
        summary.append(dict(model=model,completed_seeds=len(rows),seed_min_gain_percent=min(gains),seed_max_gain_percent=max(gains),mean_gain_percent=float(np.mean(gains)),
            numerical_rule_pass=seeds==[11017,22039,33071] and min(gains)>1,independent_animals=8,scope=rows[0]['scope'],targets=rows[0]['targets'],
            meaning='Finite known-target response in held-out mice within one Flexpool; seeds are computational repeats. Not unseen genes, direct pretrained transfer or independent-pool replication.'))
    for name,rows in [('unit_scores.csv',unit),('fit_scores.csv',fitrows),('resource_costs.csv',cost),('model_summary.csv',summary)]:write_csv(output/name,rows)
    (output/'prediction_sources.json').write_text(json.dumps(predsource,indent=2));(output/'baseline_selection.json').write_text(json.dumps(choice,indent=2))
    with gzip.open(output/'mean_expression_source.json.gz','wt',encoding='utf-8') as stream:json.dump(compact,stream,separators=(',',':'))
    receipt=dict(status='SCORED_AVAILABLE_NATIVE_FITS',fits=len(fitrows),models=len(summary),numerical_rule_passes=sum(r['numerical_rule_pass'] for r in summary),
        independent_test_animals=8,pool_count=1,biological_n_not_increased_by_seeds=True,model_configuration_selected_from_test=False,scored_utc=datetime.now(timezone.utc).isoformat(),models_summary=summary)
    (output/'scoring_receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)

if __name__=='__main__':main()
