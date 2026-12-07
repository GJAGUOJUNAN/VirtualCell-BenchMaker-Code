"""Recover trained chemCPA/PRnet fits without a single optimizer update.

chemCPA's Torch1.11 lacks weights_only. PRnet completed training but the new
input adapter omitted the chemfile provenance variable from its metadata block.
Original errors, checkpoints and traces stay intact. Exact nested native
construction, prediction and validation functions are reused by AST extraction.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import runpy
import sys
import time
import types

os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['chemcpa','prnet'],required=True);args=parser.parse_args()
    slug=args.model;model_name={'chemcpa':'chemCPA','prnet':'PRnet'}[slug]
    oldwork=ROOT/f'runs/TCDD2022_{model_name}_v1'
    work=ROOT/f'runs/TCDD2022_{model_name}_inference_recovery'
    adapter=oldwork/f'code/{slug}_external.py'
    sys.path.insert(0,str(adapter.parent))
    imported=runpy.run_path(str(adapter),run_name='trusted_import_only')
    node=next(n for n in ast.parse(adapter.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    names=['construct','predict','validate']+(['encode'] if slug=='chemcpa' else ['noise'])
    functions=[n for n in ast.walk(node) if isinstance(n,ast.FunctionDef) and n.name in names]
    assert sorted(n.name for n in functions)==sorted(names)
    previous=ROOT/f'tcdd_{slug}_run_status.json';old_status=json.loads(previous.read_text())
    assert old_status['status']=='REVIEW_REQUIRED' and len(old_status['completed'])==9
    assert all(r['exit_code']==1 for r in old_status['completed'])
    status_path=ROOT/f'tcdd_{slug}_recovery_status.json'
    assert not status_path.exists(), 'Never overwrite an existing inference recovery'
    status=dict(model=model_name,status='INFERENCE_RECOVERY',planned_fits=9,completed=[],seeds=old_status['seeds'],
                started_unix=time.time(),original_failed_status_preserved=True,original_status_sha256=sha(previous),
                repair='Own trained checkpoint loading/provenance only; no new optimizer updates',test_scores_opened=False)
    status_path.write_text(json.dumps(status,indent=2))
    candidate=json.loads((ROOT/'protocol/design.json').read_text())['inherited_configurations'][model_name]['candidate']
    panels=json.loads((oldwork/'sources/Panel_Inventory.json').read_text())
    torch.set_num_threads(8);lease,lock=imported['acquire_cpu_block'](8)
    for completed in old_status['completed']:
        fold,seed=completed['fold'],completed['seed'];dataset=f'EVC_TCDD2022_F{fold}'
        relative=Path('runs/budget')/(dataset+'_'+model_name)/f'repeat_c{candidate}_s{seed}'
        old=oldwork/relative;out=work/relative;out.mkdir(parents=True,exist_ok=True)
        failure=json.loads((old/'status.json').read_text())
        assert failure['status']=='REVIEW_REQUIRED'
        expected='weights_only' if slug=='chemcpa' else "name 'chemfile' is not defined"
        assert expected in failure['error']
        checkpoint=old/'best_checkpoint.pt'
        assert checkpoint.exists() and (old/'last_checkpoint.pt').exists()
        panel=next(p for p in panels if p['dataset']==dataset)
        train=imported['read'](panel['roles']['train']['path']);val=imported['read'](panel['roles']['val']['path'])
        native=dict(imported,tr=train,val=val,dev='cpu',a=types.SimpleNamespace(seed=seed,candidate=candidate,dataset=dataset))
        if slug=='chemcpa':
            native.update(names=['tcdd'],descriptor=np.stack([imported['read'](ROOT/'assets/TCDD2022/tcdd_embedding.npz')['tcdd']]))
        else:
            native.update(features=imported['read'](old/'native_chemical_features.npz'),
                          controls=np.flatnonzero(train['label']=='control'),
                          noise_owner=types.SimpleNamespace(device=torch.device('cpu')))
        exec(compile(ast.Module(body=functions,type_ignores=[]),str(adapter),'exec'),native)
        torch.manual_seed(seed);np.random.seed(seed)
        constructed=native['construct']('cpu')
        model=constructed.model if slug=='chemcpa' else constructed
        # Own trusted checkpoints only, created by the completed fits above.
        model.load_state_dict(torch.load(checkpoint,map_location='cpu'),strict=True)
        constructed.eval();native['model']=model
        trace=json.loads((old/'training_trace.json').read_text())
        best=min(r['validation_mean_rna_mse'] for r in trace if r['validation_mean_rna_mse'] is not None)
        recovered=native['validate']()
        assert np.isclose(best,recovered,rtol=1e-6,atol=1e-8),(slug,fold,seed,best,recovered)
        # PRnet's process RNG was not checkpointed before its metadata exception.
        # Use the original prespecified model seed once, never select a stream.
        torch.manual_seed(seed);np.random.seed(seed)
        query=imported['read'](panel['roles']['query']['path']);labels=np.asarray(panel['roles']['test']['labels'],dtype=str)
        tic=time.monotonic();prediction=np.asarray([native['predict'](query['x'],s) for s in labels]);inference=time.monotonic()-tic
        assert np.isfinite(prediction).all()
        np.savez_compressed(out/'predictions.npz',pred=prediction,labels=labels,genes=train['genes'],query_control=query['x'])
        record=dict(model=model_name,dataset=dataset,fold=fold,seed=seed,candidate=candidate,status='PREDICTION_COMPLETE',
                    backend='Native CPU FP32',cpu_resource_lease=lease,best_validation_mse=best,recovered_validation_mse=recovered,
                    checkpoint_selection='Exact original validation-selected best; loss verified against existing trace',
                    checkpoint_path=str(checkpoint),checkpoint_sha256=sha(checkpoint),original_adapter_sha256=sha(adapter),
                    inference_recovery_sha256=sha(Path(__file__)),original_process_wall_seconds=completed['wall_seconds'],
                    training_budget_cap_seconds=1800,training_seconds=None,validation_seconds=None,peak_training_rss_kib=None,
                    steps=failure.get('steps'),last_recorded_epoch=trace[-1]['epoch'],inference_seconds=inference,
                    recovery_process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    unavailable_cost_reason='Original fit metadata was not written after interface/provenance exception; absent time and memory counters remain missing',
                    optimizer_updates_during_recovery=0,torch_version=torch.__version__,test_target_expression_loaded=False,
                    inference_rng='Restarted once at original seed. PRnet original training RNG state was not saved; no bitwise continuation claim. Native stochastic noise and output sampling unchanged.' if slug=='prnet' else 'Prespecified seed; native evaluation mean prediction',
                    failed_attempt_preserved=str(old))
        (out/'fit.json').write_text(json.dumps(record,indent=2))
        status['completed'].append(dict(fold=fold,seed=seed,status='PREDICTION_COMPLETE',validation_checkpoint_verified=True,optimizer_updates=0))
        status_path.write_text(json.dumps(status,indent=2));print(json.dumps(status['completed'][-1]),flush=True)
    status.update(status='PREDICTIONS_COMPLETE',completed_unix=time.time());status_path.write_text(json.dumps(status,indent=2))


if __name__=='__main__':main()
