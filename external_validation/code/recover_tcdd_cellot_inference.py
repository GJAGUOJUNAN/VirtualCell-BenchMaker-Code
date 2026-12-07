"""Recover prediction only from this project's own validation-selected CellOT weights.

Torch 1.11 cannot execute the frozen adapter's newer safe_globals API. All nine
optimizations already ended and saved their checkpoints before that exception.
This script executes the original pair/predict function ASTs, loads the exact
saved best weights, and never constructs an optimizer or executes an update.
Original failed status/logs are left intact. No unknown checkpoint is accepted.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import runpy
import sys
import time

os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / 'runs/TCDD2022_CellOT_v1'
WORK = ROOT / 'runs/TCDD2022_CellOT_inference_recovery'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    adapter = ORIGINAL / 'code/cellot_external.py'
    sys.path.insert(0, str(adapter.parent))
    scope = runpy.run_path(str(adapter), run_name='cellot_frozen_import_only')
    main_node = next(n for n in ast.parse(adapter.read_text()).body
                     if isinstance(n, ast.FunctionDef) and n.name == 'main')
    # pair is directly in try.body, predict likewise. Walk only to locate those
    # exact named definitions; no statements from the training loop are executed.
    functions = [n for n in ast.walk(main_node)
                 if isinstance(n, ast.FunctionDef) and n.name in ('pair', 'predict')]
    assert sorted(n.name for n in functions) == ['pair', 'predict']
    original_status = json.loads((ROOT / 'tcdd_cellot_run_status.json').read_text())
    assert original_status['status'] == 'REVIEW_REQUIRED'
    assert len(original_status['completed']) == 9
    assert all(r['exit_code'] == 1 for r in original_status['completed'])
    panels = json.loads((ORIGINAL / 'sources/Panel_Inventory.json').read_text())
    candidate = json.loads((ROOT / 'protocol/design.json').read_text())['inherited_configurations']['CellOT']['candidate']
    WORK.mkdir(parents=True, exist_ok=True)
    status = dict(status='INFERENCE_RECOVERY', model='CellOT', seeds=original_status['seeds'],
                  planned_fits=9, completed=[], started_unix=time.time(),
                  source_training_status_sha256=digest(ROOT / 'tcdd_cellot_run_status.json'),
                  repair='Torch1.11 own-checkpoint loading compatibility only; zero optimizer updates',
                  original_failed_status_preserved=True, test_scores_opened=False)
    status_path = ROOT / 'tcdd_cellot_recovery_status.json'
    assert not status_path.exists(), 'Do not replace an existing recovery experiment'
    status_path.write_text(json.dumps(status, indent=2))
    torch.set_num_threads(8)
    lease, lock = scope['acquire_cpu_block'](8)
    for completed in original_status['completed']:
        fold, seed = completed['fold'], completed['seed']
        dataset = f'EVC_TCDD2022_F{fold}'
        relative = Path('runs/budget') / (dataset + '_CellOT') / f'repeat_c{candidate}_s{seed}'
        old, out = ORIGINAL / relative, WORK / relative
        out.mkdir(parents=True, exist_ok=True)
        assert not (out / 'fit.json').exists()
        failure = json.loads((old / 'status.json').read_text())
        assert 'safe_globals' in failure['error'] and failure['status'] == 'REVIEW_REQUIRED'
        checkpoint = old / 'best_checkpoint.pt'
        assert checkpoint.is_file(), 'Require the saved validation-selected best, no test-driven fallback'
        assert (old / 'last_checkpoint.pt').exists(), 'Training must have finished its checkpoint stage'
        panel = next(p for p in panels if p['dataset'] == dataset)
        train = scope['read'](panel['roles']['train']['path'])
        val = scope['read'](panel['roles']['val']['path'])
        conditions = sorted(set(train['label'].astype(str)) - {'control'})
        native_scope = dict(scope, tr=train, dev='cpu')
        native_scope['official'] = scope['yaml'].safe_load((scope['REPO'] / 'configs/models/cellot.yaml').read_text())
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(adapter), 'exec'), native_scope)
        torch.manual_seed(seed)
        models = {s: native_scope['pair']('cpu') for s in conditions}
        native_scope['models'] = models
        # This path is restricted to our own completed fits above. Torch1.11
        # predates weights_only/safe_globals; ordinary torch.load is its API.
        weights = torch.load(checkpoint, map_location='cpu')
        assert set(weights) == set(conditions)
        for label, (f, g) in models.items():
            f.load_state_dict(weights[label]['f'], strict=True)
            g.load_state_dict(weights[label]['g'], strict=True)
        # Validate the loaded weights before reading any new test target. The
        # numeric selected validation loss must agree with the existing trace.
        predict = native_scope['predict']
        control = val['x'][val['label'] == 'control']
        errors = [float(np.mean((predict(control[:512], s).astype(np.float64).mean(0)
                                 - val['x'][val['label'] == s].astype(np.float64).mean(0)) ** 2))
                  for s in conditions]
        trace = json.loads((old / 'training_trace.json').read_text())
        best = min(r['validation_mean_rna_mse'] for r in trace)
        recovered_validation = float(np.mean(errors))
        assert np.isclose(recovered_validation, best, rtol=1e-6, atol=1e-8), (fold, seed, best, recovered_validation)
        query = scope['read'](panel['roles']['query']['path'])
        labels = np.asarray(panel['roles']['test']['labels'], dtype=str)
        tic = time.monotonic()
        prediction = np.asarray([predict(query['x'], s) for s in labels])
        inference_seconds = time.monotonic() - tic
        assert np.isfinite(prediction).all()
        np.savez_compressed(out / 'predictions.npz', pred=prediction, labels=labels,
                            genes=train['genes'], query_control=query['x'])
        fit = dict(model='CellOT', dataset=dataset, fold=fold, seed=seed, candidate=candidate,
                   backend='CPU FP32', cpu_resource_lease=lease, status='PREDICTION_COMPLETE',
                   checkpoint_selection='Original validation-selected best; validated against its saved trace',
                   best_validation_mse=best, recovered_validation_mse=recovered_validation,
                   checkpoint_path=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                   original_adapter_sha256=digest(adapter), inference_recovery_sha256=digest(Path(__file__)),
                   original_process_wall_seconds=completed['wall_seconds'], training_budget_cap_seconds=1800,
                   training_seconds=None, validation_seconds=None, peak_training_rss_kib=None,
                   exact_training_steps=None, last_recorded_training_iteration=trace[-1]['iteration'],
                   inference_seconds=inference_seconds,
                   recovery_process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   unavailable_cost_reason='Original fit metadata was not written after safe_globals exception; no reconstruction of absent counters',
                   optimizer_updates_during_recovery=0, torch_version=torch.__version__,
                   test_target_expression_loaded=False, failed_training_attempt_preserved=str(old))
        (out / 'fit.json').write_text(json.dumps(fit, indent=2))
        status['completed'].append(dict(fold=fold, seed=seed, status='PREDICTION_COMPLETE',
                                        validation_checkpoint_verified=True, optimizer_updates=0))
        status_path.write_text(json.dumps(status, indent=2))
        print(json.dumps(status['completed'][-1]), flush=True)
    status.update(status='PREDICTIONS_COMPLETE', completed_unix=time.time())
    status_path.write_text(json.dumps(status, indent=2))


if __name__ == '__main__':
    main()
