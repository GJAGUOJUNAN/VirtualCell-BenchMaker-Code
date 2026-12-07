"""Run the official continuous-dose scVIDR branch on the locked mouse panels.

Training architecture/optimizer/budget are inherited from the frozen CPU adapter.
Only task input and the native continuous-dose prediction branch are enabled.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
FROZEN = Path('/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison')
WORK = ROOT / 'runs/TCDD2022_scVIDR_v1'
PYTHON = Path('/home/gja/最终版_Benchmark_运行环境/envs/vc_scvidr/bin/python')


def adapt(original):
    old = "assert len(treatments)==1 and set(map(str,panel['roles']['test']['labels']))==set(treatments)"
    new = "assert set(treatments)=={'TCDD_0.1','TCDD_0.3','TCDD_1','TCDD_10','TCDD_30'} and set(map(str,panel['roles']['test']['labels']))==set(treatments);doses=[0.,.1,.3,1.,10.,30.];maximum_treatment='TCDD_30'"
    assert original.count(old) == 1
    text = original.replace(old, new)
    old = "  def prediction(source):\n   _,delta=scope['predict'](facade,ctrl_key='control',treat_key=treatments[0],cell_type_to_predict='pooled',regression=False);ar=ad.AnnData(source);z=latent(ar)\n   with torch.no_grad():p=model.generative(torch.tensor(z+delta,dtype=torch.float32,device=dev))['px'].cpu().numpy()\n   return p"
    new = """  dose_step=next(n for n in ast.walk(predict) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='treat_pred_dict' for t in n.targets))
  assert isinstance(dose_step.value,ast.DictComp) and 'np.log1p(d)' in ast.unparse(dose_step)
  dose_code=compile(ast.Module(body=[dose_step],type_ignores=[]),'official_scvidr_continuous_dose_assignment','exec')
  def prediction(source):
   _,delta=scope['predict'](facade,ctrl_key='control',treat_key=maximum_treatment,cell_type_to_predict='pooled',regression=False,continuous=True,doses=doses);ar=ad.AnnData(source);z=latent(ar)
   dose_scope=dict(np=np,delta=delta,latent_cd=z,doses=doses);exec(dose_code,dose_scope)
   with torch.no_grad():p=np.asarray([model.generative(torch.tensor(dose_scope['treat_pred_dict'][float(s.split('_',1)[1])],dtype=torch.float32,device=dev))['px'].cpu().numpy() for s in treatments])
   return p"""
    assert text.count(old) == 1
    text = text.replace(old, new)
    old = "   target=val['x'][val['label']==treatments[0]]\n   if not len(target):return None\n   source=val['x'][val['label']=='control'];source=source if len(source) else tr['x'][tr['label']=='control'];cs=torch.get_rng_state();rs=np.random.get_state();torch.manual_seed(77129);np.random.seed(77129);p=prediction(source[:512]);torch.set_rng_state(cs);np.random.set_state(rs);return float(np.mean((p.astype(np.float64).mean(0)-target.astype(np.float64).mean(0))**2))"
    new = "   source=val['x'][val['label']=='control'];source=source if len(source) else tr['x'][tr['label']=='control'];cs=torch.get_rng_state();rs=np.random.get_state();torch.manual_seed(77129);np.random.seed(77129);p=prediction(source[:512]);torch.set_rng_state(cs);np.random.set_state(rs);return float(np.mean([np.mean((p[i].astype(np.float64).mean(0)-val['x'][val['label']==s].astype(np.float64).mean(0))**2) for i,s in enumerate(treatments)]))"
    assert text.count(old) == 1
    text = text.replace(old, new)
    assert text.count('pred=p[None]') == 1
    text = text.replace('pred=p[None]', 'pred=p')
    text = text.replace("variant='Native binary global-delta,pooled constant background; regression=False. No invented cell type/dose extrapolation. Same native balancing and posterior-mean latent arithmetic.'",
                        "variant='Native continuous-dose global-delta, regression=False, pooled hepatocyte background. Exact author predict() interpolation AST and actual mg/kg doses; held-out query latent cells. Same native balancing and posterior-mean latent arithmetic.'")
    compile(text, 'scvidr_external.py', 'exec')
    return text


def main():
    path = ROOT / 'tcdd_scvidr_run_status.json'
    assert not path.exists(), 'Inspect existing state, never reset the experiment'
    ready = json.loads((ROOT / 'sources/TCDD2022_panel_ready.json').read_text())
    design = json.loads((ROOT / 'protocol/design.json').read_text())
    assert design['external_hpo'] is False
    for name in ('code', 'sources', 'protocol'):
        (WORK / name).mkdir(parents=True, exist_ok=True)
    original = (FROZEN / 'code/scvidr_native_cpu_trial_v3.py').read_text()
    adapted = adapt(original)
    code = WORK / 'code/scvidr_external.py'
    code.write_text(adapted)
    lease = (ROOT / 'runs/temporal_native_v1/code/resource_lease.py').read_text()
    assert 'GLOBAL_PROTOCOL' in lease and ".open('r')" in lease
    (WORK / 'code/resource_lease.py').write_text(lease)
    (WORK / 'sources/Panel_Inventory.json').write_text(json.dumps(ready['folds'], indent=2))
    (WORK / 'protocol/effective_protocol.json').write_text(json.dumps(dict(training_budget_seconds=1800)))
    (WORK / 'sources/adapter_provenance.json').write_text(json.dumps(dict(
        frozen_adapter_sha256=hashlib.sha256(original.encode()).hexdigest(),
        external_adapter_sha256=hashlib.sha256(adapted.encode()).hexdigest(),
        change='Enable official continuous-dose prediction AST and five observed dose endpoints; unchanged native VAE, optimizer, validation interval/stopping and training cap',
        development_exposure='The source TCDD study was used in scVIDR development; this is not a developer-blind replication',
        baseline_fairness='All compared models and baselines have the same training animals, validation animals, genes and query controls; native methods may use dose endpoints differently'), indent=2))
    status = dict(status='FORMAL_TRAINING', model='scVIDR', planned_fits=9, completed=[],
                  seeds=[11017,22039,33071], folds=3, started_unix=time.time(), test_scores_opened=False)
    path.write_text(json.dumps(status, indent=2))
    candidate = design['inherited_configurations']['scVIDR']['candidate']

    def worker(fold, seed):
        dataset = f'EVC_TCDD2022_F{fold}'
        out = WORK / 'runs/budget' / (dataset + '_scVIDR') / f'repeat_c{candidate}_s{seed}'
        out.mkdir(parents=True, exist_ok=True)
        command = [str(PYTHON), str(code), '--dataset', dataset, '--board','budget','--phase','repeat',
                   '--candidate',str(candidate),'--seed',str(seed)]
        env = os.environ.copy()
        env.update({name:'8' for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')})
        started = time.time()
        with (out / 'execution.log').open('a') as log:
            p = subprocess.Popen(command, cwd=WORK, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            (out / 'process.json').write_text(json.dumps(dict(pid=p.pid, command=command, started_unix=started)))
            code_ = p.wait()
        return dict(fold=fold, seed=seed, exit_code=code_, wall_seconds=time.time()-started,
                    status='PREDICTION_COMPLETE' if code_==0 and (out/'fit.json').exists() and (out/'predictions.npz').exists() else 'FAILED_REVIEW_REQUIRED')
    with ThreadPoolExecutor(max_workers=4) as executor:
        for f in as_completed([executor.submit(worker,fold,seed) for seed in status['seeds'] for fold in range(3)]):
            result = f.result(); status['completed'].append(result)
            path.write_text(json.dumps(status, indent=2)); print(json.dumps(result), flush=True)
    status['status'] = 'PREDICTIONS_COMPLETE' if all(r['status']=='PREDICTION_COMPLETE' for r in status['completed']) else 'REVIEW_REQUIRED'
    path.write_text(json.dumps(status, indent=2))
    if status['status']=='PREDICTIONS_COMPLETE':
        subprocess.run([str(PYTHON),str(ROOT/'code/score_tcdd_scvidr.py')],cwd=ROOT,check=True)


if __name__ == '__main__':
    main()
