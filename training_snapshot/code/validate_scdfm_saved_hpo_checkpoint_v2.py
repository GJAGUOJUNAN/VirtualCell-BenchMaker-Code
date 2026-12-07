"""Evaluate a saved HPO checkpoint with the unchanged native frozen-validation function."""
import argparse,ast,fcntl,hashlib,importlib.util,json,math,os,tempfile,time,types
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('trial',type=Path);a=ap.parse_args();out=a.trial.resolve();F=Path(__file__).resolve().parents[1]
assert out.parent.parent.parent==F/'runs' and out.parent.parent.name in ['best','budget'] and out.parent.name.endswith('_scDFM') and out.name.startswith('hpo_') and out.name.endswith('_trainclock_v3')
lock=(out/'postbudget_native_validation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();receipt=out/'postbudget_native_validation.json';fitpath=out/'fit.json';fit=json.loads(fitpath.read_text());fitsha=sha(fitpath)
assert fit['phase']=='hpo' and fit['best_validation_mse'] is None and fit['steps']>0
if receipt.exists():
 r=json.loads(receipt.read_text());assert r['fit_sha256']==fitsha and r['status']=='FROZEN_NATIVE_SAVED_HPO_VALIDATION_COMPLETE';print(json.dumps(r));raise SystemExit
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='8'
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0';source=F/'code/scdfm_native_cpu_trial_v4.py';spec=importlib.util.spec_from_file_location('scdfm_saved_validation_native',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
torch=m.torch;torch.set_num_threads(8);torch.backends.mha.set_fastpath_enabled(False);assert fit['adapter_sha256']==sha(source)
statuspath=out/'postbudget_native_validation_status.json'
state=dict(model='scDFM',dataset=fit['dataset'],pid=os.getpid(),card=None,steps=0,supplemental_checkpoint_steps=fit['steps'],status='FROZEN_NATIVE_HPO_VALIDATION',cpu_resource_lease=m.GLOBAL_CPU_LEASE,fit_sha256=fitsha,extra_optimizer_steps=0)
statuspath.write_text(json.dumps(state,indent=2))
gate=out/'backend_parity.json';assert json.loads(gate.read_text())['status']=='NATIVE_SCDFM_CPU_ORIGIN_FLOW_MMD_GRADIENT_PASS'
main=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='main');body=next(n for n in main.body if isinstance(n,ast.Try)).body;prefix=[]
for n in body:
 if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='torch.manual_seed':break
 prefix.append(n)
checkpoint=out/'last_checkpoint.pt';checkpointsha=sha(checkpoint);start=time.monotonic();(F/'runtime/probes').mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(prefix='scdfm_saved_hpo_validation_',dir=F/'runtime/probes') as temp:
 e=dict(m.__dict__,a=types.SimpleNamespace(dataset=fit['dataset'],seed=fit['seed']),out=Path(temp));exec(compile(ast.Module(body=prefix,type_ignores=[]),str(source),'exec'),e,e)
 assert torch.equal(torch.load(e['maskpath'],weights_only=True),torch.load(out/'native_training_coexpression_mask.pt',weights_only=True))
 for role in ['train','val']:assert sha(Path(e['panel']['roles'][role]['path']))==e['panel']['roles'][role]['sha256']
 assert e['panel']['roles']['val']['rows']>0
 model=e['construct']('cpu');model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True));e.update(model=model,dev='cpu');e['native_scope'].update(gene_ids=e['gene_ids'],device='cpu')
 defs=[n for n in body if isinstance(n,ast.FunctionDef) and n.name in ['predict','validate']];assert {n.name for n in defs}=={'predict','validate'}
 exec(compile(ast.Module(body=defs,type_ignores=[]),str(source),'exec'),e,e);value=e['validate']();assert value is not None and math.isfinite(value)
 validation_function_sha=hashlib.sha256(ast.dump(ast.Module(body=defs,type_ignores=[]),include_attributes=False).encode()).hexdigest()
 assert sha(fitpath)==fitsha and sha(checkpoint)==checkpointsha
 r=dict(status='FROZEN_NATIVE_SAVED_HPO_VALIDATION_COMPLETE',dataset=fit['dataset'],candidate=fit['candidate'],seed=fit['seed'],steps=fit['steps'],validation_mean_rna_mse=value,fit_sha256=fitsha,checkpoint_sha256=checkpointsha,checkpoint='last_checkpoint.pt',adapter_sha256=sha(source),native_training_source_sha256=fit['training_source_sha256'],native_validation_ast_sha256=validation_function_sha,gate_sha256=sha(gate),train_panel_sha256=e['panel']['roles']['train']['sha256'],validation_panel_sha256=e['panel']['roles']['val']['sha256'],validation_condition_count=len(set(map(str,e['val']['label']))-{'control'}),native_sampler='Unchanged native20pointRK4/full frozen validation labels and truth cells/first64 controls',validation_seconds=time.monotonic()-start,cpu_resource_lease=m.GLOBAL_CPU_LEASE,extra_optimizer_steps=0,test_expression_loaded=False,formal_fit_modified=False,budget_final_acceptance=False,scope='Repair missing HPO validation when frozen training cap was reached before the first scheduled validation. Existing last checkpoint only; unchanged native predict/validate AST and fixed validation RNG77129. No training/checkpoint replacement, test input, endpoint reduction or budget waiver. Supplemental validation cost separately disclosed; original timing/fit and pending budget review retained.',checked_unix=time.time())
 with receipt.open('x') as f:json.dump(r,f,indent=2)
 state.update(status='FROZEN_NATIVE_HPO_VALIDATION_COMPLETE',validation_seconds=r['validation_seconds']);statuspath.write_text(json.dumps(state,indent=2))
 print(json.dumps({k:v for k,v in r.items() if k!='cpu_resource_lease'}))
