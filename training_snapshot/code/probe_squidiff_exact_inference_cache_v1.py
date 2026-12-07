"""Training-controls-only native full1000-step DDIM equivalence and speed probe; no formal trials."""
import ast,hashlib,importlib.util,json,os,resource,time,types,traceback
from pathlib import Path
F=Path(__file__).resolve().parents[1];status=F/'protocol/Squidiff_exact_inference_cache_probe_status.json'
state=dict(status='WAITING_FOR_GLOBAL_8CORE_LEASE',pid=os.getpid(),formal_fit_or_score_count=0,optimizer_updates=0)
def save(**kw):
 state.update(kw,checked_unix=time.time());tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(status)
save()
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='8'
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
try:
 source=F/'code/squidiff_native_cpu_trial_v4.py';spec=importlib.util.spec_from_file_location('squidiff_cache_probe_native',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 torch=m.torch;np=m.np;torch.set_num_threads(8);save(status='NATIVE_SETUP',cpu_resource_lease=m.GLOBAL_CPU_LEASE)
 from squidiff_exact_inference_cache_v1 import ExactSquidiffInferenceCache
 main=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='main');body=next(n for n in main.body if isinstance(n,ast.Try)).body;prefix=[]
 for n in body:
  if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='torch.manual_seed':break
  if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='val' for x in n.targets):continue
  prefix.append(n)
 e=dict(m.__dict__,a=types.SimpleNamespace(dataset='D045',seed=7128));exec(compile(ast.Module(body=prefix,type_ignores=[]),str(source),'exec'),e,e)
 torch.manual_seed(7128);ema=e['construct']('cpu');ema.eval();ar=torch.tensor(e['tr']['x'][e['controls'][:64]]);labels=sorted(set(e['labels'])-{'control'})[:2];assert len(labels)==2 and len(ar)==64 and e['diffusion'].num_timesteps==1000
 def tensor_sha(t):return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()
 initial={k:tensor_sha(v) for k,v in ema.state_dict().items()};rng=torch.get_rng_state();timings={};predictions={};calls=[0]
 def count(*unused):calls[0]+=1
 hook=ema.register_forward_hook(count)
 with torch.no_grad():
  for mode in ['baseline','cached']:
   torch.set_rng_state(rng);dur=[];output=[];save(status='NATIVE_'+mode.upper(),completed_conditions=0)
   cache=ExactSquidiffInferenceCache(ema) if mode=='cached' else None
   if cache:cache.__enter__()
   try:
    for i,label in enumerate(labels):
     condition=torch.tensor(e['encode']([label]*len(ar)));tic=time.monotonic();semantic=ema.encoder(ar,label=None,drug_dose=condition,control_feature=ar)
     prediction=e['diffusion'].ddim_sample_loop(ema,shape=(len(ar),len(e['tr']['genes'])),model_kwargs={'z_mod':semantic},device=torch.device('cpu'),clip_denoised=False)
     assert torch.isfinite(prediction).all();output.append(prediction.clone());dur.append(time.monotonic()-tic);save(completed_conditions=i+1,last_condition_seconds=dur[-1])
   finally:
    if cache:cache.__exit__(None,None,None)
   timings[mode]=dur;predictions[mode]=output
   if mode=='baseline':baseline_rng=torch.get_rng_state();assert calls[0]==2000;calls[0]=0
   else:assert calls[0]==2000 and cache.calls==2000 and cache.hits>0 and cache.checked_equal_inputs>0 and torch.equal(torch.get_rng_state(),baseline_rng)
 hook.remove();assert all(torch.equal(a,b) for a,b in zip(predictions['baseline'],predictions['cached']))
 assert initial=={k:tensor_sha(v) for k,v in ema.state_dict().items()}
 sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();train=Path(e['panel']['roles']['train']['path']);assert sha(train)==e['panel']['roles']['train']['sha256']
 r=dict(status='BITWISE_NATIVE_DDIM_PREDICTIONS_AND_RNG_EQUIVALENT',dataset='D045',timings_seconds=timings,warm_condition_speedup=timings['baseline'][1]/timings['cached'][1],measured_total_speedup=sum(timings['baseline'])/sum(timings['cached']),bitwise_equal_predictions=True,identical_rng_state=True,model_parameters_and_buffers_unchanged=True,native_model_calls_per_mode=2000,ddim_steps=1000,training_controls=64,genes=len(e['tr']['genes']),training_conditions_tested=len(labels),all_validation_conditions_retained=679,cache_hits=cache.hits,checked_identical_time_inputs=cache.checked_equal_inputs,peak_cache_bytes=cache.peak_bytes,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cpu_resource_lease=m.GLOBAL_CPU_LEASE,adapter_sha256=sha(source),native_model_sha256=sha(m.REPO/'Squidiff/MLPModel.py'),diffusion_sha256=sha(m.REPO/'Squidiff/diffusion.py'),cache_source_sha256=sha(F/'code/squidiff_exact_inference_cache_v1.py'),train_panel_sha256=sha(train),formal_fit_or_score_count=0,optimizer_updates=0,validation_or_test_rna_loaded=False,deployed=False,scope='Training-only fixed-control probe of unchanged native full1000step DDIM. Cache only deterministic time projections and identical condition-projection tensors within immutable eval/no-grad context. All native diffusion/model calls, initial noise, later RNG draws, sampler and outputs retained. No live training process patched/restarted. CPU proof only; deployment requires measured benefit and resource/source audit.',checked_unix=time.time())
 (F/'protocol/Squidiff_exact_inference_cache_probe.json').write_text(json.dumps(r,indent=2));save(status=r['status'],result='protocol/Squidiff_exact_inference_cache_probe.json');print(json.dumps({k:v for k,v in r.items() if k!='cpu_resource_lease'}))
except Exception:
 save(status='PROBE_REQUIRES_REVIEW',error=traceback.format_exc());raise
