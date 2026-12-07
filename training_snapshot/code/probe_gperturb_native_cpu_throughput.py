import ast,hashlib,importlib.util,json,os,time,types
from pathlib import Path
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='8'
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0';F=Path(__file__).resolve().parents[1];source=F/'code/gperturb_native_cpu_trial_v3.py';spec=importlib.util.spec_from_file_location('gperturb_cpu_training_probe',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);torch=m.torch;np=m.np;main=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='main');body=next(n for n in main.body if isinstance(n,ast.Try)).body;prefix=[]
for n in body:
 if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='probe' for x in n.targets):break
 if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id in ['val','query'] for x in n.targets):continue
 prefix.append(n)
e=dict(m.__dict__,a=types.SimpleNamespace(dataset='D029',seed=7128));exec(compile(ast.Module(body=prefix,type_ignores=[]),str(source),'exec'),e,e);model=e['construct']('cpu');opt=torch.optim.Adam(model.parameters(),lr=.001);x=torch.tensor(e['tr']['x']);c=e['encode'](e['tr']['label'],'cpu');dur=[]
for i in range(5):
 ids=torch.randperm(len(x)).split(100)[0];model.train();tic=time.monotonic();opt.zero_grad();loss=model.normal_loss(x[ids],c[ids],None,1.,.1,1.,.1,1.,.1);assert torch.isfinite(loss);loss.backward();opt.step()
 if i>=2:dur.append(time.monotonic()-tic)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();train=Path(e['panel']['roles']['train']['path']);assert sha(train)==e['panel']['roles']['train']['sha256'];r=dict(status='TRAINING_ONLY_NATIVE_GPERTURB_CPU_THROUGHPUT_PROBE_COMPLETE',dataset='D029',current_trial_suffix='_lease_v2',timed_updates=len(dur),warmup_updates=2,median_native_update_seconds=float(np.median(dur)),train_cells=len(x),genes=len(e['tr']['genes']),batch_size=100,cpu_resource_lease=m.GLOBAL_CPU_LEASE,cpu_source_sha256=sha(source),original_adapter_sha256=sha(F/'code/gperturb_native_trial_v2.py'),train_panel_sha256=sha(train),formal_fit_or_score_count=0,scope='Exact native1000wide4+4layer Gaussian normal_loss/Adam and unmodified stochastic operators. Frozen training expression only, no validation/test/query expression, no formal fit/checkpoint/score, no CPU/NPU equivalence claim.',checked_unix=time.time());(F/'protocol/GPerturb_native_CPU_throughput_probe.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='cpu_resource_lease'}))
