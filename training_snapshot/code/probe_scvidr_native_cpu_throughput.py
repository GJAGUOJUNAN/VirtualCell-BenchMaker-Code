import importlib.util,json,os,time,hashlib
from pathlib import Path
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='8'
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0';F=Path(__file__).resolve().parents[1];source=F/'code/scvidr_native_cpu_trial_v3.py';spec=importlib.util.spec_from_file_location('scvidr_training_only_cpu_probe',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);torch=m.torch;np=m.np;torch.set_num_threads(8);torch.manual_seed(7128);np.random.seed(7128)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']=='D054');p=Path(panel['roles']['train']['path']);assert sha(p)==panel['roles']['train']['sha256']
with np.load(p,allow_pickle=False) as z:x=torch.tensor(z['x']);genes=len(z['genes'])
model=m.module('cpu',genes);model.train();opt=torch.optim.Adam(model.parameters(),lr=.001,eps=.01,weight_decay=1e-6);durations=[]
for step in range(25):
 ids=torch.randperm(len(x))[:128];tic=time.monotonic();opt.zero_grad();inf=model.inference(x[ids]);gen=model.generative(inf['z']);loss=model.loss({'X':x[ids]},inf,gen).loss;assert torch.isfinite(loss);loss.backward();opt.step()
 if step>=5:durations.append(time.monotonic()-tic)
r=dict(status='TRAINING_ONLY_NATIVE_SCVIDR_CPU_THROUGHPUT_PROBE_COMPLETE',dataset='D054',cpu_timed_steps=len(durations),native_training_batch_size=min(128,len(x)),train_cells=len(x),genes=genes,cpu_median_native_update_seconds=float(np.median(durations)),cpu_resource_lease=m.GLOBAL_CPU_LEASE,cpu_source_sha256=sha(source),original_adapter_sha256=sha(F/'code/scvidr_native_trial.py'),train_panel_sha256=sha(p),formal_training_or_scoring_count=0,scope='Native full800/100 VAE reconstruction/KL/Adam eps.01/weight_decay1e-6, training-only technical capacity probe. No validation or test expression, formal HPO, checkpoint or scoring. No CPU/NPU speed-equivalence or quality-selection claim.',checked_unix=time.time());(F/'protocol/scVIDR_native_CPU_throughput_probe.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='cpu_resource_lease'}))
