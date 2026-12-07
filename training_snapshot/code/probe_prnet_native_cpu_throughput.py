import ast,hashlib,importlib.util,json,math,os,sys,time,types
from pathlib import Path
from resource_lease import acquire_cpu_block
lease,lock=acquire_cpu_block(8)
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='8'
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import numpy as np,torch
from torch import nn
from torch.autograd import Variable
from torch.nn import functional as TF
F=Path(__file__).resolve().parents[1];E=Path('/home/gja/最终版_Benchmark_运行环境');REPO=E/'models/repos/PRnet/repo';sys.path.append(str(E/'envs/vc_prnet/lib/python3.10/site-packages'))
from rdkit import Chem
from rdkit.Chem import AllChem
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();torch.set_num_threads(8);torch.manual_seed(7128);np.random.seed(7128)
spec=importlib.util.spec_from_file_location('prnet_cpu_throughput_native',REPO/'models/PRnet.py');native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
scope=dict(torch=torch,nn=nn,math=math,Variable=Variable,Chem=Chem,AllChem=AllChem,np=np)
tree=ast.parse((REPO/'trainer/PRnetTrainer.py').read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PRnetTrainer');functions=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ['make_noise','weight_init']];functions += [n for n in ast.parse((REPO/'data/_utils.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='Drug_dose_encoder'];exec(compile(ast.Module(body=functions,type_ignores=[]),'original_native_helpers','exec'),scope)
panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']=='D054');path=Path(panel['roles']['train']['path']);assert sha(path)==panel['roles']['train']['sha256']
with np.load(path,allow_pickle=False) as z:tr=dict(z)
chemfile=Path('/data/gja/最终版_Benchmark/14_Priority96_Real_Runs_v1/additional_data/D054/combined_chemical_provenance.json');smiles={r['compound'].lower():r['embedding_smiles'] for r in json.loads(chemfile.read_text())};dose=1.;a=types.SimpleNamespace(dataset='D054');source=F/'code/prnet_native_trial.py';main=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='main');trybody=next(n for n in main.body if isinstance(n,ast.Try)).body
funcs=[n for n in trybody if isinstance(n,ast.FunctionDef) and n.name in ['encode','construct','objective']];criterion=nn.GaussianNLLLoss();env=dict(globals());exec(compile(ast.Module(body=funcs,type_ignores=[]),'exact_adapter_native_functions','exec'),env)
features={s:env['encode'](s) for s in set(map(str,tr['label']))};treated=np.flatnonzero(tr['label']!='control');controls=np.flatnonzero(tr['label']=='control');groups=tr['group'].astype(str);first={}
for g in set(groups[treated]):
 ids=controls[groups[controls]==g];assert len(ids);first[g]=int(ids[0])
xx=tr['x'][[first[groups[i]] for i in treated]];yy=tr['x'][treated];cc=np.stack([features[str(s)] for s in tr['label'][treated]]);model=env['construct']('cpu');model.train();opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-8);noise_owner=types.SimpleNamespace(device=torch.device('cpu'));durations=[]
for step in range(30):
 ids=torch.randperm(len(xx))[:512];x=torch.tensor(xx[ids]);y=torch.tensor(yy[ids]);c=torch.tensor(cc[ids]);tic=time.monotonic();opt.zero_grad();noise=scope['make_noise'](noise_owner,len(ids),10);loss=env['objective'](model,x,c,noise,y);assert torch.isfinite(loss);loss.backward();opt.step();seconds=time.monotonic()-tic
 if step>=5:durations.append(seconds)
old=[];cohorts=[]
for pair in (F/'runs/best').glob('*_PRnet'):
 hpo=[];reps=[]
 for p in pair.glob('*/fit.json'):
  f=json.loads(p.read_text());record=dict(path=str(p),phase='hpo' if p.parent.name.startswith('hpo') else 'repeat',seed=f['seed'],candidate=f['candidate'],steps=f['steps'],stop_reason=f['stop_reason'],training_seconds=f['training_seconds'])
  (hpo if record['phase']=='hpo' else reps).append(record)
  if f['steps']>0:old.append(f['training_seconds']/f['steps'])
 cohorts.append(dict(pair=pair.name,hpo=hpo,repeats=reps))
r=dict(status='TRAINING_ONLY_NATIVE_PRNET_CPU_THROUGHPUT_PROBE_COMPLETE',dataset='D054',formal_training_or_scoring_count=0,cpu_timed_steps=len(durations),native_batch_max512=min(512,len(xx)),cpu_median_native_update_seconds=float(np.median(durations)),historical_npu_reported_median_train_seconds_per_step=float(np.median(old)) if old else None,source_adapter_sha256=sha(source),native_model_sha256=sha(REPO/'models/PRnet.py'),native_trainer_sha256=sha(REPO/'trainer/PRnetTrainer.py'),train_panel_sha256=sha(path),cpu_resource_lease=lease,cohorts=cohorts,scope='Training-only technical throughput/availability probe, exact native PGM/GUSS/noise/initialization/Adam/batch limit; no validation or test expression read, no formal checkpoint/HPO/prediction/score. Historical NPU timings are descriptive and not matched hardware equivalence or quality evidence.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/PRnet_native_CPU_throughput_probe.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['cohorts','cpu_resource_lease']}));print(json.dumps([dict(pair=x['pair'],hpo=len(x['hpo']),repeats=len(x['repeats']),stops=[f['stop_reason'] for f in x['hpo']]) for x in cohorts]))
