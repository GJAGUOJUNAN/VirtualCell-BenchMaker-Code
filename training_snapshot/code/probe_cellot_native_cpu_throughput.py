"""Technical CPU throughput probe on frozen training data only; no benchmark fit/score."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='8'
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
from resource_lease import acquire_cpu_block
lease,lock=acquire_cpu_block(8)
import ast,importlib.util,json,time,hashlib,statistics
from pathlib import Path
import numpy as np,torch,yaml
F=Path(__file__).resolve().parents[1];repo=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/CellOT/repo');torch.set_num_threads(8);torch.manual_seed(44089)
spec=importlib.util.spec_from_file_location('native_cellot_cpu_probe',repo/'cellot/networks/icnns.py');native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native);tree=ast.parse((repo/'cellot/models/cellot.py').read_text());scope={'torch':torch};exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['compute_loss_f','compute_loss_g']],type_ignores=[]),str(repo/'cellot/models/cellot.py'),'exec'),scope);loss_f,loss_g=scope['compute_loss_f'],scope['compute_loss_g']
panel=next(p for p in json.loads((F/'sources/Panel_Inventory.json').read_text()) if p['dataset']=='D048')
with np.load(panel['roles']['train']['path'],allow_pickle=False) as z:x=z['x'];labels=z['label'];genes=z['genes']
source=torch.tensor(x[labels=='control']);condition=sorted(set(map(str,labels))-{'control'})[0];target=torch.tensor(x[labels==condition]);official=yaml.safe_load((repo/'configs/models/cellot.yaml').read_text())
def init(w):return torch.nn.init.uniform_(w,b=.1)
cfg=dict(input_dim=len(genes),hidden_units=official['model']['hidden_units'],softplus_W_kernels=False,kernel_init_fxn=init);f=native.ICNN(**cfg);g=native.ICNN(**cfg,fnorm_penalty=official['model']['g']['fnorm_penalty']);of=torch.optim.Adam(f.parameters(),lr=official['optim']['lr'],betas=(.5,.9),weight_decay=0);og=torch.optim.Adam(g.parameters(),lr=official['optim']['lr'],betas=(.5,.9),weight_decay=0);times=[]
for i in range(30):
 tic=time.monotonic();y=target[torch.randint(len(target),(64,))]
 for inner in range(10):
  a=source[torch.randint(len(source),(64,))].detach().requires_grad_();og.zero_grad();gl=loss_g(f,g,a).mean()+g.penalize_w();assert torch.isfinite(gl);gl.backward();og.step()
 a=source[torch.randint(len(source),(64,))].detach().requires_grad_();of.zero_grad();fl=loss_f(f,g,a,y).mean();assert torch.isfinite(fl);fl.backward();of.step();f.clamp_w();times.append(time.monotonic()-tic)
ref=json.loads((F/'runs/best/D048_CellOT/hpo_c0_s44089/fit.json').read_text());steady=statistics.median(times[5:]);npu=ref['training_seconds']/ref['steps'];r=dict(status='NATIVE_CPU_THROUGHPUT_TECHNICAL_PROBE_COMPLETED',dataset='D048',cpu_resource_lease=lease,actual_outer_iterations=30,native_g_updates=300,native_f_updates=30,native_batch_size=64,cpu_steady_median_seconds_per_outer_iteration=steady,reference_completed_npu_fit_seconds_per_outer_iteration=npu,estimated_cpu_speed_ratio=npu/steady,reference_path=str(F/'runs/best/D048_CellOT/hpo_c0_s44089/fit.json'),native_source_sha256={name:hashlib.sha256((repo/name).read_bytes()).hexdigest() for name in ['cellot/models/cellot.py','cellot/networks/icnns.py','configs/models/cellot.yaml']},scope='Actual unchanged native CellOT 10g+1f/Adam/clamp/penalty on real frozen training cells. Warmup CPU median vs historical full-fit native NPU training/step; indicative throughput only, not simultaneous hardware comparison, prediction/parity validation or accepted HPO. No test data, scores, saved weights or backend migration.',checked_unix=time.time());(F/'protocol/CellOT_native_CPU_throughput_probe.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
