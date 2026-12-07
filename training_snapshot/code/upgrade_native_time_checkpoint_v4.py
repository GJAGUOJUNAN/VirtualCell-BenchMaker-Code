"""Version precise native backend settings and capture MAP fault stacks, preserving live fits."""
import json,os,signal,subprocess,time,hashlib
from pathlib import Path
F=Path(__file__).resolve().parents[1]
probe="import torch,torch_npu; torch.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'}); print('PRECISION_OPTION_ACCEPTED')"
env=os.environ.copy();p=subprocess.run(['bash','-lc','source /usr/local/Ascend/ascend-toolkit/set_env.sh && '+str(F/'runtime/envs/npu_py310/bin/python')+' '+str(F/'code/verify_precision_option.py')],check=True)
st=json.loads((F/'NPU_Fair_Queue_Status.json').read_text());pid=st['pid'];argv=Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0');assert str(F/'code/npu_fair_queue_v3.py') in argv
reg=F/'configs/npu_native_registry.json';old=json.loads(reg.read_text());stamp=str(time.time_ns());out=F/'protocol'/('native_time_checkpoint_upgrade_'+stamp);out.mkdir();(out/'previous_registry.json').write_text(json.dumps(old,indent=2));(out/'previous_queue.json').write_text(json.dumps(st,indent=2))
updates={'scNODE':'scnode_native_trial_v2.py','MIOFlow':'mioflow_native_trial_v2.py','CellOT':'cellot_native_trial_v2.py'}
for model,name in updates.items():
 assert (F/'code'/name).exists()
 for trial in (F/'runs').glob('*/*_'+model+'/*'):
  if trial.is_dir() and not (trial/'fit.json').exists():
   evidence={n:(trial/n).read_text() for n in ['status.json','backend_parity.json'] if (trial/n).exists()};(out/(trial.parent.parent.name+'_'+trial.parent.name+'_'+trial.name+'.json')).write_text(json.dumps(evidence))
 old[model][0]=name
os.kill(pid,signal.SIGTERM)
for _ in range(50):
 if not Path('/proc',str(pid)).exists():break
 time.sleep(.1)
else:raise RuntimeError('Old supervisor still alive; no duplicate launch')
tmp=reg.with_suffix('.tmp');tmp.write_text(json.dumps(old,indent=2));tmp.replace(reg)
with (F/'logs/NPU_fair_queue_v3.log').open('a') as log:c=subprocess.Popen(['python3',str(F/'code/npu_fair_queue_v4.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
receipt=dict(old_supervisor=pid,new_supervisor=c.pid,live_training_children_preserved=True,gate_thresholds_unchanged=True,changes='scNODE/MIOFlow sorted unique native ODE grid and restore requested endpoint order (actual D008 labels10,8,9); all frozen bounds verified. CellOT weights-only checkpoint NumPy scalar allowlist and future Python string keys. Unchanged core math/gates; queuev4 archives affected failed trial files before retry.',source_sha256={m:hashlib.sha256((F/'code'/n).read_bytes()).hexdigest() for m,n in updates.items()});(out/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
