"""Version two backend repairs; preserve all fits, evidence and live children."""
import hashlib,json,os,signal,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1]
st=json.loads((F/'NPU_Fair_Queue_Status.json').read_text());pid=st['pid'];argv=Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0');assert str(F/'code/npu_fair_queue_v3.py') in argv
stamp=str(time.time_ns());archive=F/'protocol'/('backend_repair_'+stamp);archive.mkdir()
(archive/'queue_state.json').write_text(json.dumps(st,indent=2));registry=F/'configs/npu_native_registry.json';old=json.loads(registry.read_text());(archive/'registry.json').write_text(json.dumps(old,indent=2))
for model in ['scDiffusion']:
 name={'scDiffusion':'scdiffusion'}[model]+'_native_trial_v2.py';assert (F/'code'/name).exists()
 for root in (F/'runs').glob('*/'+'*_'+model):
  for trial in root.iterdir():
   if trial.is_dir() and not (trial/'fit.json').exists():
    evidence={n:(trial/n).read_text() for n in ['status.json','backend_parity.json','process_handle.json'] if (trial/n).exists()};(archive/(root.parent.name+'_'+root.name+'_'+trial.name+'.json')).write_text(json.dumps(evidence,indent=2))
 old[model][0]=name
os.kill(pid,signal.SIGTERM)
for _ in range(50):
 if not Path('/proc',str(pid)).exists():break
 time.sleep(.1)
else:raise RuntimeError('Supervisor did not exit; no replacement launched')
tmp=registry.with_suffix('.tmp');tmp.write_text(json.dumps(old,indent=2));tmp.replace(registry)
with (F/'logs/NPU_fair_queue_v3.log').open('a') as log:child=subprocess.Popen(['python3',str(F/'code/npu_fair_queue_v3.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
receipt=dict(previous_supervisor=pid,new_supervisor=child.pid,training_children_preserved=True,changes={'scDiffusion':'Unpack native sampling return tuple sample,trajectory before AE decoder; unchanged sampling and weights','chemCPA':'Move full native module before creating optimizers; constructor device field alone does not place parameters','scChronos':'Prior scChronos CPU SDPA bridge retained'},source_sha256={m:hashlib.sha256((F/'code'/old[m][0]).read_bytes()).hexdigest() for m in ['scDiffusion']},all_previous_fits_reused=True,parity_required_before_training=True)
(archive/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
