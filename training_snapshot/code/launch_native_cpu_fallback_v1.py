import os,json,signal,subprocess,time,hashlib
from pathlib import Path
F=Path(__file__).resolve().parents[1];state=json.loads((F/'NPU_Fair_Queue_Status.json').read_text());pid=state['pid'];argv=Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0');assert str(F/'code/npu_fair_queue_v3.py') in argv
reg=F/'configs/npu_native_registry.json';registry=json.loads(reg.read_text());out=F/'protocol'/('native_cpu_fallback_'+str(time.time_ns()));out.mkdir();(out/'previous_registry.json').write_text(json.dumps(registry,indent=2));(out/'previous_npu_queue.json').write_text(json.dumps(state,indent=2))
for model in ['chemCPA','TIGON']:registry.pop(model,None)
os.kill(pid,signal.SIGTERM)
for _ in range(50):
 if not Path('/proc',str(pid)).exists():break
 time.sleep(.1)
else:raise RuntimeError('Old supervisor not exited')
tmp=reg.with_suffix('.tmp');tmp.write_text(json.dumps(registry,indent=2));tmp.replace(reg)
receipt=dict(reason='Unchanged native NPU parity fails. Execute exact native CPU math instead of loosening acceptance; resource/efficiency backend disclosed.',training_children_preserved=True,completed_fits_reused=True,gate_thresholds_unchanged=True,pids={})
with (F/'logs/NPU_fair_queue_v3.log').open('a') as log:c=subprocess.Popen(['python3',str(F/'code/npu_fair_queue_v3.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True);receipt['pids']['NPU']=c.pid
for model,stem in [('chemCPA','chemcpa'),('TIGON','tigon')]:
 script=F/'code'/(stem+'_cpu_queue_v1.py')
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   if str(script) in p.read_bytes().decode().split('\0'):raise RuntimeError('Existing CPU queue '+model)
  except (OSError,UnicodeDecodeError):pass
 env=os.environ.copy();env['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
 with (F/'logs'/(model+'_native_CPU_queue.log')).open('a') as log:c=subprocess.Popen(['python3',str(script),model],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);receipt['pids'][model]=c.pid
 receipt[model+'_adapter_sha256']=hashlib.sha256((F/'code'/(stem+'_native_cpu_trial_v1.py')).read_bytes()).hexdigest()
(out/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
