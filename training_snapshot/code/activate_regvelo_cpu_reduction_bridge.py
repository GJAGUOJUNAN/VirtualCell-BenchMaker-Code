import hashlib,json,os,signal,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];p=F/'NPU_Fair_Queue_Status.json';previous=json.loads(p.read_text());pid=previous['pid'];argv=Path('/proc',str(pid),'cmdline').read_bytes().decode().strip('\0').split('\0');assert str(F/'code/npu_fair_queue_v2.py') in argv
assert not any((F/'runs').glob('*/*_RegVelo/*/fit.json')),'Review existing RegVelo fits before backend revision'
os.kill(pid,signal.SIGTERM)
registry=F/'configs/npu_native_registry.json';data=json.loads(registry.read_text());assert data['RegVelo']==['regvelo_native_trial.py','score_expression_v2.py'];data['RegVelo']=['regvelo_native_trial_v2.py','score_expression_v2.py'];tmp=registry.with_suffix('.json.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(registry)
receipt=dict(previous_queue_state=previous,old_supervisor_pid=pid,reason='Observed zero-initialized native GRN:CPU/NPU equal forward loss but mismatched Pearson-constraint gradients. Exact native CPU float32 Pearson operation with autograd transfer; all native initialization,epsilon,loss,prior,training/test data unchanged.',native_training_children_preserved=True,old_adapter_sha256=hashlib.sha256((F/'code/regvelo_native_trial.py').read_bytes()).hexdigest(),new_adapter_sha256=hashlib.sha256((F/'code/regvelo_native_trial_v2.py').read_bytes()).hexdigest())
(F/'protocol'/('regvelo_native_CPU_reduction_bridge_'+str(time.time_ns())+'.json')).write_text(json.dumps(receipt,indent=2));time.sleep(.2)
with (F/'logs/NPU_fair_queue_v3.log').open('a') as log:child=subprocess.Popen(['python3',str(F/'code/npu_fair_queue_v3.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('REGVELO_CPU_REDUCTION_BRIDGE_QUEUED',child.pid,'all original native children preserved')
