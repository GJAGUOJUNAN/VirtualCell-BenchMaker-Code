import json,os,signal,subprocess,time,hashlib,py_compile
from pathlib import Path
F=Path(__file__).resolve().parents[1]
for name in ['map_native_trial_v9.py','npu_fair_queue_v6.py']:py_compile.compile(str(F/'code'/name),doraise=True)
st=json.loads((F/'NPU_Fair_Queue_Status.json').read_text());pid=st['pid'];assert str(F/'code/npu_fair_queue_v5.py') in Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0')
reg=F/'configs/npu_native_registry.json';registry=json.loads(reg.read_text());assert registry['MAP'][0]=='map_native_trial_v8.py'
out=F/'protocol'/('map_validation_identity_fix_'+str(time.time_ns()));out.mkdir();(out/'old_queue.json').write_text(json.dumps(st,indent=2));(out/'old_registry.json').write_bytes(reg.read_bytes())
# Only terminate supervisor. All native training children remain and are adopted.
os.kill(pid,signal.SIGTERM)
for _ in range(50):
 if not Path('/proc',str(pid)).exists():break
 time.sleep(.1)
else:raise RuntimeError('Supervisor still live')
registry['MAP'][0]='map_native_trial_v9.py';tmp=reg.with_suffix('.tmp');tmp.write_text(json.dumps(registry,indent=2));tmp.replace(reg)
with (F/'logs/NPU_fair_queue_v6.log').open('a') as log:child=subprocess.Popen(['python3',str(F/'code/npu_fair_queue_v6.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
receipt=dict(old_supervisor=pid,new_supervisor=child.pid,live_children_preserved=True,completed_artifacts_preserved=True,change='Extend existing MAP native drug descriptor lookup to frozen validation label identities, excluding control. No validation RNA fitted; unchanged native KG molecule mean,head,loss,cache,budget,seeds and gates. Archive failed MAP trial files before retry.',adapter_sha256=hashlib.sha256((F/'code/map_native_trial_v9.py').read_bytes()).hexdigest())
(out/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
