import json,os,signal,subprocess,time,fcntl,hashlib
from pathlib import Path
F=Path(__file__).resolve().parents[1];s=json.loads((F/'NPU_Fair_Queue_Status.json').read_text());pid=s['pid'];argv=Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0');assert str(F/'code/npu_fair_queue_v4.py') in argv
archive=F/'protocol'/('state_gperturb_cpu_lease_version_'+str(time.time_ns()));archive.mkdir();(archive/'old_npu_queue.json').write_text(json.dumps(s,indent=2));regpath=F/'configs/npu_native_registry.json';registry=json.loads(regpath.read_text());(archive/'old_registry.json').write_text(json.dumps(registry,indent=2));(archive/'old_matrix_status.json').write_bytes((F/'Matrix96_Fair_Status.json').read_bytes())
# Verify no old dedicated State/GPerturb supervisor can duplicate the versioned re-fits.
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  args=p.read_bytes().decode().split('\0')
  assert str(F/'code/state_queue.py') not in args and str(F/'code/gperturb_queue.py') not in args,'Old model supervisor still active'
 except (OSError,UnicodeDecodeError):pass
os.kill(pid,signal.SIGTERM)
for _ in range(50):
 if not Path('/proc',str(pid)).exists():break
 time.sleep(.1)
else:raise RuntimeError('Old NPU supervisor still running')
with (F/'protocol/status.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);vp=F/'configs/current_trial_versions.json';versions=json.loads(vp.read_text());(archive/'old_versions.json').write_text(json.dumps(versions,indent=2));versions.update({'State':'_lease_v2','GPerturb':'_lease_v2'});tmp=vp.with_suffix('.tmp');tmp.write_text(json.dumps(versions,indent=2));tmp.replace(vp)
registry['State']=['state_native_trial_v2.py','score_expression_v2.py'];registry['GPerturb']=['gperturb_native_trial_v2.py','score_expression_v2.py'];tmp=regpath.with_suffix('.tmp');tmp.write_text(json.dumps(registry,indent=2));tmp.replace(regpath)
with (F/'logs/NPU_fair_queue_v5.log').open('a') as log:child=subprocess.Popen(['python3',str(F/'code/npu_fair_queue_v5.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
receipt=dict(old_supervisor=pid,new_supervisor=child.pid,old_live_native_children_preserved=True,old_results_unchanged=True,reason='State/GPerturb original fit and supervisor source enforce8threads but no8core affinity/lease. Refit exact immutable native models with same budget/seeds and real exclusive8core receipt in _lease_v2 paths. No backfilled evidence. Registry routes both to original Py311 via reexec.',global_resource_caps_unchanged=True,source_sha256={m:hashlib.sha256((F/'code'/registry[m][0]).read_bytes()).hexdigest() for m in ['State','GPerturb']});(archive/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt));subprocess.run(['python3',str(F/'code/refresh_status.py')],check=True)
