import os,json,signal,subprocess,fcntl,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];statepath=F/'CellOracle_Queue_Status.json';state=json.loads(statepath.read_text()) if statepath.exists() else {};pid=state.get('pid');argv=[]
try:argv=Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0')
except OSError:pass
assert not argv or str(F/'code/celloracle_queue.py') in argv
out=F/'protocol'/('celloracle_cpu_lease_version_'+str(time.time_ns()));out.mkdir();(out/'old_queue.json').write_text(json.dumps(state,indent=2));(out/'old_matrix_status.json').write_bytes((F/'Matrix96_Fair_Status.json').read_bytes())
if argv:os.kill(pid,signal.SIGTERM)
with (F/'protocol/status.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);path=F/'configs/current_trial_versions.json';versions=json.loads(path.read_text());(out/'old_versions.json').write_text(json.dumps(versions,indent=2));versions['CellOracle']='_lease_v2';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(versions,indent=2));tmp.replace(path)
env=os.environ.copy();env['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
with (F/'logs/CellOracle_native_CPU_lease_v2_queue.log').open('a') as log:child=subprocess.Popen(['python3',str(F/'code/celloracle_queue_v2.py'),'CellOracle'],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
receipt=dict(new_pid=child.pid,old_prediction_weight_score_files_untouched=True,reason='Original CellOracle fits lack exclusive8-core lease; new immutable version records real lease and repeats same native train/validation selection. No metadata backfill or scientific method changes.',current_suffix='_lease_v2');(out/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt));subprocess.run(['python3',str(F/'code/refresh_status.py')],check=True)
