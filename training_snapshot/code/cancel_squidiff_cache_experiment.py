"""User-requested cancellation of the separate cache probe only; preserve all formal jobs/history."""
import json,os,signal,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];launchpath=F/'protocol/Squidiff_exact_inference_cache_probe_launch.json';r=dict(status='EXPERIMENT_CANCELLED_BY_USER_MAINLINE_UNCHANGED',formal_training_interrupted=False,optimization_deployed=False,checked_unix=time.time())
if launchpath.exists():
 launch=json.loads(launchpath.read_text());pid=int(launch['pid']);expected=str(F/'code/probe_squidiff_exact_inference_cache_v1.py');assert launch['script']==expected
 proc=Path('/proc',str(pid));cmdpath=proc/'cmdline'
 if cmdpath.exists():
  argv=cmdpath.read_bytes().decode().split('\0');assert expected in argv,'PID no longer identifies the experimental probe; refuse termination'
  os.kill(pid,signal.SIGTERM)
  for _ in range(30):
   if not cmdpath.exists() or not cmdpath.read_bytes():break
   time.sleep(.1)
  assert not cmdpath.exists() or not cmdpath.read_bytes(),'Probe has not exited; formal processes untouched'
  r.update(experimental_probe_pid=pid,probe_terminated=True)
 else:r.update(experimental_probe_pid=pid,probe_already_exited=True)
else:r['probe_launch_receipt_absent']=True
statuspath=F/'protocol/Squidiff_exact_inference_cache_probe_status.json'
if statuspath.exists():r['last_experimental_status']=json.loads(statuspath.read_text())
out=F/'protocol'/('Squidiff_cache_experiment_cancelled_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'.json');out.write_text(json.dumps(r,indent=2));print(json.dumps(dict(status=r['status'],probe_pid=r.get('experimental_probe_pid'),terminated=r.get('probe_terminated',False),optimization_deployed=False,receipt=str(out))))
