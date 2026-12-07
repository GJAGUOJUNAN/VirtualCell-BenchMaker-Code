import json,os,signal,subprocess,time,shutil,hashlib
from pathlib import Path
F=Path(__file__).resolve().parents[1];st=json.loads((F/'CRISP_Queue_Status.json').read_text());pid=st['pid']
try:argv=Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0')
except OSError:argv=[]
assert not argv or str(F/'code/crisp_queue_v5.py') in argv
archive=F/'protocol'/('crisp_validation_identity_fix_'+str(time.time_ns()));archive.mkdir();(archive/'previous_queue.json').write_text(json.dumps(st,indent=2));files=[]
for trial in (F/'runs').glob('*/D007_CRISP/hpo*'):
 if (trial/'fit.json').exists():continue
 dest=archive/trial.parent.parent.name/trial.name;dest.mkdir(parents=True,exist_ok=True)
 for p in trial.iterdir():
  if p.is_file():shutil.copy2(p,dest/p.name);files.append(dict(source=str(p),archive=str(dest/p.name),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
if argv:os.kill(pid,signal.SIGTERM)
env=os.environ.copy();env['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
with (F/'logs/CRISP_queue_v6.log').open('a') as log:c=subprocess.Popen(['python3',str(F/'code/crisp_queue_v6.py'),'CRISP'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(archive/'receipt.json').write_text(json.dumps(dict(old_pid=pid,new_pid=c.pid,archived_failed_files=files,all_completed_fits_reused=True,fix='Include frozen validation condition identities in frozen descriptor lookup; no validation expression used for fitting,no test expression access. D007 missing dasatinib+panobinostat caused native prediction KeyError.'),indent=2));print('CRISP_VALIDATION_IDENTITY_FIXED_QUEUE',c.pid)
