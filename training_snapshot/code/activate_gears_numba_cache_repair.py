import hashlib,json,os,signal,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());root=F/'protocol'/('GEARS_numba_import_cache_repair_'+stamp);root.mkdir();oldpath=F/'GEARS_Queue_Status.json';old=json.loads(oldpath.read_text());(root/'previous_queue_status.json').write_text(json.dumps(old,indent=2));pid=old['pid'];assert b'gears_cpu_best_queue_v1.py' in Path('/proc',str(pid),'cmdline').read_bytes();before=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  av=p.read_bytes().decode().split('\0')
  if any(str(F/'code') in x and 'native' in x and 'trial' in x for x in av):before.append(dict(pid=int(p.parent.name),argv=av))
 except (OSError,UnicodeDecodeError):pass
os.kill(pid,signal.SIGTERM)
for _ in range(50):
 if not Path('/proc',str(pid),'cmdline').exists():break
 time.sleep(.1)
assert not Path('/proc',str(pid),'cmdline').exists();scopepath=F/'configs/native_cpu_owned_scopes.json';scopes=json.loads(scopepath.read_text());(root/'previous_scopes.json').write_text(json.dumps(scopes,indent=2));next(x for x in scopes['scopes'] if x['model']=='GEARS')['owner']='gears_cpu_best_queue_v2.py';tmp=scopepath.with_suffix('.tmp');tmp.write_text(json.dumps(scopes,indent=2));tmp.replace(scopepath)
with (F/'logs/GEARS_CPU_best_queue_v2.log').open('a') as log:child=subprocess.Popen(['python3',str(F/'code/gears_cpu_best_queue_v2.py'),'GEARS'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
unchanged=[];finished=[]
for r in before:
 try:assert Path('/proc',str(r['pid']),'cmdline').read_bytes().decode().split('\0')==r['argv'];unchanged.append(r['pid'])
 except FileNotFoundError:finished.append(r['pid'])
r=dict(status='GEARS_IMPORT_ONLY_NUMBA_CACHE_ISOLATED_QUEUE_ADOPTION_ACTIVATED',previous_queue_pid=pid,new_queue_pid=child.pid,preserved_native_child_pids=unchanged,naturally_exited_native_pids=finished,failed_import_errors_preserved=old.get('errors',[]),cpu_adapter_sha256=hashlib.sha256((F/'code/gears_native_cpu_trial_v2.py').read_bytes()).hexdigest(),scope='Only launcher NUMBA_CACHE_DIR changed to task-specific clean namespaces; exact native adapter/gates/loss/optimizer unchanged. Original import failures and partial artifacts preserved; existing training children adopted, never interrupted. Diagnosis remains subject to actual rerun success.',checked_unix=time.time());(root/'receipt.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
