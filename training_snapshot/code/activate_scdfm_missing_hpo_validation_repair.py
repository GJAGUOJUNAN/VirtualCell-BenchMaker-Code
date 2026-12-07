import hashlib,json,os,shutil,signal,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];os.sched_setaffinity(0,set(range(128)));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();oldpath=F/'scDFM_Queue_Status.json';old=json.loads(oldpath.read_text());pid=old['pid'];assert b'scdfm_cpu_best_queue_v2.py' in Path('/proc',str(pid),'cmdline').read_bytes()
assert any(x.get('dataset')=='D029' and 'validation' in x.get('error','') for x in old['errors'])
stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());backup=F/'protocol'/('scdfm_missing_hpo_validation_repair_'+stamp);backup.mkdir();shutil.copy2(oldpath,backup/oldpath.name)
before=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  av=p.read_bytes().decode().split('\0');assert not any(str(F/'code/score_') in x for x in av),'Scorer live; defer handoff'
  if any(str(F/'code') in x and 'native' in x and 'trial' in x for x in av):before.append(dict(pid=int(p.parent.name),cmdline=av))
 except (OSError,UnicodeDecodeError):pass
fits=[dict(path=str(p),sha256=sha(p)) for p in (F/'runs').glob('*/*_scDFM/*/fit.json')];(backup/'original_fits.json').write_text(json.dumps(fits,indent=2))
source=F/'code/scdfm_native_cpu_trial_v4.py';digest=sha(source);assert digest=='df05698a35c6c77663df2270402f3f706a16882f6afbb74f88157eb7b06c0b12'
os.kill(pid,signal.SIGTERM)
for _ in range(50):
 if not Path('/proc',str(pid),'cmdline').exists():break
 time.sleep(.1)
assert not Path('/proc',str(pid),'cmdline').exists()
for r in before:assert Path('/proc',str(r['pid']),'cmdline').read_bytes().decode().split('\0')==r['cmdline']
scopepath=F/'configs/native_cpu_owned_scopes.json';scopes=json.loads(scopepath.read_text());shutil.copy2(scopepath,backup/scopepath.name);owner=next(x for x in scopes['scopes'] if x['model']=='scDFM' and x['board']=='best');assert set(owner['datasets'])=={'D029','D045'};owner['owner']='scdfm_cpu_best_queue_v3.py';tmp=scopepath.with_suffix('.tmp');tmp.write_text(json.dumps(scopes,indent=2));tmp.replace(scopepath)
with (F/'logs/scDFM_CPU_best_queue_v3.log').open('a') as log:child=subprocess.Popen(['python3',str(F/'code/scdfm_cpu_best_queue_v3.py'),'scDFM'],cwd=F,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(2);assert child.poll() is None
for r in before:assert Path('/proc',str(r['pid']),'cmdline').read_bytes().decode().split('\0')==r['cmdline']
for r in fits:assert sha(Path(r['path']))==r['sha256']
assert sha(source)==digest
r=dict(status='MISSING_FROZEN_HPO_VALIDATION_REPAIR_QUEUED_NOT_COMPLETED',old_cpu_supervisor_pid=pid,new_cpu_supervisor_pid=child.pid,old_errors_preserved=str(backup/'scDFM_Queue_Status.json'),original_fits_unchanged=len(fits),original_native_children_preserved=before,native_training_adapter_sha256=digest,queue_sha256=sha(F/'code/scdfm_cpu_best_queue_v3.py'),validator_sha256=sha(F/'code/validate_scdfm_saved_hpo_checkpoint_v1.py'),scope='Missing validation only, using unchanged native frozen validation AST on existing last HPO checkpoints. No additional optimizer steps, no fit/checkpoint changes, no test data, no metric imputation or budget acceptance waiver. Separate hashed receipt/cost and explicit provenance in frozen HPO selection. Existing D045 native children preserved; global8core locks reused; pending validators do not imply completed repair.',checked_unix=time.time());(backup/'receipt.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='original_native_children_preserved'}))
