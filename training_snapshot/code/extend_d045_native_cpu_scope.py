"""Admit an untouched whole cohort after dataset-specific native training-only proof."""
import argparse,hashlib,json,os,re,shutil,signal,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];os.sched_setaffinity(0,set(range(128)))
ap=argparse.ArgumentParser();ap.add_argument('model',choices=['Squidiff','scDFM']);a=ap.parse_args();model=a.model;stem=model.lower();sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
proof=F/'protocol'/(model+'_native_CPU_throughput_probe_D045.json');probe=json.loads(proof.read_text());adapter=F/'code'/(stem+'_native_cpu_trial_v4.py')
assert probe['status'].endswith('_PROBE_COMPLETE') and probe['dataset']=='D045' and probe['current_trial_suffix']=='_trainclock_v3'
assert probe['cpu_source_sha256']==sha(adapter) and probe['formal_fit_or_score_count']==0 and probe['median_native_optimizer_update_seconds']>0
assert len(probe['cpu_resource_lease']['cores'])==8 and set(probe['cpu_resource_lease']['cores'])<=set(range(128))
panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']=='D045');assert panel['roles']['train']['sha256']==probe['train_panel_sha256']
assert json.loads((F/'configs/current_trial_versions.json').read_text())[model]=='_trainclock_v3'
d=F/'runs/best'/('D045_'+model);assert not d.exists() or not any(p.name.endswith('_trainclock_v3') for p in d.iterdir())
assert not (F/'configs'/(model+'_best_D045_trainclock_v3_selected.json')).exists()
qpath=F/'NPU_Fair_Queue_Status.json';q=json.loads(qpath.read_text());pid=q['pid'];cmd=Path('/proc',str(pid),'cmdline').read_bytes().decode();v=int(re.search(r'npu_fair_queue_v(\d+)\.py',cmd)[1])
assert not any(j[0]==model and j[1]=='best' and j[2]=='D045' for j in q['active_jobs'])
oldcpu=json.loads((F/(model+'_Queue_Status.json')).read_text());cpupid=oldcpu['pid'];cpucmd=Path('/proc',str(cpupid),'cmdline').read_bytes().decode();oldscript=next(x for x in cpucmd.split('\0') if x.endswith('.py'));assert Path(oldscript).name==stem+'_cpu_best_queue_v1.py'
scopepath=F/'configs/native_cpu_owned_scopes.json';scopes=json.loads(scopepath.read_text());owner=next(x for x in scopes['scopes'] if x['model']==model and x['board']=='best');assert owner['datasets']==['D029']
before=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  av=p.read_bytes().decode().split('\0');assert not any(str(F/'code/score_') in x for x in av),'Scorer active; defer supervisor handoff'
  if any(str(F/'code') in x and 'native' in x and 'trial' in x for x in av):before.append(dict(pid=int(p.parent.name),cmdline=av,start_ticks=(p.parent/'stat').read_text().rsplit(')',1)[1].split()[19]))
 except (OSError,UnicodeDecodeError):pass
stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());backup=F/'protocol'/(stem+'_cpu_best_capacity_transfer_'+stamp);backup.mkdir();oldfits=[]
for p in (F/'runs').glob('*/*_'+model+'/*/fit.json'):oldfits.append(dict(path=str(p),fit_sha256=sha(p),score_sha256=sha(p.parent/'scores.csv') if (p.parent/'scores.csv').exists() else None))
(backup/'completed_untouched.json').write_text(json.dumps(oldfits,indent=2))
for p in [scopepath,qpath,F/(model+'_Queue_Status.json'),proof]:shutil.copy2(p,backup/p.name)
newnpu=F/'code'/('npu_fair_queue_v'+str(v+1)+'.py');newcpu=F/'code'/(stem+'_cpu_best_queue_v2.py')
assert not newnpu.exists() and not newcpu.exists();shutil.copy2(F/'code'/('npu_fair_queue_v'+str(v)+'.py'),newnpu);shutil.copy2(oldscript,newcpu)
for target in [pid,cpupid]:
 os.kill(target,signal.SIGTERM)
 for _ in range(50):
  if not Path('/proc',str(target),'cmdline').exists():break
  time.sleep(.1)
 assert not Path('/proc',str(target),'cmdline').exists()
for r in before:assert Path('/proc',str(r['pid']),'cmdline').read_bytes().decode().split('\0')==r['cmdline']
owner['datasets'].append('D045');owner['owner']=newcpu.name;owner['D045_admission_probe_sha256']=sha(proof)
tmp=scopepath.with_suffix('.tmp');tmp.write_text(json.dumps(scopes,indent=2));tmp.replace(scopepath);children=[]
for script,args in [(newnpu,[]),(newcpu,[model])]:
 with (F/'logs'/(script.stem+'.log')).open('a') as log:child=subprocess.Popen(['python3',str(script)]+args,cwd=F,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 children.append(dict(script=script.name,pid=child.pid));time.sleep(1);assert child.poll() is None
for r in before:assert Path('/proc',str(r['pid']),'cmdline').read_bytes().decode().split('\0')==r['cmdline']
for r in oldfits:
 p=Path(r['path']);assert sha(p)==r['fit_sha256']
 if r['score_sha256']:assert sha(p.parent/'scores.csv')==r['score_sha256']
r=dict(status='D045_PREVIOUSLY_UNSTARTED_WHOLE_BEST_COHORT_CPU_SCOPE_EXTENDED',model=model,datasets=owner['datasets'],new_dataset='D045',formal_pending_tasks=6,old_supervisor_pid=pid,old_cpu_supervisor_pid=cpupid,supervisors=children,original_native_children_preserved=before,original_completed_fits_untouched=len(oldfits),adapter_sha256=sha(adapter),probe_sha256=sha(proof),global_exclusive8core_blocks=16,npu_allowed_cards_unchanged=[0,4,6,7],scope='Only unstarted current best D0453HPO->3seeds; source/math/clock/acceptance unchanged, all labels/sampling preserved. Budget and other partial cohorts unchanged; no new NPU-equivalence claim.',checked_unix=time.time());(backup/'receipt.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:x for k,x in r.items() if k!='original_native_children_preserved'}))
