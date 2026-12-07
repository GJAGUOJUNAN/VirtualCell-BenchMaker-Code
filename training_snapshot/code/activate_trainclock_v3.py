import hashlib,json,os,shutil,signal,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();protocol=F/'protocol';stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());backup=protocol/('trainclock_v3_activation_'+stamp);backup.mkdir()
subprocess.run(['python3',str(F/'code/plan_trainclock_v3_cohorts.py')],check=True);plan=json.loads((protocol/'trainclock_v3_cohort_plan.json').read_text());qpath=F/'NPU_Fair_Queue_Status.json';q=json.loads(qpath.read_text());pid=q['pid'];assert b'npu_fair_queue_v8.py' in Path('/proc',str(pid),'cmdline').read_bytes()
versions_path=F/'configs/current_trial_versions.json';registry_path=F/'configs/npu_native_registry.json';versions=json.loads(versions_path.read_text());registry=json.loads(registry_path.read_text());assert not any(m in versions for m in ['scDFM','Squidiff'])
for model,base in [('scDFM','scdfm'),('Squidiff','squidiff')]:
 assert registry[model][0]==base+'_native_trial.py';assert (F/'code'/(base+'_native_trial_v3.py')).is_file();versions[model]='_trainclock_v3';registry[model][0]=base+'_native_trial_v3.py'
for x in plan['rows']:assert sha(Path(x['path']))==x['fit_sha256']
aliases=[(Path(x['path']).parent,Path(str(Path(x['path']).parent)+'_trainclock_v3')) for x in plan['rows'] if x['carry_forward']]
selections=[(Path(p),Path(p.replace('_selected.json','_trainclock_v3_selected.json'))) for p in plan['selection_alias_sources']]
assert all(not dst.exists() and not dst.is_symlink() for _,dst in aliases+selections)
# Do not replace a supervisor during any scorer subprocess; these are short and can safely finish.
def children_snapshot():
 rows=[]
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   argv=p.read_bytes().decode().split('\0')
   if any(str(F/'code') in v and 'native' in v and 'trial' in v for v in argv):rows.append(dict(pid=int(p.parent.name),cmdline=argv,start_ticks=(p.parent/'stat').read_text().rsplit(')',1)[1].split()[19]))
   assert not any(str(F/'code/score_') in v for v in argv),'Scorer live; retry safe supervisor handoff after scoring'
  except (OSError,UnicodeDecodeError):pass
 return rows
before=children_snapshot()
for src in [qpath,versions_path,registry_path]:shutil.copy2(src,backup/src.name)
shutil.copy2(protocol/'trainclock_v3_cohort_plan.json',backup/'cohort_plan.json')
os.kill(pid,signal.SIGTERM)
for _ in range(50):
 if not Path('/proc',str(pid),'cmdline').exists():break
 time.sleep(.1)
assert not Path('/proc',str(pid),'cmdline').exists(),'Old supervisor still present'
for x in before:assert Path('/proc',str(x['pid']),'cmdline').read_bytes().decode().split('\0')==x['cmdline']
for src,dst in aliases:dst.symlink_to(src,target_is_directory=True)
for src,dst in selections:dst.symlink_to(src)
for p,obj in [(versions_path,versions),(registry_path,registry)]:tmp=p.with_suffix('.trainclock.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)
log=(F/'logs/NPU_fair_queue_v9.log').open('a');child=subprocess.Popen(['python3',str(F/'code/npu_fair_queue_v9.py')],cwd=str(F),stdout=log,stderr=subprocess.STDOUT,start_new_session=True);log.close();time.sleep(2);assert child.poll() is None
for x in plan['rows']:assert sha(Path(x['path']))==x['fit_sha256']
after=children_snapshot();assert {x['pid'] for x in before}<={x['pid'] for x in after},'Original native child was lost'
receipt=dict(status='TRAINCLOCK_V3_QUEUE_ACTIVATED_ORIGINAL_NATIVE_CHILDREN_PRESERVED',old_supervisor_pid=pid,new_supervisor_pid=child.pid,backup_path=str(backup),preserved_original_children=before,carried_fit_aliases=[dict(source=str(a),alias=str(b),fit_sha256=sha(a/'fit.json')) for a,b in aliases],carried_selection_aliases=[dict(source=str(a),alias=str(b),sha256=sha(a)) for a,b in selections],old_scored_repeats_retained=plan['current_scores_examined'],old_scores_current_eligible=plan['scores_safe_carry'],old_scores_requiring_replay=plan['scores_require_independent_version_replay'],old_fits_unchanged=True,scope='Only supervisor replaced. Old optimizer,validation and prediction processes preserved. New whole HPO cohorts use synchronized training clock and independent suffix. Safe same-stop cohorts reference exact original bytes; no alias writes permitted. Historical wall-stop fits and all old scores retained; none relabelled as retrained.',checked_unix=time.time());(backup/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps({k:v for k,v in receipt.items() if k not in ['preserved_original_children','carried_fit_aliases','carried_selection_aliases']}))
subprocess.run(['python3',str(F/'code/refresh_status.py')],check=True)
