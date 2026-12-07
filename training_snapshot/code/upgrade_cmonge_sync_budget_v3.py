import json,hashlib,time,subprocess,fcntl,os,py_compile
from pathlib import Path
F=Path(__file__).resolve().parents[1];suffix='_sync_v3'
for n in ['cmonge_native_trial_v3.py','cmonge_sync_budget_queue_v3.py']:py_compile.compile(str(F/'code'/n),doraise=True)
def read(p):return json.loads(p.read_text())
versions=read(F/'configs/current_trial_versions.json');assert 'CMonge' not in versions,'Upgrade already applied; inspect instead of duplicate launch'
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  av=p.read_bytes().decode().split('\0')
  assert not any(Path(v).name.startswith('cmonge_native_trial') for v in av),'Existing CMonge native fit must be preserved/adopted before upgrade'
 except (OSError,UnicodeDecodeError):pass
carry=[]
for p in (F/'runs/best').glob('*_CMonge/*/fit.json'):
 f=read(p);assert f['steps']==10000 and f['stop_reason']=='official10000_iterations' and f['total_seconds']<43200,(str(p),f.get('steps'),f.get('total_seconds'))
 carry.append(dict(old_run=str(p.parent),new_run=str(p.parent.with_name(p.parent.name+suffix)),steps=f['steps'],training_seconds=f['training_seconds'],total_seconds=f['total_seconds'],fit_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
assert len(carry)==30
cfg=list((F/'configs').glob('CMonge_best_*_selected.json'));assert len(cfg)==5
archive=F/'protocol'/('cmonge_sync_budget_upgrade_'+str(time.time_ns()));archive.mkdir();(archive/'old_versions.json').write_text(json.dumps(versions,indent=2));(archive/'old_matrix.json').write_bytes((F/'Matrix96_Fair_Status.json').read_bytes());refresh=F/'code/refresh_status.py';s=refresh.read_text();(archive/'old_refresh_status.py').write_bytes(refresh.read_bytes());assert 'raw_hpo+=1;h+=' in s and 'raw_repeat+=1;n+=' in s
with (F/'protocol/status.lock').open('a') as lk:
 fcntl.flock(lk,fcntl.LOCK_EX)
 s=s.replace('raw_hpo+=1;h+=','raw_hpo+=int(not trial.is_symlink());h+=').replace('raw_repeat+=1;n+=','raw_repeat+=int(not trial.is_symlink());n+=');tmp=refresh.with_suffix('.tmp');tmp.write_text(s);tmp.replace(refresh)
 for r in carry:
  new=Path(r['new_run']);assert not new.exists();new.symlink_to(Path(r['old_run']),target_is_directory=True)
 for p in cfg:p.with_name(p.stem.replace('_selected',suffix+'_selected')+'.json').symlink_to(p)
 versions['CMonge']=suffix;vp=F/'configs/current_trial_versions.json';tmp=vp.with_suffix('.tmp');tmp.write_text(json.dumps(versions,indent=2));tmp.replace(vp)
with (F/'logs/CMonge_sync_budget_queue_v3.log').open('a') as log:c=subprocess.Popen(['python3',str(F/'code/cmonge_sync_budget_queue_v3.py'),'CMonge'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
r=dict(status='VERSIONED_BUDGET_SYNC_REFIT_STARTED',new_supervisor=c.pid,workers=9,old_budget_fits_preserved=30,old_budget_scored_repeats_excluded_from_current=15,best_official10000_fit_records_carried_without_retraining=30,best_scored_repeats_carried=15,carry_forward=carry,scope='Old CMonge Python dispatch cap gate had no per-update JAX completion barrier. New budget version synchronizes exact unchanged native update pytree before next identical gate and records every update clock. All old artifacts retained. Best fits carry only because actual official10000 iterations and total completed runtime<43200 were already observed; source/score hashes remain actual originals via read-only-by-policy aliases. No new best fitting or fabricated v3 source receipt. Raw artifact counters exclude carried symlink aliases.',algorithm_or_gate_thresholds_changed=False,source_sha256={n:hashlib.sha256((F/'code'/n).read_bytes()).hexdigest() for n in ['cmonge_native_trial_v3.py','cmonge_sync_budget_queue_v3.py']},checked_unix=time.time());(archive/'receipt.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='carry_forward'}));subprocess.run(['python3',str(refresh)],check=True)
