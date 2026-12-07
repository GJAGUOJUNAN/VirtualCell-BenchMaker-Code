import hashlib,json,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();owned=next(x['datasets'] for x in json.loads((F/'configs/native_cpu_owned_scopes.json').read_text())['scopes'] if x['model']=='scChronos' and x['board']=='best');panels={x['dataset']:x for x in json.loads((F/'sources/Panel_Inventory.json').read_text())};runtime=json.loads((F/'protocol/scChronos_CPU_best_runtime_and_scored_verification.json').read_text());rows=[];active=[]
for d in owned:
 p=F/'configs'/('scChronos_best_'+d+'_selected.json')
 if not p.exists():continue
 cfg=json.loads(p.read_text());fits=[]
 for c in range(3):
  fp=F/'runs/best'/(d+'_scChronos')/('hpo_c'+str(c)+'_s44089')/'fit.json';f=json.loads(fp.read_text());assert f['candidate']==c and f['seed']==44089 and f['phase']=='hpo' and f['dataset']==d and f['card'] is None
  fits.append(dict(candidate=c,best_validation_mse=f['best_validation_mse'],fit_sha256=sha(fp)))
 no_val=panels[d]['roles']['val']['rows']==0;choice=0 if no_val else min((x['best_validation_mse'],x['candidate']) for x in fits)[1]
 assert cfg['test_used'] is False and cfg['selected_candidate']==choice and cfg['no_validation_precommitted_default']==no_val
 if not no_val:assert sorted(tuple(x) for x in cfg['validation_results'])==sorted((x['best_validation_mse'],x['candidate']) for x in fits)
 rows.append(dict(dataset=d,selected_candidate=choice,no_validation_precommit0=no_val,selection_sha256=sha(p),hpo_fits=fits))
for row in runtime['live_rows']:
 p=Path(row['path']);st=json.loads((p/'status.json').read_text())
 if st['phase']!='repeat':continue
 cfg=json.loads((F/'configs'/('scChronos_best_'+st['dataset']+'_selected.json')).read_text());assert st['candidate']==cfg['selected_candidate'] and st['seed'] in [11017,22039,33071]
 active.append(dict(dataset=st['dataset'],candidate=st['candidate'],seed=st['seed'],pid=st['pid'],saved_steps=st.get('steps',0)))
r=dict(status='COMPLETED_THREE_CANDIDATE_COHORT_FROZEN_SELECTION_AND_LIVE_REPEAT_ROUTING_VERIFIED',selected_cohorts=len(rows),live_correctly_routed_repeat_jobs=len(active),rows=rows,live_repeats=active,scope='Original validation minimum or no-val precommit0, three completed HPO required before freezing. Active final-computational-seed fits use exact frozen candidate; no test-expression tuning, no biological-replication or final-score claim.',checked_unix=time.time());(F/'protocol/scChronos_current_frozen_routing_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'}))
