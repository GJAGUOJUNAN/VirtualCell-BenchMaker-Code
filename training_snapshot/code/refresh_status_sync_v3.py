"""Derive phase status from real trial artifacts, never from historical scores."""
import csv,datetime,fcntl,json,os,time
from pathlib import Path
F=Path(__file__).resolve().parents[1]
def read(p):
 for attempt in range(3):
  try:return json.loads(p.read_text()) if p.exists() else {}
  except json.JSONDecodeError:time.sleep(.05)
 return {}
with (F/'protocol/status.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 original=read(F/'sources/Priority96_Run_Status.json');rows=[];trials=[];raw_hpo=0;raw_repeat=0;versions=read(F/'configs/current_trial_versions.json')
 for old in original['rows']:
  row=dict(dataset=old['dataset'],model=old['model'],track=old['track'],historical_status=old['status'],historical_run=old.get('run_path',''),required_seeds_per_board=3)
  if old['status']=='NOT_APPLICABLE_NATIVE_TASK':row.update(fair_status='NATIVE_NA_RETAINED',best_seed_predictions_scored=0,budget_seed_predictions_scored=0);rows.append(row);continue
  counts={};hpo={};running=0;review=0;parity=0
  for board in ['best','budget']:
   root=F/'runs'/board/(old['dataset']+'_'+old['model']);n=0;h=0
   for trial in root.glob('*') if root.exists() else []:
    if not trial.is_dir():continue
    st=read(trial/'status.json');fit=read(trial/'fit.json');accept=read(trial/'score_acceptance.json');suffix=versions.get(old['model'],'');eligible=not suffix or trial.name.endswith(suffix)
    if (trial/'backend_parity.json').exists():parity+=1
    if st.get('status')=='REVIEW_REQUIRED':review+=1
    if st.get('status')=='NATIVE_TRAINING':
     pid=st.get('pid')
     try:
      if pid and str(F) in Path('/proc',str(pid),'cmdline').read_bytes().decode(errors='replace'):running+=1
     except FileNotFoundError:pass
    if trial.name.startswith('hpo_') and fit:raw_hpo+=int(not trial.is_symlink());h+=int(eligible)
    if trial.name.startswith('repeat_') and accept.get('status')=='SEALED_FROZEN_EXPRESSION_SCORED' and st.get('status')=='PREDICTION_COMPLETE':raw_repeat+=int(not trial.is_symlink());n+=int(eligible)
    trials.append(dict(current_version_eligible=eligible,dataset=old['dataset'],model=old['model'],board=board,trial=trial.name,status=st.get('status','UNKNOWN'),seed=st.get('seed'),candidate=st.get('candidate'),card=st.get('card'),steps=fit.get('steps',st.get('steps',st.get('step'))),epochs=fit.get('epochs',st.get('epoch')),training_seconds=fit.get('training_seconds'),inference_seconds=fit.get('inference_seconds'),best_validation_mse=fit.get('best_validation_mse'),stop_reason=fit.get('stop_reason'),score_verified=bool(accept),path=str(trial)))
   counts[board]=n;hpo[board]=h
  done=counts['best']==counts['budget']==3 and hpo['best']==hpo['budget']==3
  row.update(best_seed_predictions_scored=counts['best'],budget_seed_predictions_scored=counts['budget'],best_hpo_completed=hpo['best'],budget_hpo_completed=hpo['budget'],active_training_trials=running,native_parity_passes=parity,review_required_trials=review,fair_status='BOTH_BOARDS_3_SEEDS_SCORED_REQUIRES_FINAL_REVIEW' if done else 'NATIVE_TRAINING_OR_HPO_ACTIVE' if running else 'PARTIAL_ARTIFACTS_REQUIRES_CONTINUATION' if parity or review or counts['best'] or counts['budget'] else 'AWAITING_NATIVE_CONFIGURATION_AND_BACKEND_REVIEW')
  rows.append(row)
 state=dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage='ACTIVE',fixed_matrices=96,applicable_pairs=92,native_na=4,three_seed_complete_both_boards=sum(x['fair_status']=='BOTH_BOARDS_3_SEEDS_SCORED_REQUIRES_FINAL_REVIEW' for x in rows),fair_complete_pairs=0,active_training_trials=sum(x.get('active_training_trials',0) for x in rows),completed_hpo_trials=sum(x.get('best_hpo_completed',0)+x.get('budget_hpo_completed',0) for x in rows),scored_repeat_trials=sum(x['best_seed_predictions_scored']+x['budget_seed_predictions_scored'] for x in rows),raw_completed_hpo_artifacts=raw_hpo,raw_scored_repeat_artifacts=raw_repeat,current_trial_versions=versions,additional_baselines=read(F/'baselines/status.json'),rows=rows)
 temp=F/'Matrix96_Fair_Status.json.tmp';temp.write_text(json.dumps(state,ensure_ascii=False,indent=2));temp.replace(F/'Matrix96_Fair_Status.json')
 with (F/'Matrix92_Fair_Status.csv').open('w',newline='') as f:
  selected=[x for x in rows if x['historical_status']=='REAL_PREDICTION_SCORED'];w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
 if trials:
  with (F/'results/Trial_Resource_and_Validation_Log.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(trials[0]));w.writeheader();w.writerows(trials)
 print(json.dumps({k:v for k,v in state.items() if k not in ['rows','additional_baselines']},ensure_ascii=False))
