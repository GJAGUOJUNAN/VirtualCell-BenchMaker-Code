"""Read-only incremental round orchestration; native queues keep running independently."""
import argparse,json,os,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];os.sched_setaffinity(0,set(range(128)));ap=argparse.ArgumentParser();ap.add_argument('--baseline',type=Path);a=ap.parse_args();latest=F/'results/HOURLY_Incremental_Latest.json';prior=json.loads((a.baseline or latest).read_text()) if (a.baseline or latest).exists() else {};stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());root=F/'logs/hourly_incremental'/(stamp+'_'+str(os.getpid()));root.mkdir(parents=True);executed=[]
def run(name,argv=None,out=None):
 path=out or root/(name+'.log')
 with path.open('w') as log:rc=subprocess.run(argv or ['python3',str(F/'code'/name)],cwd=str(F),stdout=log,stderr=subprocess.STDOUT).returncode
 executed.append(dict(helper=name,returncode=rc,log=str(path)))
 if rc:raise RuntimeError(name+' failed; read '+str(path))
def read(name):return json.loads((F/name).read_text())
try:
 for name in ['refresh_status.py','verify_map_cpu_best_runtime_scored.py','verify_state_cpu_best_runtime_scored.py','verify_squidiff_cpu_best_runtime_scored.py','verify_scdfm_cpu_best_runtime_scored.py','verify_scdfm_cpu_budget_runtime_scored.py','verify_scdfm_supplemental_hpo_validation.py','verify_scchronos_cpu_best_runtime_scored.py','audit_scchronos_incremental_training_progress.py','verify_scchronos_live_repeat_routing.py','verify_live_global_resources.py']:run(name)
 run('check_live_progress_v2.py',out=F/'logs/live_progress_latest.jsonl');run('verify_scchronos_cpu_live_activity.py')
 q=read('NPU_Fair_Queue_Status.json')
 if q.get('active_jobs') and all(x[0] in ['Squidiff','scDFM'] and x[2]=='D045' for x in q['active_jobs']):run('diagnose_d045_long_validation.py')
 else:run('inspect_native_training_processes.py')
 run('verify_kernel_cpu_lease_inodes.py');run('npu-smi',['npu-smi','info'],F/'logs/npu_resources_latest.txt');run('write_remaining_work_plan.py');run('save_hourly_evidence_checkpoint.py')
 m=read('Matrix96_Fair_Status.json');steps={};budget_reviews={}
 for model in ['MAP','State','scChronos','Squidiff','scDFM']:
  proofs=[read('protocol/'+model+'_CPU_best_runtime_and_scored_verification.json')]
  if model=='scDFM':proofs.append(read('protocol/scDFM_CPU_budget_runtime_and_scored_verification.json'))
  budget_reviews[model]=sum(r.get('unresolved_budget_boundary_count',0) for r in proofs);unique={x['path']:x for r in proofs for x in r['rows']}
  for r in proofs:
   for x in r['live_rows']:unique.setdefault(x['path'],x)
  steps[model]=sum(x.get('steps') or 0 for x in unique.values())
 resource=read('protocol/live_global_resource_verification.json');kernel=read('protocol/kernel_cpu_lease_verification.json');errors=[]
 for model in ['MAP','State','scChronos','Squidiff','scDFM']:
  for e in read(model+'_Queue_Status.json').get('errors',[]):errors.append(dict(model=model,error=e))
 errors+=[dict(model='scDFM',board='budget',error=e) for e in read('scDFM_Budget_Queue_Status.json').get('errors',[])]
 errors+=q.get('errors',[])+resource.get('errors',[])+kernel.get('errors',[])
 score=m['scored_repeat_trials'];hpo=m['completed_hpo_trials'];checkpoint=(root/'save_hourly_evidence_checkpoint.py.log').read_text().strip().splitlines()[-1];summary=dict(status=('ROUND_VERIFIED_WITH_BUDGET_REVIEW_PENDING' if sum(budget_reviews.values()) else 'ROUND_VERIFIED') if not errors else 'REVIEW_REQUIRED',scores=score,hpo=hpo,new_scores=score-prior['scores'] if 'scores' in prior else None,new_hpo=hpo-prior['hpo'] if 'hpo' in prior else None,budget_review_pending=budget_reviews,fair_complete_pairs=m['fair_complete_pairs'],supplemental_hpo_validation_pending=read('protocol/scDFM_supplemental_hpo_validation_verification.json')['pending_validation_count'],remaining_scores=552-score,remaining_hpo=552-hpo,steps=steps,new_cpu_saved_steps=sum(steps.values())-sum(prior['steps'].values()) if 'steps' in prior else None,leased_jobs=resource['live_recorded_leased_trials'],exclusive_cpu_cores=resource['exclusive_cpu_cores'],errors=errors,checkpoint=checkpoint,detail_directory=str(root),checked_unix=time.time())
 (root/'summary.json').write_text(json.dumps(summary,indent=2));(root/'executed_helpers.json').write_text(json.dumps(executed,indent=2));tmp=latest.with_suffix('.tmp');tmp.write_text(json.dumps(summary,indent=2));tmp.replace(latest);print(json.dumps(summary))
except Exception as e:
 failure=dict(status='AUDIT_REQUIRES_REVIEW',error=repr(e),detail_directory=str(root),executed=executed);(root/'failure.json').write_text(json.dumps(failure,indent=2));print(json.dumps({k:v for k,v in failure.items() if k!='executed'}));raise SystemExit(1)
