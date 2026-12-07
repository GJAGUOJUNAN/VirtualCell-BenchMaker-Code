import json,time,hashlib
from pathlib import Path
F=Path(__file__).resolve().parents[1]
files=['protocol/scChronos_CPU_live_activity.json','protocol/scChronos_native_CPU_throughput_probe.json','protocol/scChronos_CPU_best_native_core_verification.json','protocol/scChronos_CPU_best_runtime_and_scored_verification.json','scChronos_Queue_Status.json','results/REMAINING_Current_Work_Plan.json','protocol/scNODE_native_CPU_throughput_probe.json','protocol/scNODE_CPU_best_native_core_verification.json','protocol/scNODE_CPU_best_runtime_and_scored_verification.json','scNODE_Queue_Status.json','protocol/MIOFlow_native_CPU_throughput_probe.json','protocol/MIOFlow_CPU_best_native_core_verification.json','protocol/MIOFlow_CPU_best_runtime_and_scored_verification.json','MIOFlow_Queue_Status.json','protocol/temporal_scorer_resource_v3_verification.json','protocol/scPILOT_native_CPU_throughput_probe.json','protocol/scPILOT_CPU_best_native_core_verification.json','protocol/scPILOT_CPU_best_runtime_and_scored_verification.json','scPILOT_Queue_Status.json','protocol/scVIDR_native_CPU_throughput_probe.json','protocol/scVIDR_CPU_best_native_core_verification.json','protocol/scVIDR_CPU_best_runtime_and_scored_verification.json','scVIDR_Queue_Status.json','protocol/PRnet_native_CPU_throughput_probe.json','protocol/PRnet_CPU_best_native_core_verification.json','protocol/PRnet_CPU_best_runtime_and_scored_verification.json','PRnet_Queue_Status.json','configs/native_cpu_owned_scopes.json','protocol/trainclock_v3_completed_native_verification.json','protocol/expression_scorer_lease_v3_verification.json','protocol/staged_trainclock_v3_repair_verification.json','protocol/CellOT_all_native_tasks_verification.json','protocol/scNODE_D065_scoring_error_resolution.json','protocol/validation_wall_clock_source_review.json','protocol/budget_stop_clock_scope_review.json','protocol/CellOT_CPU_best_scored_verification.json','protocol/current_artifact_integrity_audit.json','protocol/current_hpo_seed_routing_audit.json','protocol/current_adapter_source_provenance_audit.json','protocol/current_prediction_endpoint_audit.json','protocol/current_baseline_metric_invariance_audit.json','protocol/kernel_cpu_lease_verification.json','results/PROVISIONAL_Current_Summary_Metadata.json','NPU_Fair_Queue_Status.json','CellOT_Queue_Status.json','logs/live_progress_latest.jsonl','logs/npu_resources_latest.txt']
activation_receipts=sorted((F/'protocol').glob('trainclock_v3_activation_*/receipt.json'))
if activation_receipts:files.extend(['protocol/trainclock_v3_cohort_plan.json',str(activation_receipts[-1].relative_to(F))])
prnet_receipts=sorted((F/'protocol').glob('prnet_cpu_best_capacity_transfer_*/receipt.json'))
if prnet_receipts:files.append(str(prnet_receipts[-1].relative_to(F)))
scvidr_receipts=sorted((F/'protocol').glob('scvidr_cpu_best_capacity_transfer_*/receipt.json'))
if scvidr_receipts:files.append(str(scvidr_receipts[-1].relative_to(F)))
scpilot_receipts=sorted((F/'protocol').glob('scpilot_cpu_best_capacity_transfer_*/receipt.json'))
if scpilot_receipts:files.append(str(scpilot_receipts[-1].relative_to(F)))
mioflow_receipts=sorted((F/'protocol').glob('mioflow_cpu_best_capacity_transfer_*/receipt.json'))
if mioflow_receipts:files.append(str(mioflow_receipts[-1].relative_to(F)))
scnode_receipts=sorted((F/'protocol').glob('scnode_cpu_best_capacity_transfer_*/receipt.json'))
if scnode_receipts:files.append(str(scnode_receipts[-1].relative_to(F)))
scchronos_receipts=sorted((F/'protocol').glob('scchronos_cpu_best_capacity_transfer_*/receipt.json'))
if scchronos_receipts:files.append(str(scchronos_receipts[-1].relative_to(F)))
progress_receipts=sorted((F/'protocol').glob('scChronos_incremental_training_progress_*.json'))
if progress_receipts:files.append(str(progress_receipts[-1].relative_to(F)))
validation_receipts=sorted((F/'protocol').glob('D045_long_validation_diagnostic_*.json'))
if validation_receipts:files.append(str(validation_receipts[-1].relative_to(F)))
routing=F/'protocol/scChronos_current_frozen_routing_verification.json'
if routing.exists():files.append(str(routing.relative_to(F)))
gears_receipts=sorted((F/'protocol').glob('gears_cpu_best_capacity_transfer_*/receipt.json'))
if gears_receipts:
 files.append(str(gears_receipts[-1].relative_to(F)))
 files.extend(['GEARS_Queue_Status.json','protocol/GEARS_native_CPU_throughput_probe.json','protocol/GEARS_CPU_best_native_core_verification.json','protocol/GEARS_CPU_best_runtime_and_scored_verification.json'])
cache_repairs=sorted((F/'protocol').glob('GEARS_numba_import_cache_repair_*/receipt.json'))
if cache_repairs:files.append(str(cache_repairs[-1].relative_to(F)))
recovery=F/'protocol/GEARS_numba_import_recovery_verified.json'
if recovery.exists():files.append(str(recovery.relative_to(F)))
gperturb_receipts=sorted((F/'protocol').glob('gperturb_cpu_best_capacity_transfer_*/receipt.json'))
if gperturb_receipts:
 files.append(str(gperturb_receipts[-1].relative_to(F)))
 files.extend(['GPerturb_Queue_Status.json','protocol/GPerturb_native_CPU_throughput_probe.json','protocol/GPerturb_CPU_best_native_core_verification.json','protocol/GPerturb_CPU_best_runtime_and_scored_verification.json'])
state_receipts=sorted((F/'protocol').glob('state_cpu_best_capacity_transfer_*/receipt.json'))
if state_receipts:
 files.append(str(state_receipts[-1].relative_to(F)))
 files.extend(['State_Queue_Status.json','protocol/State_native_CPU_throughput_probe.json','protocol/State_CPU_best_native_core_verification.json','protocol/State_CPU_best_runtime_and_scored_verification.json'])
map_receipts=sorted((F/'protocol').glob('map_cpu_best_capacity_transfer_*/receipt.json'))
if map_receipts:
 files.append(str(map_receipts[-1].relative_to(F)))
 files.extend(['MAP_Queue_Status.json','protocol/MAP_native_CPU_throughput_probe.json','protocol/MAP_CPU_best_native_core_verification.json','protocol/MAP_CPU_best_runtime_and_scored_verification.json'])
cold_progress=F/'protocol/MAP_CPU_cold_cache_progress_verification.json'
if cold_progress.exists():files.append(str(cold_progress.relative_to(F)))
squidiff_receipts=sorted((F/'protocol').glob('squidiff_cpu_best_capacity_transfer_*/receipt.json'))
if squidiff_receipts:
 files.append(str(squidiff_receipts[-1].relative_to(F)))
 files.extend(['Squidiff_Queue_Status.json','protocol/Squidiff_native_CPU_throughput_probe.json','protocol/Squidiff_CPU_best_native_core_verification.json','protocol/Squidiff_CPU_best_runtime_and_scored_verification.json'])
scdfm_receipts=sorted((F/'protocol').glob('scdfm_cpu_best_capacity_transfer_*/receipt.json'))
if scdfm_receipts:
 files.append(str(scdfm_receipts[-1].relative_to(F)))
 files.extend(['scDFM_Queue_Status.json','protocol/scDFM_native_CPU_throughput_probe.json','protocol/scDFM_CPU_best_native_core_verification.json','protocol/scDFM_CPU_best_runtime_and_scored_verification.json'])
for extra in ['protocol/scDFM_supplemental_hpo_validation_verification.json','protocol/D045_native_CPU_probe_launch.json','protocol/Squidiff_native_CPU_throughput_probe_D045.json','protocol/scDFM_native_CPU_throughput_probe_D045.json']:
 if (F/extra).exists():files.append(extra)
repairs=sorted((F/'protocol').glob('scdfm_missing_hpo_validation_repair_*/receipt.json'))
if repairs:files.append(str(repairs[-1].relative_to(F)))
files.extend(str(p.relative_to(F)) for p in (F/'runs').glob('*/*_scDFM/hpo_*_trainclock_v3/postbudget_native_validation.json'))
if (F/'protocol/scDFM_supplemental_validation_checkpoint_hash_cache.json').exists():files.append('protocol/scDFM_supplemental_validation_checkpoint_hash_cache.json')
budget_receipts=sorted((F/'protocol').glob('scdfm_cpu_budget_capacity_transfer_*/receipt.json'))
if budget_receipts:files.extend([str(budget_receipts[-1].relative_to(F)),'scDFM_Budget_Queue_Status.json','protocol/scDFM_CPU_budget_runtime_and_scored_verification.json'])
files.extend(str(p.relative_to(F)) for p in (F/'protocol').glob('current_hpo_seed_routing_audit_*.json'))
for owner in json.loads((F/'configs/native_cpu_owned_scopes.json').read_text()).get('scopes',[]):
 if owner['model'] in ['scDFM','Squidiff']:
  for dataset in owner['datasets']:
   selection=F/'configs'/(owner['model']+'_'+owner['board']+'_'+dataset+'_trainclock_v3_selected.json')
   if selection.exists():files.append(str(selection.relative_to(F)))
r={'checked_unix':time.time(),'files':[]}
for name in files:
 p=F/name;b=p.read_bytes();row={'path':name,'sha256':hashlib.sha256(b).hexdigest(),'mtime':p.stat().st_mtime}
 if p.suffix=='.json':
  d=json.loads(b);row['summary']={k:v for k,v in d.items() if not isinstance(v,(dict,list))};row['errors']=d.get('errors',[])
  if name=='protocol/CellOT_CPU_best_scored_verification.json':row['completed_native_cpu_cellot']=[{k:x[k] for k in ['dataset','seed','native_outer_steps','stop_reason']} for x in d['rows']]
 r['files'].append(row)
out=F/'checkpoints'/('hourly_evidence_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'.json');out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(r,indent=2));print(str(out))
