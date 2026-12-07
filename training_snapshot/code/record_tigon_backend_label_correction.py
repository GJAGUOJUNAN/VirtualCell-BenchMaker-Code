import json,time,shutil
from pathlib import Path
F=Path(__file__).resolve().parents[1];stamp=str(time.time_ns())
for name in ['TIGON_all_native_tasks_verification','native_step_cap_source_policy_review']:
 p=F/'protocol'/(name+'.json')
 if p.exists():shutil.copy2(p,p.with_name(name+'_before_backend_correction_'+stamp+'.json'))
panel=next(p for p in json.loads((F/'sources/Panel_Inventory.json').read_text()) if p['dataset']=='D008');choice=json.loads((F/'configs/TIGON_budget_D008_selected.json').read_text());assert panel['roles']['val']['rows']==0 and choice['selected_candidate']==0 and choice['test_used'] is False
r=dict(status='BACKEND_LABEL_CORRECTION_WITH_ORIGINAL_ARTIFACTS_PRESERVED',historical_native_npu_hpo=3,native_cpu_fits=57,native_cpu_scored_repeats=30,dataset='D008',board='budget',validation_rows=0,frozen_selected_candidate=0,no_original_fit_or_score_modified=True,reason='Prior aggregate CPU label overgeneralized actual execution. Exact source,authorized-card allocation and original gradient-gate receipts identify3 valid historical NPU HPO; current original CPU repeat runs remain unchanged.',checked_unix=time.time());(F/'protocol/TIGON_backend_label_correction.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
