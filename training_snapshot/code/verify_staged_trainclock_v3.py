import ast,hashlib,json,time
from pathlib import Path
from resource_lease import acquire_cpu_block
F=Path(__file__).resolve().parents[1];lease,lock=acquire_cpu_block(8);rows=[]
for base in ['scdfm','squidiff']:
 p=F/'code'/(base+'_native_trial.py');q=F/'code'/(base+'_native_trial_v3.py');old=p.read_text();new=q.read_text();compile(new,str(q),'exec')
 restored=new.replace("if train_s>=cap:stop='synchronized_training_budget_reached';break","if time.monotonic()-beg>=cap:stop='wall_time_budget_reached';break").replace("(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed)+'_trainclock_v3')","(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed))").replace("record=dict(state,steps=steps,budget_cap_seconds=cap,budget_clock_scope='Synchronized native optimizer update seconds; validation separately measured and excluded from training cap',training_seconds=train_s,","record=dict(state,steps=steps,training_seconds=train_s,")
 assert restored==old,'Unapproved native code difference'
 guards=[n for n in ast.walk(ast.parse(new)) if isinstance(n,ast.If) and ast.unparse(n.test)=='train_s >= cap'];assert len(guards)==1
 condition=compile(ast.Expression(guards[0].test),str(q),'eval');cases=[]
 for cap in [1800,43200]:
  for train_s,validation_s,expected in [(cap-1,cap*3,False),(cap,0,True),(cap+.1,cap*3,True),(0,cap*3,False)]:
   result=eval(condition,{'__builtins__':{}},dict(train_s=train_s,cap=cap));assert result is expected;cases.append(dict(cap=cap,training_seconds=train_s,validation_seconds=validation_s,stop=result))
 rows.append(dict(original_path=str(p),original_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),staged_path=str(q),staged_sha256=hashlib.sha256(q.read_bytes()).hexdigest(),only_changes=['Guard uses existing synchronized optimizer training_seconds accumulator','Independent output suffix _trainclock_v3','Explicit clock/cap provenance in fit'],whole_source_identical_after_reversing_three_declared_edits=True,guard_regression_cases=cases))
r=dict(status='STAGED_TRAIN_CLOCK_REPAIR_SOURCE_AND_BOUNDARY_REGRESSIONS_PASS_NOT_DEPLOYED',rows=rows,cpu_resource_lease=lease,scope='Source/control regression only. No new native training or numerical parity replay. Original optimizer/loss/model/EMA/scheduler/validation cadence/checkpoint selection and caps unchanged. Not registered, no active process/config/fit/score/current-version changed. Existing fits require explicit eligibility/carry-forward or new-version replay; no historical wall-stop duration relabelled.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/staged_trainclock_v3_repair_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps(dict(status=r['status'],adapters=len(rows),boundary_cases=sum(len(x['guard_regression_cases']) for x in rows),deployed=False)))
