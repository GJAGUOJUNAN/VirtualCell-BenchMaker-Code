"""Distinguish native computation from queued/startup transitions without treating PIDs as progress."""
import json,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];activity=json.loads((F/'logs/live_progress_latest.jsonl').read_text().splitlines()[0].split(' ',1)[1]);cpu={x['pid']:x for x in activity};q=json.loads((F/'NPU_Fair_Queue_Status.json').read_text());rows=[]
for model,board,d,c,seed,phase in q['active_jobs']:
 if model not in ['scDFM','Squidiff']:continue
 p=F/'runs'/board/(d+'_'+model)/(phase+'_c'+str(c)+'_s'+str(seed)+'_trainclock_v3');status=p/'status.json';base=dict(model=model,board=board,dataset=d,candidate=c,seed=seed,phase=phase)
 if not status.exists():
  matches=[]
  for proc in Path('/proc').glob('[0-9]*/cmdline'):
   try:
    av=proc.read_bytes().decode().split('\0')
    if not any(Path(x).name.startswith(model.lower()+'_native_trial') for x in av):continue
    flags={av[i]:av[i+1] for i in range(len(av)-1) if av[i].startswith('--')}
    if all(flags.get(k)==v for k,v in {'--dataset':d,'--board':board,'--candidate':str(c),'--seed':str(seed),'--phase':phase}.items()):matches.append(int(proc.parent.name))
   except (OSError,UnicodeDecodeError):pass
  rows.append(dict(base,status='STARTUP_WITHOUT_NATIVE_STATUS' if matches else 'QUEUE_TRANSITION_REQUIRES_RECHECK',matching_pids=matches,observed_optimizer_progress=False));continue
 st=json.loads(status.read_text());assert not st.get('error'),st
 trace=json.loads((p/'training_trace.json').read_text()) if (p/'training_trace.json').exists() else [];pid=st['pid'];progress=cpu.get(pid,{});delta=progress.get('cpu_seconds_added');stage=st['status'];gate=(p/'backend_parity.json').exists()
 if stage=='NATIVE_TRAINING' and delta is not None:assert delta>0,dict(base,pid=pid,activity=progress)
 if stage=='NATIVE_TRAINING':assert gate
 assert stage in ['NATIVE_BACKEND_PARITY','NATIVE_TRAINING','HPO_TRAINING_COMPLETE','PREDICTION_COMPLETE'],st
 rows.append(dict(base,pid=pid,status=stage,saved_steps=st.get('steps'),status_age_seconds=round(time.time()-status.stat().st_mtime,1),native_gate_pass=gate,actual_cpu_seconds_in20s=delta,measurement='MEASURED_NATIVE_COMPUTATION' if stage=='NATIVE_TRAINING' and delta is not None else 'STARTUP_OR_COMPLETION_TRANSITION_NOT_OPTIMIZER_PROGRESS',last_completed_validation_step=trace[-1]['step'] if trace else None,last_completed_validation_wall_elapsed=trace[-1]['elapsed'] if trace else None))
panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']=='D045');pending=any(x.get('status') in ['STARTUP_WITHOUT_NATIVE_STATUS','QUEUE_TRANSITION_REQUIRES_RECHECK','NATIVE_BACKEND_PARITY'] or x.get('actual_cpu_seconds_in20s') is None for x in rows)
r=dict(status='NATIVE_QUEUE_STARTUP_OR_TRANSITION_PENDING' if pending else 'ACTIVE_NATIVE_COMPUTATION_NO_RECORDED_ERROR_LONG_VALIDATION_COST_IDENTIFIED',npu_jobs=rows,frozen_validation_metadata={k:v for k,v in panel['roles']['val'].items() if k in ['rows','labels']},inference='Only completed saved steps/validation trace establish optimizer progress. Positive CPU confirms computation, not its exact optimizer/validation position; pending/startup/transition PIDs are explicitly not progress.',native_validation_contract='All frozen conditions and truth cells; fixed64controls per condition; Squidiff full1000 DDIM steps; scDFM20point RK4. No validation reduction, cap or sampler change.',checked_unix=time.time());out=F/'protocol'/('D045_long_validation_diagnostic_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'.json');out.write_text(json.dumps(r,indent=2));print(json.dumps(dict(status=r['status'],jobs=rows,validation_rows=panel['roles']['val'].get('rows'),validation_labels=len(panel['roles']['val'].get('labels',[])),receipt=str(out))))