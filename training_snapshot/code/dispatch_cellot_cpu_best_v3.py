import json,os,signal,subprocess,time,hashlib,py_compile
from pathlib import Path
from resource_lease import acquire_cpu_block
F=Path(__file__).resolve().parents[1];lease,lock=acquire_cpu_block(8)
for n in ['cellot_native_cpu_trial_v3.py','cellot_cpu_best_queue_v3.py','npu_fair_queue_v7.py']:py_compile.compile(str(F/'code'/n),doraise=True)
proof=json.loads((F/'protocol/CellOT_CPU_best_native_core_verification.json').read_text());assert proof['status']=='CELLOT_NATIVE_CPU_BRANCH_CORE_AST_IDENTICAL'
regp=F/'configs/npu_native_registry.json';reg=json.loads(regp.read_text());assert reg['CellOT'][0]=='cellot_native_trial_v2.py';s=json.loads((F/'NPU_Fair_Queue_Status.json').read_text());pid=s['pid'];assert str(F/'code/npu_fair_queue_v6.py') in Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0')
children=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  av=p.read_bytes().decode().split('\0')
  assert not any(Path(v).name.startswith('cellot_native') or Path(v).name=='cellot_cpu_best_queue_v3.py' for v in av),'CellOT already running; preserve/adopt before transfer'
  assert not (any('score_expression' in v for v in av) and any('_CellOT/' in v for v in av)),'Active CellOT scorer; defer safe handoff'
  if any(str(F/'code') in v and 'native_trial' in v and v.endswith('.py') for v in av):children.append(int(p.parent.name))
 except (OSError,UnicodeDecodeError):pass
roster=json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'];datasets=[r['dataset'] for r in roster if r['model']=='CellOT' and r['status']=='REAL_PREDICTION_SCORED'];panel={r['dataset']:r for r in json.loads((F/'sources/Panel_Inventory.json').read_text())};completed=[]
for d in datasets:
 hp=list((F/'runs/best'/(d+'_CellOT')).glob('hpo*/fit.json'));assert len(hp) in [0,3],'No mixed-backend partial HPO cohort allowed'
 if hp:
  assert panel[d]['roles']['val']['rows']==0,'Completed HPO cohort must have frozen no-val default for this transfer'
  assert json.loads((F/'configs'/('CellOT_best_'+d+'_selected.json')).read_text())['selected_candidate']==0
  for p in hp:
   f=json.loads(p.read_text());assert f['steps']==100000 and f['stop_reason']=='official_100000_iterations' and f['total_seconds']<43200
for p in (F/'runs').glob('*/*_CellOT/*/fit.json'):
 completed.append(dict(path=str(p),fit_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),score_sha256=hashlib.sha256((p.parent/'scores.csv').read_bytes()).hexdigest() if (p.parent/'scores.csv').exists() else None))
out=F/'protocol'/('cellot_cpu_best_capacity_transfer_'+str(time.time_ns()));out.mkdir();(out/'old_npu_queue.json').write_text(json.dumps(s,indent=2));(out/'old_registry.json').write_bytes(regp.read_bytes());(out/'completed_untouched.json').write_text(json.dumps(completed,indent=2));os.kill(pid,signal.SIGTERM)
for _ in range(50):
 if not Path('/proc',str(pid)).exists():break
 time.sleep(.1)
else:raise RuntimeError('Previous NPU supervisor still active')
del reg['CellOT'];tmp=regp.with_suffix('.tmp');tmp.write_text(json.dumps(reg,indent=2));tmp.replace(regp)
with (F/'logs/NPU_fair_queue_v7.log').open('a') as log:npu=subprocess.Popen(['python3',str(F/'code/npu_fair_queue_v7.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
with (F/'logs/CellOT_CPU_best_queue_v3.log').open('a') as log:cpu=subprocess.Popen(['python3',str(F/'code/cellot_cpu_best_queue_v3.py'),'CellOT'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
r=dict(status='PENDING_CELLOT_BEST_NATIVE_CPU_BATCH_DISPATCHED',old_npu_supervisor=pid,new_npu_supervisor=npu.pid,new_cellot_cpu_supervisor=cpu.pid,cpu_workers=12,original_native_children_preserved=children,completed_cellot_fits_unchanged=len(completed),budget_board_unchanged=True,new_hpo_cohorts_all_cpu=True,completed_D048_hpo_native100000_no_val_default_preserved=True,core_algorithm_optimizer_loss_budget_thresholds_unchanged=True,resources='Global16 exclusive8core blocks,CPU12worker max alongside4 authorized NPU jobs; no reserved resources changed',decision_inputs='Only real native training-only CPU throughput probe,available CPU slots and queue latency; CPU per-step slower than historical NPU but independent spare cores can process pending jobs concurrently. No validation/test performance used for backend dispatch.',scope='Future/unstarted CellOT best tasks only. Actual CPU backend and source hashes recorded per fit; original budget board and all completed NPU HPO remain exact original artifacts. Different actual backends must be disclosed; no CPU/NPU FLOP equality or new NPU parity claimed.',checked_unix=time.time());(out/'receipt.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
