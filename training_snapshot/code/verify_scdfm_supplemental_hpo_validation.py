import hashlib,json,os,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];os.sched_setaffinity(0,set(range(128)));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();rows=[];processes=[]
cachepath=F/'protocol/scDFM_supplemental_validation_checkpoint_hash_cache.json';cache=json.loads(cachepath.read_text()) if cachepath.exists() else {};new_hash_checks=0
adapter=F/'code/scdfm_native_cpu_trial_v4.py';native_ast=json.loads(subprocess.check_output([str(F/'runtime/envs/npu_py310/bin/python'),str(F/'code/scdfm_native_validation_ast_digest.py')],text=True));assert native_ast['adapter_sha256']==sha(adapter);native_ast_sha=native_ast['native_validation_ast_sha256'];panels={x['dataset']:x for x in json.loads((F/'sources/Panel_Inventory.json').read_text())}
for p in (F/'runs').glob('*/*_scDFM/hpo_*_trainclock_v3/fit.json'):
 fit=json.loads(p.read_text())
 if fit.get('adapter_sha256')!=sha(adapter):continue
 if fit.get('best_validation_mse') is not None:continue
 receipt=p.parent/'postbudget_native_validation.json';r=json.loads(receipt.read_text()) if receipt.exists() else None
 if r:
  assert r['fit_sha256']==sha(p) and r['extra_optimizer_steps']==0 and r['test_expression_loaded'] is False and r['formal_fit_modified'] is False
  assert r['adapter_sha256']==fit['adapter_sha256'] and r['status']=='FROZEN_NATIVE_SAVED_HPO_VALIDATION_COMPLETE' and len(r['cpu_resource_lease']['cores'])==8
  assert r['adapter_sha256']==sha(adapter) and r['native_validation_ast_sha256']==native_ast_sha and r['native_training_source_sha256']==fit['training_source_sha256']
  panel=panels[fit['dataset']];assert r['validation_panel_sha256']==panel['roles']['val']['sha256'] and r['train_panel_sha256']==panel['roles']['train']['sha256']
  assert r['validation_condition_count']==len(set(map(str,panel['roles']['val']['labels']))-{'control'}) and r['checkpoint']=='last_checkpoint.pt' and r['validation_seconds']>0
  checkpoint=p.parent/r['checkpoint'];stat=checkpoint.stat();key=str(checkpoint);identity=dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns,ctime_ns=stat.st_ctime_ns,receipt_sha256=sha(receipt))
  if cache.get(key,{}).get('identity')!=identity:
   actual=sha(checkpoint);assert actual==r['checkpoint_sha256'];cache[key]=dict(identity=identity,checkpoint_sha256=actual);new_hash_checks+=1
  assert cache[key]['checkpoint_sha256']==r['checkpoint_sha256']
 rows.append(dict(path=str(p.parent),fit_sha256=sha(p),checkpoint_steps=fit['steps'],validation_complete=bool(r),validation_receipt_sha256=sha(receipt) if r else None))
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  av=p.read_bytes().decode().split('\0')
  if not any(str(F/'code'/('validate_scdfm_saved_hpo_checkpoint_v'+str(v)+'.py')) in av for v in [1,2]):continue
  out=Path(av[2]);s=out/'postbudget_native_validation_status.json';state=json.loads(s.read_text()) if s.exists() else {};cores=state.get('cpu_resource_lease',{}).get('cores',[])
  if cores:
   assert len(cores)==8 and set(cores)<=set(range(128))
   for t in p.parent.joinpath('task').iterdir():
    try:assert os.sched_getaffinity(int(t.name))<=set(cores)
    except ProcessLookupError:pass
  processes.append(dict(pid=int(p.parent.name),path=str(out),actual_leased=bool(cores),state=state.get('status','WAITING_FOR_GLOBAL_8CORE_LEASE'),extra_optimizer_steps=0))
 except (OSError,UnicodeDecodeError):pass
cachepath.write_text(json.dumps(cache,indent=2));pending=sum(not x['validation_complete'] for x in rows);r=dict(status='SAVED_HPO_NATIVE_VALIDATION_PENDING' if pending else 'SAVED_HPO_NATIVE_VALIDATION_EVIDENCE_VERIFIED',pending_validation_count=pending,completed_supplemental_validations=len(rows)-pending,new_checkpoint_hash_checks=new_hash_checks,rows=rows,processes=processes,fair_final_acceptance=False,scope='Separate frozen native validation of unchanged saved HPO checkpoints; waiting PIDs are not measured validation progress. Independent checkpoint SHA on each new/modified receipt or checkpoint, exact native validation AST and frozen panel identity checks; unchanged hash proof cached by size/mtime/ctime/receipt SHA. No extra training or budget acceptance waiver; original queue error archived in repair receipt.',checked_unix=time.time());(F/'protocol/scDFM_supplemental_hpo_validation_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'}))
