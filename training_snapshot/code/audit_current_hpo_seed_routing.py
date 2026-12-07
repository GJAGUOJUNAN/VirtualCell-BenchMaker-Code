"""Audit frozen independent HPO selection and repeated seed routing without altering artifacts."""
import argparse,json,math,time,hashlib
from pathlib import Path
F=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument('--model');ap.add_argument('--dataset');ap.add_argument('--board',choices=['best','budget']);args=ap.parse_args()
def read(p):return json.loads(p.read_text()) if p.exists() else {}
versions=read(F/'configs/current_trial_versions.json');panels={x['dataset']:x for x in read(F/'sources/Panel_Inventory.json')};rows=[];errors=[]
source_hashes={hashlib.sha256(p.read_bytes()).hexdigest():p.name for p in (F/'code').glob('*native*trial*.py')}
for old in read(F/'sources/Priority96_Run_Status.json')['rows']:
 if old['status']!='REAL_PREDICTION_SCORED':continue
 m,d=old['model'],old['dataset'];suffix=versions.get(m,'')
 if (args.model and args.model!=m) or (args.dataset and args.dataset!=d):continue
 for board in ['best','budget']:
  if args.board and args.board!=board:continue
  root=F/'runs'/board/(d+'_'+m);fits={};fitpaths={};repeats=[];issues=[]
  for p in root.glob('*/fit.json'):
   if suffix and not p.parent.name.endswith(suffix):continue
   fit=read(p)
   if p.parent.name.startswith('hpo_'):fits[fit.get('candidate')]=fit;fitpaths[fit.get('candidate')]=p
   elif p.parent.name.startswith('repeat_'):repeats.append((p.parent,fit))
  selected=read(F/'configs'/(m+'_'+board+'_'+d+suffix+'_selected.json'));complete=set(fits)=={0,1,2};expected=None
  if complete:
   for c,f in fits.items():
    if f.get('seed')!=44089:issues.append('HPO seed mismatch '+str(c))
   if panels[d]['roles']['val']['rows']==0:expected=0
   else:
    vals=[]
    for c,f in fits.items():
     value=f.get('best_validation_mse')
     if value is None and m=='scDFM' and 'CPU' in f.get('backend',''):
      receipt=fitpaths[c].parent/'postbudget_native_validation.json';extra=read(receipt)
      if extra:
       digest=hashlib.sha256(receipt.read_bytes()).hexdigest();proven=next((x for x in read(F/'protocol/scDFM_supplemental_hpo_validation_verification.json').get('rows',[]) if x['path']==str(fitpaths[c].parent)),{})
       assert extra['fit_sha256']==hashlib.sha256(fitpaths[c].read_bytes()).hexdigest() and extra['extra_optimizer_steps']==0 and extra['test_expression_loaded'] is False and extra['formal_fit_modified'] is False
       assert proven.get('validation_complete') is True and proven['validation_receipt_sha256']==digest and extra['adapter_sha256']==f['adapter_sha256']
       if selected:
        declared=selected.get('supplemental_validation_evidence',{}).get(str(c),{});assert declared==dict(path=str(receipt),sha256=digest)
       value=extra['validation_mean_rna_mse']
     vals.append((value,c))
    if all(v is not None and math.isfinite(v) for v,c in vals):expected=min(vals)[1]
    else:issues.append('HPO validation metric missing/nonfinite')
  if selected:
   if not complete:issues.append('Selection without all3 current HPO fits')
   if expected is not None and selected.get('selected_candidate')!=expected:issues.append('Selected candidate differs from validation minimum/precommit')
   if m=='scDFM' and selected.get('supplemental_validation_evidence') and expected is not None and sorted(selected.get('validation_results',[]))!=sorted([[v,c] for v,c in vals]):issues.append('Declared validation results differ from native/verified supplemental evidence')
   if selected.get('test_used') is not False:issues.append('Selection lacks explicit test_used=false')
  if repeats and not selected:issues.append('Repeated fits without frozen selection')
  seeds=[]
  for p,f in repeats:
   seeds.append(f.get('seed'))
   if f.get('candidate')!=selected.get('selected_candidate'):issues.append('Repeat candidate mismatch '+p.name)
   if f.get('seed') not in [11017,22039,33071]:issues.append('Unexpected repeat seed '+p.name)
  if len(seeds)!=len(set(seeds)):issues.append('Duplicate repeated seed')
  routed_dirs=[p.name for p in root.glob('repeat_*') if p.is_dir() and (not suffix or p.name.endswith(suffix))]
  for name in routed_dirs:
   fields=name.split('_');candidate=int(fields[1][1:]);seed=int(fields[2][1:])
   if candidate!=selected.get('selected_candidate') or seed not in [11017,22039,33071]:issues.append('Pending/live repeat routing mismatch '+name)
  item=dict(model=m,dataset=d,board=board,hpo_complete=complete,expected_candidate=expected,selected_candidate=selected.get('selected_candidate'),completed_repeat_seeds=seeds,repeat_sources_resolved=sum(f.get('adapter_sha256') in source_hashes for p,f in repeats),errors=issues)
  item['routed_repeat_dirs_not_completed_count']=len(routed_dirs);item['selection_sha256']=hashlib.sha256((F/'configs'/(m+'_'+board+'_'+d+suffix+'_selected.json')).read_bytes()).hexdigest() if selected else None
  rows.append(item)
  if issues:errors.append(item)
r=dict(status='HPO_AND_SEED_ROUTING_PREFLIGHT_PASS' if not errors else 'REVIEW_REQUIRED',groups_checked=len(rows),complete_hpo_groups=sum(x['hpo_complete'] for x in rows),completed_repeat_fits=sum(len(x['completed_repeat_seeds']) for x in rows),three_seed_groups=sum(set(x['completed_repeat_seeds'])=={11017,22039,33071} for x in rows),errors=errors,rows=rows,scope='Current versions only; independently recomputed within each board; no test-based tuning, no biological inference or full fairness acceptance.',fair_final_acceptance=False,checked_unix=time.time())
tag='_'+'_'.join(x for x in [args.model,args.board,args.dataset] if x) if any([args.model,args.board,args.dataset]) else '';(F/'protocol'/('current_hpo_seed_routing_audit'+tag+'.json')).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'}))
