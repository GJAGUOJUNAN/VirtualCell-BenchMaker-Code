import json,hashlib,time
from pathlib import Path
from resource_lease import acquire_cpu_block
F=Path(__file__).resolve().parents[1];lease,lock=acquire_cpu_block(8);repo=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/TIGON/repo');rows=[];groups={};errors=[];backends={};sources={hashlib.sha256(p.read_bytes()).hexdigest():str(p) for base in [F/'code',F/'sources/revisions'] for p in base.glob('*tigon*native*trial*.py')}
for p in (F/'runs').glob('*/*_TIGON/*/fit.json'):
 f=json.loads(p.read_text());phase='hpo' if p.parent.name.startswith('hpo') else 'repeat';groups.setdefault((f['dataset'],f['board'],phase),[]).append(f);issues=[]
 if f.get('adapter_sha256') not in sources:issues.append('Exact native adapter SHA unresolved')
 if (f.get('steps') or 0)<=0:issues.append('No actual optimizer steps')
 if f.get('source_sha256')!=hashlib.sha256((repo/'utility.py').read_bytes()).hexdigest():issues.append('Native UOT source SHA changed')
 if f.get('test_expression_loaded') is not False:issues.append('Frozen test input receipt missing')
 if len(f.get('cpu_resource_lease',{}).get('cores',[]))!=8:issues.append('Exclusive8core lease missing')
 if not (p.parent/'last_checkpoint.pt').exists():issues.append('Native checkpoint missing')
 if phase=='repeat':
  a=json.loads((p.parent/'score_acceptance.json').read_text())
  for key,name in [('prediction_sha256','predictions.npz'),('scores_sha256','scores.csv')]:
   if hashlib.sha256((p.parent/name).read_bytes()).hexdigest()!=a[key]:issues.append('Scored artifact SHA mismatch '+name)
 backend='NPU' if (f.get('peak_npu_allocated_bytes') or 0)>0 and f.get('card') in [0,4,6,7] else 'CPU' if 'cpu' in str(f.get('backend','')).lower() else 'UNRESOLVED'
 if backend=='UNRESOLVED':issues.append('Actual backend metadata unresolved')
 if phase=='repeat' and backend!='CPU':issues.append('Unexpected non-CPU repeat backend')
 gate=json.loads((p.parent/'backend_parity.json').read_text())
 if 'PASS' not in gate.get('status',''):issues.append('Native gradient gate missing')
 backends[backend]=backends.get(backend,0)+1
 row=dict(path=str(p.parent),phase=phase,actual_backend=backend,steps=f.get('steps'),errors=issues);rows.append(row)
 if issues:errors.append(row)
for (d,b,phase),fits in groups.items():
 expected={0,1,2} if phase=='hpo' else {11017,22039,33071};actual={f['candidate'] if phase=='hpo' else f['seed'] for f in fits}
 if len(fits)!=3 or actual!=expected:errors.append(dict(dataset=d,board=b,phase=phase,issue='Incomplete3candidate/seed coverage'))
assert len(rows)==60 and len(groups)==20,'Expected5datasets x2boards x6fits'
r=dict(status='TIGON_NATIVE_ALL_TASKS_AND_BOTH_BOARDS_COMPLETE' if not errors else 'REVIEW_REQUIRED',actual_fits=60,scored_repeats=30,actual_backend_fit_counts=backends,errors=errors,rows=rows,cpu_resource_lease=lease,scope='Actual native optimizer/checkpoint/input and exact adapter/UOT source provenance. Historical D008 budget3 HPO fit records use authorized NPU with original gradient gates; other57 fits including all30 scored repeats use native CPU. D008 has no validation data and frozen default candidate0; no backend label backfilled in fits. Full resource/fairness acceptance remains separate.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/TIGON_all_native_tasks_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['rows','cpu_resource_lease']}))
