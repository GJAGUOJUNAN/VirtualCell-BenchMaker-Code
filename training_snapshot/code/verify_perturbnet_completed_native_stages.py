"""Verify actual completed native PerturbNet stages and both-board seed coverage."""
import json,hashlib,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];repo=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/PerturbNet/repo');digest=hashlib.sha256((F/'code/perturbnet_native_trial_v2.py').read_bytes()).hexdigest();rows=[];groups={};errors=[]
for p in (F/'runs').glob('*/*_PerturbNet/*/fit.json'):
 f=json.loads(p.read_text());issues=[];root=p.parent;phase='hpo' if root.name.startswith('hpo') else 'repeat';key=(f['dataset'],f['board'],phase);groups.setdefault(key,[]).append(f)
 if f.get('adapter_sha256')!=digest:issues.append('Adapter SHA mismatch')
 if not all((f.get(k) or 0)>0 for k in ['scvi_epochs','genotype_steps','steps']):issues.append('Native stage training evidence incomplete')
 if f.get('native_caps')!={'scvi':500,'genotype':500,'flow':45}:issues.append('Native caps differ')
 if f.get('test_expression_loaded') is not False or f.get('query_controls_used_for_hpo') is not False:issues.append('Frozen input scope differs')
 if not (root/'last_checkpoint.pt').is_file():issues.append('Native checkpoint missing')
 for name,value in f.get('source_hashes',{}).items():
  if hashlib.sha256((repo/name).read_bytes()).hexdigest()!=value:issues.append('Native dependency source changed '+name)
 if phase=='repeat':
  a=json.loads((root/'score_acceptance.json').read_text())
  for field,name in [('prediction_sha256','predictions.npz'),('scores_sha256','scores.csv')]:
   if hashlib.sha256((root/name).read_bytes()).hexdigest()!=a[field]:issues.append('Scored artifact hash mismatch '+name)
 rows.append(dict(path=str(root),phase=phase,scvi_epochs=f.get('scvi_epochs'),genotype_steps=f.get('genotype_steps'),flow_steps=f.get('steps'),errors=issues))
 if issues:errors.append(rows[-1])
for (d,b,phase),fits in groups.items():
 actual={f['candidate'] if phase=='hpo' else f['seed'] for f in fits};expected={0,1,2} if phase=='hpo' else {11017,22039,33071}
 if len(fits)!=3 or actual!=expected:errors.append(dict(dataset=d,board=b,phase=phase,issue='Incomplete3candidate/seed coverage'))
assert len(rows)==36 and len(groups)==12,'Expected all3 datasets x2boards x(HPO3+repeat3)'
r=dict(status='PERTURBNET_NATIVE_STAGES_AND_BOTH_BOARDS_COMPLETE' if not errors else 'REVIEW_REQUIRED',actual_fits=len(rows),scored_repeats=sum(r['phase']=='repeat' for r in rows),errors=errors,rows=rows,scope='Actual SCVI/genotype/flow stage progress, exact adapter/dependency hashes, native checkpoints and scored prediction hashes. Native CPU stage-budget design retained; separate resource/method/fairness final audit remains pending.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/PerturbNet_completed_native_stage_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'}))
