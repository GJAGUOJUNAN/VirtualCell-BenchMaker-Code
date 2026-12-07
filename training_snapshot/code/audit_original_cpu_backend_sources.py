"""Read-only provenance for original CPU-native methods; never fabricate NPU parity."""
import json,hashlib,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];versions=json.loads((F/'configs/current_trial_versions.json').read_text());models={'CellOracle':('celloracle_native_trial_v2.py','native.fit_GRN_for_simulation'), 'CMonge':('cmonge_native_trial_v2.py',"assert all(x.platform=='cpu' for x in jax.devices())"),'D-SPIN':('dspin_native_trial.py',"method='pseudo_likelihood'")};rows=[];errors=[]
for m,(name,marker) in models.items():
 source=F/'code'/name;code=source.read_text();assert marker in code;digest=hashlib.sha256(source.read_bytes()).hexdigest();suffix=versions.get(m,'')
 for p in (F/'runs').glob('*/*_'+m+'/repeat*/fit.json'):
  if suffix and not p.parent.name.endswith(suffix):continue
  if not (p.parent/'score_acceptance.json').exists():continue
  f=json.loads(p.read_text());issues=[]
  used_source=source
  if f.get('adapter_sha256')!=digest:
   archived=list((F/'sources/revisions').glob('*'+str(f.get('adapter_sha256'))+'.py'))+[q for q in (F/'code').glob('*native_trial*.py') if hashlib.sha256(q.read_bytes()).hexdigest()==f.get('adapter_sha256')]
   if len(archived)==1 and hashlib.sha256(archived[0].read_bytes()).hexdigest()==f.get('adapter_sha256') and marker in archived[0].read_text():used_source=archived[0]
   else:issues.append('Exact current or archived adapter source unresolved')
  if 'cpu' not in f.get('backend','').lower():issues.append('CPU backend metadata missing')
  if len(f.get('cpu_resource_lease',{}).get('cores',[]))!=8:issues.append('Exclusive8core receipt missing')
  if f.get('test_expression_loaded') is not False:issues.append('Test-input restriction receipt missing')
  r=dict(model=m,path=str(p.parent),backend=f.get('backend'),adapter=str(used_source),adapter_sha256=hashlib.sha256(used_source.read_bytes()).hexdigest(),native_cpu_source_marker=marker,fit_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),errors=issues);rows.append(r)
  if issues:errors.append(r)
r=dict(status='ORIGINAL_CPU_BACKEND_SOURCE_PROVENANCE_PASS' if not errors else 'REVIEW_REQUIRED',scored_trials_checked=len(rows),errors=errors,rows=rows,scope='Exact adapter-byte provenance plus native CPU call/assertions and recorded CPU backend/8core lease. Original CPU execution requires no CPU-to-NPU parity comparison. Does not establish algorithm suitability, complete dependency provenance, budget compliance, or final fairness.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/original_cpu_backend_source_evidence.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['rows','errors']}))
