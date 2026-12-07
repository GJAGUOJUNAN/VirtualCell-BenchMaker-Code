"""Resolve recorded adapter SHA against preserved exact source bytes, never backfill fits."""
import hashlib,json,time,collections
from pathlib import Path
F=Path(__file__).resolve().parents[1];versions=json.loads((F/'configs/current_trial_versions.json').read_text());sources=collections.defaultdict(list)
for base in [F/'code',F/'sources/revisions']:
 for p in base.glob('*.py'):
  sources[hashlib.sha256(p.read_bytes()).hexdigest()].append(str(p))
rows=[];unresolved=[]
for p in (F/'runs').glob('*/*/*/fit.json'):
 model=p.parent.parent.name.split('_',1)[1];suffix=versions.get(model,'')
 if suffix and not p.parent.name.endswith(suffix):continue
 f=json.loads(p.read_text());digest=f.get('adapter_sha256');matches=sources.get(digest,[]);row=dict(model=model,path=str(p),recorded_adapter_sha256=digest,exact_source_paths=matches,exact_source_resolved=bool(matches));rows.append(row)
 if not matches:unresolved.append(row)
r=dict(status='CURRENT_ADAPTER_SOURCE_PROVENANCE_PASS' if not unresolved else 'SOURCE_PROVENANCE_REVIEW_REQUIRED',current_fits_checked=len(rows),resolved_fits=sum(r['exact_source_resolved'] for r in rows),unresolved_fits=unresolved,rows=rows,scope='Exact recorded adapter SHA resolved against current code and preserved revisions. No historical fit modified; does not establish source algorithm correctness, dependency identity, native package provenance, budget compliance or final fairness.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/current_adapter_source_provenance_audit.json').write_text(json.dumps(r,indent=2));print(json.dumps(dict(status=r['status'],current_fits_checked=len(rows),resolved_fits=r['resolved_fits'],unresolved_count=len(unresolved),unresolved_models=dict(collections.Counter(x['model'] for x in unresolved)))))
