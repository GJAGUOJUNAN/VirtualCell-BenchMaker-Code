"""Recover an exact recorded historical source by a bounded known cap/import revision search."""
import json,hashlib,itertools,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];target='f81edbc127f37fdfeceabd941f3d338078a04dfaedf0249bc3fc303cfe7e1b8b';src=F/'code/cpa_native_trial.py';text=src.read_text();match=None;tested=0
for old_import in ['from resource_lease import acquire_cpu_block','from resource_lease import acquire_cpu_block,budget_for_board']:
 for cap in ["1800 if a.board=='budget' else 14400","1800 if a.board=='budget' else 43200","(1800 if a.board=='budget' else 14400)","(1800 if a.board=='budget' else 43200)","1800 if a.board=='budget' else 14400.","budget_for_board(a.board)"]:
  t=text.replace('from resource_lease import acquire_cpu_block,budget_for_board',old_import).replace('cap=budget_for_board(a.board)','cap='+cap)
  for newline,bom in itertools.product(['\n','\r\n'],[False,True]):
   b=(('\ufeff' if bom else '')+t.replace('\n',newline)).encode();tested+=1
   if hashlib.sha256(b).hexdigest()==target:match=(b,old_import,cap,newline,bom)
if match:
 b,old_import,cap,newline,bom=match;p=F/'sources/revisions'/('cpa_native_trial_'+target+'.py');assert not p.exists() or p.read_bytes()==b
 if not p.exists():p.write_bytes(b)
 r=dict(status='EXACT_HISTORICAL_SHA_SOURCE_RECOVERED',recorded_sha256=target,source_path=str(p),derived_from_current_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),reconstruction='Bounded prior cap-helper import/cap expression and newline/BOM variants; archived only after exact SHA match against immutable existing fit metadata.',old_import=old_import,cap_expression=cap,newline=repr(newline),bom=bom,tested=tested,fit_artifacts_unchanged=True,checked_unix=time.time());(F/'protocol/CPA_historical_source_recovery.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
else:print(json.dumps(dict(status='UNRESOLVED_NO_SOURCE_WRITTEN',tested=tested,target=target)))
