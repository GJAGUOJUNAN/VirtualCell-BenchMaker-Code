import json,hashlib
from pathlib import Path
F=Path(__file__).resolve().parents[1];r=json.loads((F/'protocol/current_adapter_source_provenance_audit.json').read_text());expected={x['recorded_adapter_sha256'] for x in r['unresolved_fits']};print('EXPECTED',sorted(expected))
for x in r['unresolved_fits'][:2]:
 p=Path(x['path']);f=json.loads(p.read_text());h=p.parent/'process_handle.json';print('EXAMPLE',str(p),json.loads(h.read_text()) if h.exists() else None)
for base in [F/'sources',F/'protocol',F/'code']:
 for p in base.rglob('*'):
  if p.is_file() and p.suffix in ['.py','.txt'] and p.stat().st_size<1000000:
   digest=hashlib.sha256(p.read_bytes()).hexdigest()
   if digest in expected:print('EXACT_MATCH',digest,str(p))
