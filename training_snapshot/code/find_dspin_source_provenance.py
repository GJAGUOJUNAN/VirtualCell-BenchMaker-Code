import json,hashlib
from pathlib import Path
F=Path(__file__).resolve().parents[1];r=json.loads((F/'protocol/original_cpu_backend_source_evidence.json').read_text());expected=set()
for row in r['errors']:
 f=json.loads((Path(row['path'])/'fit.json').read_text());expected.add(f['adapter_sha256'])
print('EXPECTED',sorted(expected));matches=[]
for p in F.rglob('*'):
 if not p.is_file() or p.suffix not in ['.py','.txt','.json'] or p.stat().st_size>1500000:continue
 try:
  b=p.read_bytes();digest=hashlib.sha256(b).hexdigest()
  if digest in expected:matches.append(str(p))
 except OSError:pass
print('EXACT_ARCHIVED_SOURCE_MATCHES',matches)
