"""Read-only byte verification of frozen panel roles; no expression deserialization."""
import hashlib,json,time
from pathlib import Path
from resource_lease import acquire_cpu_block
F=Path(__file__).resolve().parents[1];lease,lock=acquire_cpu_block(8);rows=[];errors=[];inventory=F/'sources/Panel_Inventory.json'
for panel in json.loads(inventory.read_text()):
 for role,ref in panel['roles'].items():
  p=Path(ref['path']);h=hashlib.sha256()
  with p.open('rb') as f:
   for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
  row=dict(dataset=panel['dataset'],role=role,path=str(p),expected_sha256=ref['sha256'],actual_sha256=h.hexdigest(),matches=h.hexdigest()==ref['sha256']);rows.append(row)
  if not row['matches']:errors.append(row)
r=dict(status='FROZEN_PANEL_BYTES_PASS' if not errors else 'REVIEW_REQUIRED',datasets=len({r['dataset'] for r in rows}),role_files_checked=len(rows),errors=errors,rows=rows,inventory_sha256=hashlib.sha256(inventory.read_bytes()).hexdigest(),cpu_resource_lease=lease,scope='Byte hashes of existing frozen train/val/test/query NPZ against original Panel_Inventory. No test expressions decoded, no fitting, no change to splits/genes/endpoints. Original baseline provenance remains separately audited.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/frozen_panel_bytes_audit.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['rows','cpu_resource_lease']}))
