"""Read only completed native cache receipts and NPY headers; reuse native leased full-byte digest checks."""
import ast,hashlib,json,math,os,struct,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];os.sched_setaffinity(0,set(range(128)));panels={x['dataset']:x for x in json.loads((F/'sources/Panel_Inventory.json').read_text())};owned=next(x['datasets'] for x in json.loads((F/'configs/native_cpu_owned_scopes.json').read_text())['scopes'] if x['model']=='MAP');probe=json.loads((F/'protocol/MAP_native_CPU_throughput_probe.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();rows=[]
def header(p):
 with p.open('rb') as f:
  assert f.read(6)==b'\x93NUMPY';v=f.read(2);n=int.from_bytes(f.read(2 if v[0]==1 else 4),'little');h=ast.literal_eval(f.read(n).decode('utf-8' if v[0]==3 else 'latin1'));offset=f.tell()
 assert h['descr']=='<f4' and not h['fortran_order'];assert p.stat().st_size==offset+math.prod(h['shape'])*4
 return dict(shape=h['shape'],dtype=h['descr'],size_bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
for d in owned:
 root=F/'runtime/cache/MAP_native_cpu_v10'/d;rp=root/'receipt.json'
 if not rp.exists():continue
 r=json.loads(rp.read_text());assert r['device'].startswith('Native CPU full SE') and r['zero_training_subsample'];assert r['training_sha256']==panels[d]['roles']['train']['sha256'] and r['training_cells']==panels[d]['roles']['train']['rows'];assert r['cold_feature_preparation_seconds']>0
 for key in ['asset_se_sha256','asset_KG_sha256','asset_molecule_sha256']:assert r[key]==probe[key]
 cols=r['matched_columns'];assert len(cols)>=128 and cols==sorted(set(cols));expected={'control_tokens.npy':(r['training_controls'],len(cols),2048),'training_embeddings.npy':(r['training_cells'],2048),'static_esm.npy':(len(cols),2048)};files=[]
 for name,shape in expected.items():
  h=header(root/name);assert (tuple(h['shape'])==shape if name!='static_esm.npy' else len(h['shape'])==2 and h['shape'][0]==len(cols) and h['shape'][1]>0) and len(r['cache_files_sha256'][name])==64,(name,h['shape'],shape);files.append(dict(name=name,metadata=h,native_leased_digest=r['cache_files_sha256'][name]))
 rows.append(dict(dataset=d,training_cells=r['training_cells'],cold_preparation_seconds=r['cold_feature_preparation_seconds'],receipt_sha256=sha(rp),files=files))
s=dict(status='NATIVE_CPU_MAP_COMPLETE_COLD_CACHE_PROVENANCE_AND_ARRAY_HEADERS_VERIFIED',completed_cpu_cache_datasets=len(rows),completed_encoded_training_cells=sum(x['training_cells'] for x in rows),rows=rows,scope='Frozen train SHA/row count, exact CPU asset identities, full F32 token/embedding shapes/filesizes; static ESM width recorded from its native array rather than assumed equal to SE output width and positive measured cold cost. Full-array checksums are those already computed and asserted under native8core cache builder/loader; this stdlib management audit independently checks receipt/metadata, does not rehash unchanged multiGB arrays or claim independent numerical/byte-hash recomputation.',checked_unix=time.time());(F/'protocol/MAP_CPU_cold_cache_progress_verification.json').write_text(json.dumps(s,indent=2));print(json.dumps({k:v for k,v in s.items() if k!='rows'}))
