import argparse,fcntl,hashlib,json,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];ap=argparse.ArgumentParser();ap.add_argument('model');ap.add_argument('adapter');ap.add_argument('scorer');a=ap.parse_args()
roster=json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'];assert a.model in {x['model'] for x in roster}
for name in [a.adapter,a.scorer]:assert Path(name).name==name and (F/'code'/name).is_file()
with (F/'protocol/npu_registry.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);p=F/'configs/npu_native_registry.json';registry=json.loads(p.read_text());entry=[a.adapter,a.scorer]
 if a.model in registry:assert registry[a.model]==entry,'Existing adapter immutable; explicitly version and resume after compatibility review'
 else:registry[a.model]=entry
 tmp=p.with_suffix('.json.tmp');tmp.write_text(json.dumps(registry,indent=2));tmp.replace(p)
 receipt=dict(model=a.model,adapter=a.adapter,scorer=a.scorer,adapter_sha256=hashlib.sha256((F/'code'/a.adapter).read_bytes()).hexdigest(),scorer_sha256=hashlib.sha256((F/'code'/a.scorer).read_bytes()).hexdigest(),unix=time.time(),actual_backend_parity_required_before_training=True)
 (F/'protocol'/('native_registration_'+a.model+'_'+str(time.time_ns())+'.json')).write_text(json.dumps(receipt,indent=2))
print('NATIVE_ADAPTER_REGISTERED',a.model)
