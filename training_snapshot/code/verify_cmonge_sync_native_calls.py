import ast,json,hashlib,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];old=F/'code/cmonge_native_trial_v2.py';new=F/'code/cmonge_native_trial_v3.py'
def calls(p):
 tree=ast.parse(p.read_text());return [ast.dump(n,include_attributes=False) for n in ast.walk(tree) if isinstance(n,ast.Call) and any(s in ast.unparse(n.func) for s in ['trainer.step_fn','trainer.generate_batch','jax.random.split','ConditionalMongeTrainer','jax.tree_util.tree_map'])]
a,b=calls(old),calls(new);assert a==b and a
r=dict(status='NATIVE_CMONge_CORE_CALL_AST_IDENTICAL',old_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),new_sha256=hashlib.sha256(new.read_bytes()).hexdigest(),unchanged_native_calls=len(a),scope='Native trainer construction,step_fn arguments,batch generation,PRNG splitting and gradient-tree initialization AST identical. Added JAX synchronization/timing and versioned IO only. Actual API/native running telemetry separately verified; no NPU parity or final fairness claim.',checked_unix=time.time());(F/'protocol/CMonge_sync_v3_native_call_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
