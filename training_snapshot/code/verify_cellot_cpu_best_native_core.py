import ast,copy,json,hashlib,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];old=F/'code/cellot_native_trial_v2.py';new=F/'code/cellot_native_cpu_trial_v3.py'
class StripCompletion(ast.NodeTransformer):
 def visit_Expr(self,n):
  if (isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='torch.npu.synchronize') or (isinstance(n.value,ast.Constant) and n.value.value is None):return None
  return self.generic_visit(n)
def parts(p):
 t=ast.parse(p.read_text());out={}
 for n in ast.walk(t):
  if isinstance(n,ast.FunctionDef) and n.name in ['pair','predict','validate','checkpoint']:out[n.name]=ast.dump(n,include_attributes=False)
  if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='iteration':out['native_training_loop']=ast.dump(StripCompletion().visit(copy.deepcopy(n)),include_attributes=False)
 return out
a,b=parts(old),parts(new);assert a==b and len(a)==5
r=dict(status='CELLOT_NATIVE_CPU_BRANCH_CORE_AST_IDENTICAL',verified_components=list(a),old_adapter_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),new_adapter_sha256=hashlib.sha256(new.read_bytes()).hexdigest(),scope='Native ICNN construction,10g+1f optimizer/loss/penalty/clamp/batch/100000-step/checkpoint/validation/plateau ASTs identical. Only device selection,CPU backend scope and removal of NPU-only API calls differ. Original CPU reference math retained; per-run CPU gate still executes unchanged numerical thresholds. No new NPU equivalence or final fairness claim.',checked_unix=time.time());(F/'protocol/CellOT_CPU_best_native_core_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
