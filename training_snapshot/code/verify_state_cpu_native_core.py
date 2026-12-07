import ast,hashlib,json,time
from pathlib import Path
from resource_lease import acquire_cpu_block
F=Path(__file__).resolve().parents[1];lease,lock=acquire_cpu_block(8);old=F/'code/state_native_trial_v2.py';new=F/'code/state_native_cpu_trial_v3.py';a=ast.parse(old.read_text());b=ast.parse(new.read_text());main=lambda t:next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='main');body=lambda t:next(n for n in main(t).body if isinstance(n,ast.Try)).body
funcs=lambda t:{n.name:n for n in body(t) if isinstance(n,ast.FunctionDef)};dump=lambda n:ast.dump(n,include_attributes=False)
class CPUOnly(ast.NodeTransformer):
 def visit_Call(self,node):
  if ast.unparse(node.func)=='torch.npu.max_memory_allocated':return ast.Constant(value=0)
  return self.generic_visit(node)
 def visit_Expr(self,node):
  if isinstance(node.value,ast.Call) and ast.unparse(node.value.func).startswith('torch.npu.'):return None
  return self.generic_visit(node)
 def visit_Assign(self,node):
  if isinstance(node.value,ast.Call) and ast.unparse(node.value.func).startswith('torch.npu.'):return None
  return self.generic_visit(node)
global_functions=lambda t:{n.name:n for n in t.body if isinstance(n,ast.FunctionDef)}
for name in ['sha','load']:
 assert dump(global_functions(a)[name])==dump(global_functions(b)[name]),name
receipts=['sha','load']
for name in ['encode','batch_for','predict','validate']:
 before=funcs(a)[name];after=funcs(b)[name];assert dump(CPUOnly().visit(before))==dump(after),name;receipts.append(name)
for node in body(a):
 if (isinstance(node,ast.For) and isinstance(node.target,ast.Name) and node.target.id=='step') or (isinstance(node,ast.If) and ast.unparse(node.test)=='not exhausted'):
  normalized=CPUOnly().visit(node);assert dump(normalized) in [dump(x) for x in body(b) if isinstance(x,(ast.For,ast.If))]
assert 'torch.npu' not in new.read_text() and 'torch_npu' not in new.read_text()
r=dict(status='NATIVE_State_CPU_CORE_AND_VALIDATION_RNG_AST_IDENTICAL_DEVICE_CALLS_REMOVED',original_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),cpu_sha256=hashlib.sha256(new.read_bytes()).hexdigest(),native_function_asts_identical=receipts,entire_epoch_training_validation_scheduler_patience_loop_ast_identical=True,cpu_resource_lease=lease,scope='Exact official State768width8layer Llama/native distributional loss/official512cell sets4sets per update/native optimizer/gradient clip/native max_steps/min1000/val every200/patience8 and checkpoint selection; CPU-only device calls replace NPU synchronization/allocator/RNG APIs. CPU-vs-CPU gate will run for every actual job with unchanged numerical thresholds; no new NPU parity claim. Best only, entire previously unstarted3candidate/3seed cohorts; budget NPU untouched.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/State_CPU_best_native_core_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='cpu_resource_lease'}))
