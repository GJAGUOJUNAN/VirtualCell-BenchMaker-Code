"""Run with the native validator interpreter: AST serialization differs across Python versions."""
import ast,hashlib,json,sys
from pathlib import Path
p=Path(__file__).resolve().parent/'scdfm_native_cpu_trial_v4.py';main=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='main');body=next(n for n in main.body if isinstance(n,ast.Try)).body;defs=[n for n in body if isinstance(n,ast.FunctionDef) and n.name in ['predict','validate']];assert {n.name for n in defs}=={'predict','validate'}
print(json.dumps(dict(python=sys.version,adapter_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),native_validation_ast_sha256=hashlib.sha256(ast.dump(ast.Module(body=defs,type_ignores=[]),include_attributes=False).encode()).hexdigest())))
