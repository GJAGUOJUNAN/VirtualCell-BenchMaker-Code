"""Read-only source/control evidence for remaining reported budget overruns; no historical clocks invented."""
import ast,csv,json,hashlib,time,collections
from pathlib import Path
from resource_lease import acquire_cpu_block
F=Path(__file__).resolve().parents[1];lease,lock=acquire_cpu_block(8);E=Path('/home/gja/最终版_Benchmark_运行环境/models/repos');sources={hashlib.sha256(p.read_bytes()).hexdigest():p for base in [F/'code',F/'sources/revisions'] for p in base.glob('*.py')};cfg=json.loads((F/'protocol/effective_protocol.json').read_text());rows=[];errors=[]
specs={'TIGON':(E/'TIGON/repo',{'source_sha256':'utility.py'}),'scChronos':(E/'scChronos/repo',{'source_sha256':'scchronos/model.py','loss_source_sha256':'scchronos/losses.py','training_source_sha256':'scripts/train_scchronos.py'}),'PROFET':(E/'PROFET/repo/PROFET',{'native_GPA_source_sha256':'models/discriminator.py','native_field_source_sha256':'models/velocityfield.py','native_force_matching_source_sha256':'run_ForceMatching.py'})}
for rec in csv.DictReader((F/'results/PROVISIONAL_Current_Resource_Audit.csv').open()):
 m=rec['model']
 if m not in specs or float(rec['reported_charge_over_cap_seconds'] or 0)<=0:continue
 run=Path(rec['path']);p=run/'fit.json';f=json.loads(p.read_text());source=sources.get(f.get('adapter_sha256'));issues=[];gate_line=None;mechanism=None
 if source is None:issues.append('Exact adapter source unresolved')
 else:
  tree=ast.parse(source.read_text());loops=[]
  for n in ast.walk(tree):
   if isinstance(n,ast.For) and n.body and isinstance(n.body[0],ast.If):
    first=n.body[0]
    if 'time.monotonic() - beg >= cap' in ast.unparse(first.test) and any(isinstance(x,ast.Break) for x in ast.walk(first)):loops.append(n)
  if len(loops)!=1:issues.append('Unique native pre-update cap guard unresolved')
  else:
   loop=loops[0];gate_line=loop.body[0].lineno;calls=[ast.unparse(n.func) for n in ast.walk(loop) if isinstance(n,ast.Call)]
   if m=='TIGON':
    cpu=any(isinstance(n,ast.Assign) and isinstance(n.value,ast.Constant) and n.value.value=='cpu' and any(isinstance(t,ast.Name) and t.id=='dev' for t in n.targets) for n in ast.walk(tree))
    if cpu and 'opt.step' in calls and 'cpu' in str(f.get('backend','')).lower():
     mechanism='Exact recorded native PyTorch CPU dev assignment/eager opt.step; source-based synchronous-completion inference'
    elif 'opt.step' in calls and 'torch.npu.synchronize' in calls and (f.get('peak_npu_allocated_bytes') or 0)>0 and f.get('card') in [0,4,6,7]:
     mechanism='Historical native NPU HPO with recorded allocation/authorized card and explicit torch.npu.synchronize before next cap guard'
    else:issues.append('Native synchronous optimizer backend path unresolved')
   elif m=='scChronos':
    if 'opt.step' not in calls or 'torch.npu.synchronize' not in calls:issues.append('NPU optimizer completion barrier unresolved')
    mechanism='Explicit native optimizer update followed by torch.npu.synchronize before next cap guard'
   else:
    if 'vf.train' not in calls or not any(isinstance(n,ast.Assert) and 'float(loss)' in ast.unparse(n.test) for n in ast.walk(loop)) or not (f.get('force_matching_steps') or 0)>0:issues.append('Completed TF force-matching update unresolved')
    mechanism='Native TensorFlow CPU vf.train loss converted to Python float each iteration; completion inference from source/API semantics; final save_weights included in reported training scope'
 expected=cfg['training_budget_seconds' if rec['board']=='budget' else 'training_best_seconds']
 if f.get('budget_cap_seconds')!=expected:issues.append('Recorded cap differs from effective protocol')
 base,fields=specs[m];dep=[]
 for field,name in fields.items():
  q=base/name;actual=hashlib.sha256(q.read_bytes()).hexdigest();dep.append(dict(field=field,path=str(q),actual_sha256=actual))
  if f.get(field)!=actual:issues.append('Recorded native dependency SHA mismatch '+field)
 row=dict(model=m,path=str(run),fit_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),adapter_sha256=f.get('adapter_sha256'),exact_source_path=str(source),pre_update_cap_guard_line=gate_line,native_completion_mechanism=mechanism,dependency_sources=dep,reported_over_cap_seconds=float(rec['reported_charge_over_cap_seconds']),source_policy_verified=not issues,historical_exact_step_clocks_available=False,errors=issues);rows.append(row)
 if issues:errors.append(row)
r=dict(status='NATIVE_PRE_UPDATE_STOP_POLICY_SOURCE_EVIDENCE_PASS' if not errors else 'SOURCE_REVIEW_REQUIRED',fits_reviewed=len(rows),by_model=dict(collections.Counter(x['model'] for x in rows)),errors=errors,rows=rows,cpu_resource_lease=lease,derivation='Conditional on the exact recorded adapter/native source executing as recorded: gate elapsed<cap before each native update, and previous update complete before next gate. A last native update may cross cap under the original between-step policy; no arbitrary seconds tolerance introduced. Source-control proof and historical exact duration telemetry are distinct. PROFET reported training scope additionally includes post-loop save overhead.',scope='Source/declared cap/native dependency control evidence only. No historical step timestamps backfilled, no optimizer-time duration independently measured, no full fairness acceptance, no change to data/algorithm/budget/score.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/native_step_cap_source_policy_review.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['rows','cpu_resource_lease']}))
