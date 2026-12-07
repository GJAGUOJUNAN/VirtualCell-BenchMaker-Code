import json,os,time,hashlib
from pathlib import Path
F=Path(__file__).resolve().parents[1];rows=[];errors=[]
for p in (F/'runs/best').glob('*_CellOT/*/status.json'):
 s=json.loads(p.read_text());pid=s.get('pid');proc=Path('/proc',str(pid))
 try:cmd=(proc/'cmdline').read_bytes().decode()
 except OSError:continue
 if str(F/'code/cellot_native_cpu_trial_v3.py') not in cmd:continue
 cores=s.get('cpu_resource_lease',{}).get('cores',[]);notes=[]
 if len(cores)!=8 or not set(cores)<=set(range(128)):notes.append('Invalid CPU block')
 for t in (proc/'task').iterdir():
  try:
   if not os.sched_getaffinity(int(t.name))<=set(cores):notes.append('Thread outside lease')
  except ProcessLookupError:pass
 if s.get('card') is not None or 'CPU' not in s.get('backend',''):notes.append('Incorrect actual CPU backend declaration')
 gate=p.parent/'backend_parity.json';g=json.loads(gate.read_text()) if gate.exists() else {}
 if gate.exists() and g.get('status')!='NATIVE_CELLOT_CPU_TRANSPORT_SECOND_ORDER_GRADIENT_PASS':notes.append('Unexpected native CPU gate')
 if s.get('status')=='REVIEW_REQUIRED':notes.append(s.get('error','Native error'))
 rss=next((int(x.split()[1]) for x in (proc/'status').read_text().splitlines() if x.startswith('VmRSS:')),None)
 row=dict(pid=pid,path=str(p.parent),status=s.get('status'),steps=s.get('steps'),cores=cores,native_cpu_gate_pass=bool(g),rss_kib=rss,errors=notes);rows.append(row)
 if notes:errors.append(row)
seen=set()
for row in rows:
 if seen&set(row['cores']):errors.append(dict(issue='Duplicate CPU lease',pid=row['pid']))
 seen.update(row['cores'])
receipts=sorted((F/'protocol').glob('cellot_cpu_best_capacity_transfer_*/completed_untouched.json'));old=json.loads(receipts[-1].read_text()) if receipts else []
for row in old:
 p=Path(row['path'])
 if hashlib.sha256(p.read_bytes()).hexdigest()!=row['fit_sha256']:errors.append(dict(issue='Old fit changed',path=str(p)))
 if row['score_sha256'] and hashlib.sha256((p.parent/'scores.csv').read_bytes()).hexdigest()!=row['score_sha256']:errors.append(dict(issue='Old score changed',path=str(p.parent)))
r=dict(status='PASS' if not errors else 'REVIEW_REQUIRED',live_cpu_jobs=len(rows),native_cpu_gates_passed=sum(x['native_cpu_gate_pass'] for x in rows),old_completed_fits_hash_unchanged=len(old),errors=errors,rows=rows,scope='Actual CPU native gates,8core per-thread affinity,job uniqueness and preserved original fit/score bytes. Not completed training/scoring or final fairness acceptance.',checked_unix=time.time());(F/'protocol/CellOT_CPU_best_runtime_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'}))
