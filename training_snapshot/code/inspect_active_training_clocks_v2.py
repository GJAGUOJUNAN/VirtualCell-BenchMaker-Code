import json,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];q=json.loads((F/'NPU_Fair_Queue_Status.json').read_text())
versions=json.loads((F/'configs/current_trial_versions.json').read_text())
for m,b,d,c,s,phase in q['active_jobs']:
 p=F/'runs'/b/(d+'_'+m)/(phase+'_c'+str(c)+'_s'+str(s)+versions.get(m,''));st=json.loads((p/'status.json').read_text()) if (p/'status.json').exists() else {};tr=p/'training_trace.json';trace=json.loads(tr.read_text()) if tr.exists() else []
 print(json.dumps(dict(model=m,dataset=d,board=b,phase=phase,pid=st.get('pid'),status_age_seconds=time.time()-(p/'status.json').stat().st_mtime if (p/'status.json').exists() else None,cap=st.get('budget_cap_seconds'),steps=st.get('steps'),elapsed=st.get('elapsed_seconds'),last_trace=trace[-1] if trace else None)))
