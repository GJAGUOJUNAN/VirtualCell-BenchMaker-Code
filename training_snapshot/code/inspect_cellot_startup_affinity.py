import json,os
from pathlib import Path
F=Path(__file__).resolve().parents[1]
for name in ['NPU_Fair_Queue_Status.json','CellOT_Queue_Status.json']:
 s=json.loads((F/name).read_text());pid=s['pid'];print(name,pid,sorted(os.sched_getaffinity(pid)))
for p in (F/'runs/best').glob('*_CellOT/*/process_handle.json'):
 h=json.loads(p.read_text());pid=h['pid'];q=Path('/proc',str(pid))
 try:cmd=(q/'cmdline').read_bytes().decode()
 except OSError:continue
 if 'cellot_native_cpu_trial_v3.py' not in cmd:continue
 st=p.parent/'status.json';s=json.loads(st.read_text()) if st.exists() else {};print('CPU_CHILD',pid,'mask',sorted(os.sched_getaffinity(pid)),'state',s.get('status'),'lease',s.get('cpu_resource_lease'),'wait',(q/'wchan').read_text().strip())
