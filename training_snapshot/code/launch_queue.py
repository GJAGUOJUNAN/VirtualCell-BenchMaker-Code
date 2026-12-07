import argparse,json,subprocess
from pathlib import Path
F=Path(__file__).resolve().parents[1];ap=argparse.ArgumentParser();ap.add_argument('model',choices=['GPerturb','CellOracle','D-SPIN','CPA','CMonge']);a=ap.parse_args();name={'GPerturb':'gperturb_queue.py','CellOracle':'celloracle_queue.py','D-SPIN':'dspin_queue.py','CPA':'npu_model_queue.py','CMonge':'cpu_model_queue.py'}[a.model];p=F/(a.model+'_Queue_Status.json')
if p.exists():
 st=json.loads(p.read_text())
 try:
  if name in Path('/proc',str(st.get('pid',-1)),'cmdline').read_bytes().decode(errors='replace'):raise SystemExit('Queue already alive')
 except OSError:pass
command=['python3',str(F/'code'/name)]+([a.model] if name in ['npu_model_queue.py','cpu_model_queue.py'] else [])
with (F/'logs'/(a.model+'_queue.log')).open('a') as log:child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('DETACHED_QUEUE',a.model,child.pid)
