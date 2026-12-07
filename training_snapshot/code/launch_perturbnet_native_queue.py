import json,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];script=F/'code/perturbnet_queue.py'
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  if str(script) in p.read_bytes().decode().split('\0'):raise SystemExit('QUEUE_ALREADY_RUNNING '+p.parent.name)
 except (OSError,UnicodeDecodeError):pass
with (F/'logs/PerturbNet_queue.log').open('a') as log:c=subprocess.Popen(['python3',str(script),'PerturbNet'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('PERTURBNET_NATIVE_CPU_QUEUE',c.pid)
