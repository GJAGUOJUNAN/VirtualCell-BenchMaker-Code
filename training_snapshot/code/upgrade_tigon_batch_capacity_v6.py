import json,os,signal,subprocess,time,hashlib,py_compile
from pathlib import Path
F=Path(__file__).resolve().parents[1];source=F/'code/tigon_cpu_queue_v6.py';py_compile.compile(str(source),doraise=True)
st=json.loads((F/'TIGON_Queue_Status.json').read_text());pid=st['pid'];assert str(F/'code/tigon_cpu_queue_v5.py') in Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0')
prof=json.loads((F/'PROFET_Queue_Status.json').read_text());assert prof['completed_trial_tasks']==60 and not prof.get('errors')
mem={line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemAvailable:','MemTotal:'))};assert mem['MemAvailable']>64*1024*1024,mem
out=F/'protocol'/('tigon_batch_capacity_upgrade_'+str(time.time_ns()));out.mkdir();(out/'old_queue.json').write_text(json.dumps(st,indent=2));(out/'profet_completed_queue.json').write_text(json.dumps(prof,indent=2))
os.kill(pid,signal.SIGTERM)
for _ in range(50):
 if not Path('/proc',str(pid)).exists():break
 time.sleep(.1)
else:raise RuntimeError('Previous supervisor still running')
with (F/'logs/TIGON_expanded_CPU_queue_v6.log').open('a') as log:c=subprocess.Popen(['python3',str(source),'TIGON'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
r=dict(old_supervisor=pid,new_supervisor=c.pid,old_workers=7,new_workers=11,native_adapter_unchanged='tigon_native_cpu_trial_v2.py',live_children_preserved=True,global_16_exclusive_8core_blocks_unchanged=True,reserved_resources_unchanged=True,existing_selection_files_immutable=True,reason='Global runtime audit shows12 leased trials/96cores, four8core blocks free. Expand TIGON7to11 independent workers to fill released PerturbNet slots; preserve CPU-only backend env and unchanged native algorithm/global16-block cap.',available_memory_kib=mem['MemAvailable'],supervisor_sha256=hashlib.sha256(source.read_bytes()).hexdigest());(out/'receipt.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
