import json,os,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];os.sched_setaffinity(0,set(range(128)))
versions=json.loads((F/'configs/current_trial_versions.json').read_text());jobs=[]
for model,stem in [('scDFM','scdfm'),('Squidiff','squidiff')]:
 assert versions[model]=='_trainclock_v3'
 d=F/'runs/best'/('D045_'+model)
 assert not d.exists() or not any(p.name.endswith('_trainclock_v3') for p in d.iterdir())
 assert not (F/'configs'/(model+'_best_D045_trainclock_v3_selected.json')).exists()
 assert not (F/'protocol'/(model+'_native_CPU_throughput_probe_D045.json')).exists()
 script=F/'code'/('probe_'+stem+'_native_cpu_throughput_d045.py')
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:assert str(script).encode() not in p.read_bytes()
  except OSError:pass
 with (F/'logs'/(model+'_CPU_training_probe_D045.log')).open('x') as log:
  child=subprocess.Popen([str(F/'runtime/envs/npu_py310/bin/python'),str(script)],cwd=F,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 jobs.append(dict(model=model,pid=child.pid,script=str(script)))
r=dict(status='TRAIN_ONLY_D045_NATIVE_PROBES_STARTED_NOT_FORMAL_TRIALS',jobs=jobs,checked_unix=time.time())
(F/'protocol/D045_native_CPU_probe_launch.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
