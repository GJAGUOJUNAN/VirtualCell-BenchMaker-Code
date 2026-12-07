import json,os,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];os.sched_setaffinity(0,set(range(128)));script=F/'code/probe_squidiff_exact_inference_cache_v1.py'
assert not (F/'protocol/Squidiff_exact_inference_cache_probe.json').exists()
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:assert str(script).encode() not in p.read_bytes()
 except OSError:pass
with (F/'logs/Squidiff_exact_inference_cache_probe.log').open('x') as log:p=subprocess.Popen([str(F/'runtime/envs/npu_py310/bin/python'),str(script)],cwd=F,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
r=dict(status='INFERENCE_CACHE_EQUIVALENCE_PROBE_QUEUED_NOT_DEPLOYED',pid=p.pid,script=str(script),existing_training_untouched=True,resource='Canonical exclusive8core lease; waits for free block before importing numerical libraries.',checked_unix=time.time());(F/'protocol/Squidiff_exact_inference_cache_probe_launch.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
