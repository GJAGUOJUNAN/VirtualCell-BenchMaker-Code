import os,subprocess
from pathlib import Path
F=Path(__file__).resolve().parents[1];script=F/'code/diagnose_map_cpu_se_repeat_rng_v2.py'
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  if str(script) in p.read_bytes().decode().split('\0'):raise SystemExit('EXISTING_CPU_DIAGNOSTIC '+p.parent.name)
 except (OSError,UnicodeDecodeError):pass
env=os.environ.copy();env.update({k:'8' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']})
with (F/'logs/MAP_CPU_repeat_rng_diagnostic.log').open('a') as log:child=subprocess.Popen(['bash','-lc','source /usr/local/Ascend/ascend-toolkit/set_env.sh && exec /home/gja/最终版_Benchmark_运行环境/envs/vc_state_ascend/bin/python '+str(script)+' --dataset D048 --board budget --candidate 0 --seed 44089 --phase diagnostic_cpu_rng'],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
print('CPU_ONLY_MAP_DIAGNOSTIC_STARTED',child.pid)
