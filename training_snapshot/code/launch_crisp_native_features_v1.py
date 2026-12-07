import os,subprocess
from pathlib import Path
F=Path(__file__).resolve().parents[1];script=F/'code/prepare_crisp_native_features_v1.py'
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  if str(script) in p.read_bytes().decode().split('\0'):raise SystemExit('EXISTING_NATIVE_FEATURE_PROCESS '+p.parent.name)
 except (OSError,UnicodeDecodeError):pass
env=os.environ.copy();env.update({k:'8' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']});env['PYTHONDONTWRITEBYTECODE']='1'
with (F/'logs/CRISP_native_feature_batch.log').open('a') as log:c=subprocess.Popen(['bash','-lc','source /usr/local/Ascend/ascend-toolkit/set_env.sh && exec '+str(F/'runtime/envs/npu_py310/bin/python')+' '+str(script)],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
print('CRISP_NATIVE_FEATURE_BATCH_STARTED',c.pid)
