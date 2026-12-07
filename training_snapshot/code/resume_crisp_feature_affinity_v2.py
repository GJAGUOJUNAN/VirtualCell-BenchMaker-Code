import json,os,signal,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];pid=1101413;argv=Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0');assert str(F/'code/prepare_crisp_native_features_v1.py') in argv
logpath=F/'logs/CRISP_native_feature_batch.log';body=logpath.read_text(errors='replace');assert body.rfind('NATIVE_FEATURES_COMPLETE')>body.rfind('ENCODING '),'Feature encoding active; preserve it'
status=Path('/proc',str(pid),'status').read_text();assert 'State:\tS' in status
receipt=dict(old_pid=pid,old_process_status=status,reason='After first dataset original process affinity stayed8cores; subsequent resource_lease indexed wrong lock. Worker confirmed sleeping after complete D048, no current encoding. Restore original affinity between datasets.',completed_D048_preserved=True,all_training_children_untouched=True)
os.kill(pid,signal.SIGTERM)
for _ in range(50):
 if not Path('/proc',str(pid)).exists():break
 time.sleep(.1)
else:raise RuntimeError('Feature worker not exited; no duplicate launch')
env=os.environ.copy();env.update({k:'8' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']});env['PYTHONDONTWRITEBYTECODE']='1'
with logpath.open('a') as log:c=subprocess.Popen(['bash','-lc','source /usr/local/Ascend/ascend-toolkit/set_env.sh && exec '+str(F/'runtime/envs/npu_py310/bin/python')+' '+str(F/'code/prepare_crisp_native_features_v2.py')],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
receipt['new_pid']=c.pid;(F/'protocol'/('crisp_feature_affinity_fix_'+str(time.time_ns())+'.json')).write_text(json.dumps(receipt,indent=2));print('FEATURE_BATCH_RESUMED',c.pid)
