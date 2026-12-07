import json,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];root=F/'runtime/assets/scGPT_pan_cancer';manifest=root/'local_transfer_manifest.json';log=root/'finalize_remote.log'
for attempt in range(180):
 if manifest.exists():
  cmd=['ssh','-o','ConnectTimeout=15','huawei-pcos','python3 /data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison/code/finalize_scgpt_transfer.py']
  try:
   r=subprocess.run(cmd,capture_output=True,timeout=60)
   with log.open('ab') as h:h.write(r.stdout+r.stderr)
   if r.returncode==0:print('OFFICIAL_ASSET_TRANSFER_VERIFIED',flush=True);break
  except Exception as e:
   with log.open('a') as h:h.write(repr(e)+'\n')
 time.sleep(10)
else:raise RuntimeError('Asset continuation needs inspection; no success claimed')
