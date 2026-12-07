import json,subprocess
from pathlib import Path
F=Path(__file__).resolve().parents[1];p=F/'runtime/assets/scGPT_pan_cancer/download_status.json'
if p.exists():
 st=json.loads(p.read_text())
 try:
  if str(F/'code/prepare_crisp_scgpt_assets.py') in Path('/proc',str(st.get('pid',-1)),'cmdline').read_bytes().decode().split('\0'):raise SystemExit('Official scGPT asset download already running')
 except OSError:pass
with (F/'logs/CRISP_scGPT_assets.log').open('a') as log:child=subprocess.Popen(['python3',str(F/'code/prepare_crisp_scgpt_assets.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('OFFICIAL_CANCER_ASSET_DOWNLOAD_STARTED',child.pid)
