import json,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];p=F/'runs/best/D045_scDFM/hpo_c0_s44089/fit.json'
if p.exists():
 f=json.loads(p.read_text());r={k:f.get(k) for k in ['steps','training_seconds','validation_seconds','total_seconds','stop_reason','adapter_sha256','best_validation_mse']};r.update(path=str(p),scope='Measured native fit fields. Training cap is43200; total including validation is distinct. No whole-method final acceptance.',checked_unix=time.time());(F/'protocol/scDFM_D045_best_hpo0_time_scope_receipt.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
else:print('FIT_NOT_YET_WRITTEN')
