import json,hashlib,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];digest=hashlib.sha256((F/'code/map_native_trial_v9.py').read_bytes()).hexdigest();rows=[]
for p in (F/'runs').glob('*/D007_MAP/hpo*/fit.json'):
 f=json.loads(p.read_text())
 if f.get('adapter_sha256')!=digest:continue
 gate=json.loads((p.parent/'backend_parity.json').read_text());assert 'PASS' in gate['status'];assert f['steps']>0 and f['best_validation_mse'] is not None and f.get('test_expression_loaded') is False
 rows.append(dict(board=f['board'],candidate=f['candidate'],steps=f['steps'],best_validation_mse=f['best_validation_mse'],native_gate_status=gate['status'],fit_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),path=str(p.parent)))
assert rows,'No actual v9 D007 HPO completed'
r=dict(status='ACTUAL_D007_NATIVE_MAP_VALIDATION_IDENTITY_FIX_VERIFIED',adapter_sha256=digest,rows=rows,scope='Actual native training and validation only. Repeated prediction/score end-to-end remains pending.',fair_final_acceptance=False,checked_unix=time.time());(F/'protocol/MAP_v9_actual_training_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
