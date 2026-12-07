import os,json,hashlib
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
from pathlib import Path
import numpy as np,torch
F=Path(__file__).resolve().parents[1];p=F/'runs/budget/D015_CellOT/repeat_c0_s33071/best_checkpoint.pt'
with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,type(np.dtype('float64')),type(np.dtype('float32')),type(np.dtype('U'))]):data=torch.load(p,map_location='cpu',weights_only=True)
assert data and all('f' in v and 'g' in v for v in data.values());record=dict(status='NATIVE_CELLOT_OWN_CHECKPOINT_WEIGHTS_ONLY_LOAD_PASS',path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),conditions=list(map(str,data)),weights_only=True,native_weights_unchanged=True)
(F/'protocol/CellOT_checkpoint_io_verification.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
