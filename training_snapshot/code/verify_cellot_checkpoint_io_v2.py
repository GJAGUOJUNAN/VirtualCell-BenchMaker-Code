import os,json,hashlib
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
from pathlib import Path
import numpy as np,torch,torch_npu,fcntl
used=set()
for proc in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  argv=proc.read_bytes().decode().split('\0')
  if '--card' in argv:used.add(int(argv[argv.index('--card')+1]))
 except (OSError,UnicodeDecodeError,ValueError,IndexError):pass
cardlock=None
for card in [7,0,4,6]:
 if card in used:continue
 candidate=(Path(__file__).resolve().parents[1]/'protocol'/('npu_card_'+str(card)+'.lock')).open('a')
 try:fcntl.flock(candidate,fcntl.LOCK_EX|fcntl.LOCK_NB);cardlock=candidate;torch.npu.set_device('npu:'+str(card));break
 except BlockingIOError:candidate.close()
if cardlock is None:raise SystemExit('DEFERRED_NO_FREE_NPU_LEASE; no success claimed')
F=Path(__file__).resolve().parents[1];p=F/'runs/budget/D015_CellOT/repeat_c0_s33071/best_checkpoint.pt'
with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,type(np.dtype('float64')),type(np.dtype('float32')),type(np.dtype('U'))]):data=torch.load(p,map_location='cpu',weights_only=True)
assert data and all('f' in v and 'g' in v for v in data.values());record=dict(status='NATIVE_CELLOT_OWN_CHECKPOINT_WEIGHTS_ONLY_LOAD_PASS',path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),conditions=list(map(str,data)),weights_only=True,native_weights_unchanged=True)
(F/'protocol/CellOT_checkpoint_io_verification.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
