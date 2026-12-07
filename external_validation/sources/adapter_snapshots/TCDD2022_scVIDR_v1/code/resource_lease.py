"""Canonical global CPU blocks; inherited affinity subsets never renumber lease locks."""
import fcntl,os,time,json,hashlib
from pathlib import Path
F=Path(__file__).resolve().parents[1]
def budget_for_board(board):
 p=F/'protocol/effective_protocol.json';cfg=json.loads(p.read_text()) if p.exists() else {}
 return int(cfg.get('training_budget_seconds' if board=='budget' else 'training_best_seconds',1800 if board=='budget' else 14400))
GLOBAL_PROTOCOL = Path('/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison/protocol')
def active_affinity_reservations():
 p=GLOBAL_PROTOCOL/'inherited_affinity_reservations.json'
 if not p.exists():return []
 rows=json.loads(p.read_text()).get('targets',[]);active=[]
 for r in rows:
  try:
   stat=Path('/proc',str(r['pid']),'stat').read_text().rsplit(')',1)[1].split()
   if stat[19]==r['proc_start_ticks'] and stat[0]!='Z':active.append(r)
  except OSError:pass
 return active
def acquire_cpu_block(threads=8):
 allowed=set(os.sched_getaffinity(0));blocks=[(i,list(range(i*threads,(i+1)*threads))) for i in range(128//threads) if set(range(i*threads,(i+1)*threads))<=allowed]
 if not blocks:raise RuntimeError('Affinity contains no complete authorized canonical CPU block; fix dispatcher affinity before native training')
 while True:
  reserved={r['physical_block_index'] for r in active_affinity_reservations()}
  for i,block in blocks:
   if i in reserved:continue
   fd=(GLOBAL_PROTOCOL/('cpu_block_'+str(i)+'.lock')).open('r')
   try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:fd.close();continue
   for task in Path('/proc/self/task').iterdir():
    try:os.sched_setaffinity(int(task.name),set(block))
    except ProcessLookupError:pass
   return dict(cores=block,threads=threads,exclusive_within_phase=True,global_block_index=i,lease_lock_file=str(GLOBAL_PROTOCOL/('cpu_block_'+str(i)+'.lock')),lease_policy='canonical_first128_v2',lease_policy_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),fd
  time.sleep(2)
