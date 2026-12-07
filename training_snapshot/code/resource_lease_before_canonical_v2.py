"""Exclusive8-core blocks for phase15 processes; no global machine settings changed."""
import fcntl,os,time,json
from pathlib import Path
F=Path(__file__).resolve().parents[1]
def budget_for_board(board):
 p=F/'protocol/effective_protocol.json'
 cfg=json.loads(p.read_text()) if p.exists() else {}
 return int(cfg.get('training_budget_seconds' if board=='budget' else 'training_best_seconds',1800 if board=='budget' else 14400))
def acquire_cpu_block(threads=8):
 allowed=sorted(os.sched_getaffinity(0));blocks=[allowed[i:i+threads] for i in range(0,min(128,len(allowed)),threads) if len(allowed[i:i+threads])==threads]
 while True:
  for i,block in enumerate(blocks):
   fd=(F/'protocol'/('cpu_block_'+str(i)+'.lock')).open('a')
   try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:fd.close();continue
   for task in Path('/proc/self/task').iterdir():
    try:os.sched_setaffinity(int(task.name),set(block))
    except ProcessLookupError:pass
   return dict(cores=block,threads=threads,exclusive_within_phase=True),fd
  time.sleep(2)
