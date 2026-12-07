import json,time,os
from pathlib import Path
F=Path(__file__).resolve().parents[1]
def snap():
 live=[]
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   cmd=p.read_bytes().decode().split('\0')
   if not any(str(F/'code') in x and (('native' in x and 'trial' in x) or 'smoke_crisp' in x or 'validate_scdfm_saved_hpo_checkpoint_v' in x) for x in cmd):continue
   stat=(p.parent/'stat').read_text().rsplit(')',1)[1].split();live.append(dict(pid=int(p.parent.name),script=next(Path(x).name for x in cmd if x.endswith('.py') and str(F/'code') in x),ticks=int(stat[11])+int(stat[12])))
  except (OSError,StopIteration,UnicodeDecodeError):pass
 return {x['pid']:x for x in live}
a=snap();time.sleep(20);b=snap();hz=os.sysconf('SC_CLK_TCK')
print('CPU_ACTIVITY_20SECONDS',json.dumps([dict(x,cpu_seconds_added=(x['ticks']-a[p]['ticks'])/hz if p in a else None) for p,x in b.items()]))
recent=[]
for p in (F/'runs').glob('*/*/*/status.json'):
 try:
  if time.time()-p.stat().st_mtime<180:
   s=json.loads(p.read_text());recent.append({k:s.get(k) for k in ['model','dataset','board','phase','status','stage','epoch','steps','stage_step','elapsed_seconds']})
 except (OSError,json.JSONDecodeError):pass
print('RECENT_STATUS_WRITES',json.dumps(recent))
