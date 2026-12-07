import json,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];versions=json.loads((F/'configs/current_trial_versions.json').read_text());seen=set()
for p in (F/'runs').glob('*/*/*/status.json'):
 try:
  s=json.loads(p.read_text());pid=s.get('pid');cmd=Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0');scripts=[x for x in cmd if x.endswith('.py') and str(F/'code') in x and 'native' in x and 'trial' in x]
  if not scripts or pid in seen:continue
  flags={cmd[i]:cmd[i+1] for i in range(len(cmd)-1) if cmd[i].startswith('--')}
  if flags.get('--dataset')!=s.get('dataset') or flags.get('--board')!=s.get('board') or flags.get('--seed')!=str(s.get('seed')):continue
  seen.add(pid);model=s['model'];suffix=versions.get(model,'');print(json.dumps(dict(model=model,dataset=s['dataset'],board=s['board'],candidate=s.get('candidate'),seed=s.get('seed'),pid=pid,script=Path(scripts[0]).name,actual_status_path=str(p),current_version=(not suffix or p.parent.name.endswith(suffix)),original_version_draining=bool(suffix and not p.parent.name.endswith(suffix)),steps=s.get('steps'),stage=s.get('stage'),elapsed_seconds=s.get('elapsed_seconds'),status_age_seconds=time.time()-p.stat().st_mtime,cap=s.get('budget_cap_seconds'))))
 except (OSError,KeyError,ValueError):pass
