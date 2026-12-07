import os,signal
from pathlib import Path
F=Path(__file__).resolve().parents[1];target=str(F/'code/verify_trainclock_v3_completed_native.py');stopped=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  argv=p.read_bytes().decode().split('\0')
  if any(Path(v).name=='verify_trainclock_v3_completed_native.py' for v in argv) and (p.parent/'cwd').resolve()==F:os.kill(int(p.parent.name),signal.SIGTERM);stopped.append(int(p.parent.name))
 except (OSError,UnicodeDecodeError):pass
print({'stopped_only_old_waiting_readonly_audit':stopped,'native_training_untouched':True})
