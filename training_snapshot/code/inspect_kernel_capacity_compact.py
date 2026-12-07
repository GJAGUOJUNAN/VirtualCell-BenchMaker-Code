import json,os,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];expected={str((F/'protocol'/('cpu_block_'+str(i)+'.lock')).stat().st_ino):i for i in range(16)};held=[]
for line in Path('/proc/locks').read_text().splitlines():
 b=line.split()
 if 'FLOCK' not in b or '->' in b or len(b)<6:continue
 inode=b[5].rsplit(':',1)[-1]
 if inode not in expected:continue
 pid=int(b[4])
 try:argv=Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0');script=next((Path(x).name for x in argv if x.endswith('.py')),'unknown')
 except OSError:script='exited'
 held.append(dict(block=expected[inode],pid=pid,script=script))
r=dict(held_kernel_8core_blocks=len(held),free_block_ids=sorted(set(range(16))-{x['block'] for x in held}),holders=held,checked_unix=time.time());(F/'protocol/kernel_capacity_current.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='holders'}))
