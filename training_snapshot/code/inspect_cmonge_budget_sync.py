import json,collections
from pathlib import Path
F=Path(__file__).resolve().parents[1]
for board in ['best','budget']:
 rows=[json.loads(p.read_text()) for p in (F/'runs'/board).glob('*_CMonge/*/fit.json')];print(board,'fits',len(rows),'stops',dict(collections.Counter((x.get('stop_reason'),x.get('steps')) for x in rows)),'max_training',max(x.get('training_seconds',0) for x in rows))
