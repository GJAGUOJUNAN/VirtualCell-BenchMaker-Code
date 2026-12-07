import csv,json,collections,statistics
from pathlib import Path
F=Path(__file__).resolve().parents[1];groups=collections.defaultdict(list)
for row in csv.DictReader((F/'results/PROVISIONAL_Current_Resource_Audit.csv').open()):
 value=float(row['reported_charge_over_cap_seconds'] or 0)
 if value>0:groups[row['model']].append((value,row['path']))
r={m:dict(trials=len(v),min_seconds=min(x[0] for x in v),median_seconds=statistics.median(x[0] for x in v),max_seconds=max(x[0] for x in v),largest_path=max(v)[1]) for m,v in groups.items()};(F/'protocol/current_resource_overage_triage.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
