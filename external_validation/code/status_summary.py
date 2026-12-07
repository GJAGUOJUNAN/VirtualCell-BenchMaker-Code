"""Print compact progress for the isolated external-validation extension."""
import json
from pathlib import Path
import time

root = Path("/data/gja/virtual_cell_external_validation_20261203")
path = root / "sources/download_status.json"
if path.exists():
    status = json.loads(path.read_text())
    result = dict(pid=status["pid"], age_seconds=time.time()-path.stat().st_mtime,
                  workers=status.get("workers"), files=[])
    for name,row in status["files"].items():
        result["files"].append(dict(file=name.rsplit("/",1)[-1],status=row["status"],
                                    bytes=row.get("bytes"),total=row.get("total_bytes"),error=row.get("error")))
    print(json.dumps(result))
print(json.dumps({"source_metadata_receipts":[p.name for p in (root / "sources").glob("*.json")]}))
