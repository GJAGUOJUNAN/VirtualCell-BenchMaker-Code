"""Read existing source manifests and locate reusable public inputs; no model execution."""
import csv
import json
from pathlib import Path

env = Path("/home/gja/最终版_Benchmark_运行环境")
ids = {"D013", "D014", "D025", "D035", "D044", "D050", "D056", "D058"}
rows = list(csv.DictReader((env / "dataset_download_manifest.csv").open(encoding="utf-8-sig")))
selected = [{k: row.get(k) for k in ("record_type", "dataset_id", "dataset_name", "source_url",
                                     "original_filename", "file_size", "download_status", "local_path")}
            for row in rows if row.get("dataset_id") in ids and row.get("record_type") != "RESOURCE_STATUS"]
print(json.dumps({"cached_source_manifest": selected}, ensure_ascii=False))
for directory in (env / "data/raw", env / "data/auxiliary", Path("/home/gja/virtual_cell_resources07")):
    if directory.exists():
        print(json.dumps({"directory":str(directory), "children":[p.name for p in directory.iterdir()][:90]}))
