"""Launch this study's durable temporal pipeline, without resuming any historical workload."""
import json
from pathlib import Path
import subprocess
import time

ROOT=Path("/data/gja/virtual_cell_external_validation_20261203")
python=Path("/home/gja/最终版_Benchmark_运行环境/envs/vc_scnode/bin/python")
script=ROOT/"code/run_temporal_pipeline.py"
for entry in Path("/proc").iterdir():
    if not entry.name.isdigit():continue
    try:
        args=(entry/"cmdline").read_bytes().split(b"\0")
        if str(script).encode() in args:raise SystemExit("The temporal pipeline is already active")
    except (FileNotFoundError,PermissionError):pass
with (ROOT/"logs/temporal_pipeline.log").open("a") as log:
    process=subprocess.Popen([str(python),"-u",str(script)],cwd=ROOT,stdin=subprocess.DEVNULL,
                             stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
record=dict(pid=process.pid,launched_unix=time.time(),script=str(script),scope="Isolated external temporal cohort only")
(ROOT/"sources/temporal_pipeline_process.json").write_text(json.dumps(record,indent=2))
print(json.dumps(record))
