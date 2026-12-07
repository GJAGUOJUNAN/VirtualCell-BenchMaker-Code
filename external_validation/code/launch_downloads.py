"""Launch only the isolated external-study input download process."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path("/data/gja/virtual_cell_external_validation_20261203")
receipt = ROOT / "sources/download_process.json"
if receipt.exists():
    previous = json.loads(receipt.read_text())
    proc = Path("/proc", str(previous["pid"]), "stat")
    if proc.exists() and proc.read_text().rsplit(")",1)[1].split()[19] == previous["start_ticks"]:
        raise SystemExit("The recorded download process is already active")
command = [sys.executable, "-u", str(ROOT / "code/download_ranges.py"), "--root", str(ROOT), "--workers", "16"]
with (ROOT / "logs/download_inputs.log").open("a") as log:
    process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
ticks = Path("/proc", str(process.pid), "stat").read_text().rsplit(")",1)[1].split()[19]
record = dict(pid=process.pid, start_ticks=ticks, launched_unix=time.time(), command=command,
              plan_sha256=hashlib.sha256((ROOT / "sources/download_plan.json").read_bytes()).hexdigest(),
              scope="New external-validation source downloads only; historical training queues remain stopped.")
receipt.write_text(json.dumps(record, indent=2))
print(json.dumps(record))
