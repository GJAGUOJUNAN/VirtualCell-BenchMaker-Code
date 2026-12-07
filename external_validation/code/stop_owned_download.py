"""Stop this extension's recorded download process to reorder work; retain partial files."""
import json
import os
from pathlib import Path
import signal
import time

root = Path("/data/gja/virtual_cell_external_validation_20261203")
receipt = json.loads((root / "sources/download_process.json").read_text())
pid = receipt["pid"]
proc = Path("/proc", str(pid))
if proc.exists():
    stat = (proc / "stat").read_text().rsplit(")",1)[1].split()
    command = (proc / "cmdline").read_bytes().replace(b"\0",b" ").decode()
    if stat[19] != receipt["start_ticks"] or str(root / "code/download_inputs.py") not in command:
        raise SystemExit("Process identity mismatch; no signal sent")
    os.kill(pid, signal.SIGTERM)
    for _ in range(50):
        if not proc.exists() or (proc / "stat").read_text().rsplit(")",1)[1].split()[0] == "Z":
            break
        time.sleep(.1)
    else:
        raise SystemExit("Process remains active; no forced signal issued")
record = dict(pid=pid, signal="SIGTERM", time_unix=time.time(), partial_files_retained=True,
              reason="Prioritize all four tracks and emit smaller download progress increments")
(root / "sources/download_reorder_receipt.json").write_text(json.dumps(record, indent=2))
print(json.dumps(record))
