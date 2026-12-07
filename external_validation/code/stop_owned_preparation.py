"""Replace only this extension's row-extraction process; preserve all completed ranges."""
import json
import os
from pathlib import Path
import signal
import time

root=Path("/data/gja/virtual_cell_external_validation_20261203")
expected=str(root / "code/extract_jerber_selected.py")
stopped=[]
if (root / "sources/Jerber2021_selected_expression_receipt.json").exists():
    print("Selected input preparation is already complete; no signal sent")
    raise SystemExit(0)
for proc in Path("/proc").iterdir():
    if not proc.name.isdigit() or int(proc.name)==os.getpid(): continue
    try:
        args=[part.decode() for part in (proc/"cmdline").read_bytes().split(b"\0") if part]
        if expected not in args: continue
        first=(proc/"stat").read_text().rsplit(")",1)[1].split()[19]
        if first!=(proc/"stat").read_text().rsplit(")",1)[1].split()[19]: continue
        os.kill(int(proc.name),signal.SIGTERM)
        stopped.append(dict(pid=int(proc.name),start_ticks=first,signal="SIGTERM"))
    except (FileNotFoundError,ProcessLookupError): pass
record=dict(stopped=stopped,retained_source_ranges=True,time_unix=time.time(),
            reason="Use a single HDF5 chunk-index traversal and honor source rate limits")
(root / "sources/selected_preparation_restart.json").write_text(json.dumps(record,indent=2))
print(json.dumps(record))
