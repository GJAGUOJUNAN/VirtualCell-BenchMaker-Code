"""Prepare and run the independently admitted CellOT mouse validation without resuming old queues."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT / "tcdd_pipeline_status.json"
    status = dict(pid=os.getpid(), status="WAITING_FOR_SOURCE", started_utc=datetime.now(timezone.utc).isoformat(), stages=[])
    path.write_text(json.dumps(status, indent=2))
    source = ROOT / "raw/GSE184506/GSE184506_log_norm.mtx.gz"
    deadline = time.monotonic() + 600
    while not source.exists():
        if time.monotonic() > deadline:
            status.update(status="INPUT_NOT_READY_NO_MODEL_STARTED")
            path.write_text(json.dumps(status, indent=2))
            raise SystemExit("Source upload incomplete; retain cached ranges and resume after receipt")
        time.sleep(30)
    stages = [("PANELS", "prepare_tcdd_panels.py", ROOT / "sources/TCDD2022_panel_ready.json"),
              ("FORMAL_MODELS", "run_tcdd_cellot.py", None),
              ("SCORING", "score_tcdd_cellot.py", ROOT / "results/tcdd_cellot/summary.json")]
    for stage, script, receipt in stages:
        status.update(status=stage, current_script=script)
        path.write_text(json.dumps(status, indent=2))
        if receipt is not None and receipt.exists():
            status["stages"].append(dict(stage=stage, status="EXISTING_RECEIPT"))
            continue
        started = time.time()
        result = subprocess.run([sys.executable, "-u", str(ROOT / "code" / script)], cwd=ROOT)
        status["stages"].append(dict(stage=stage, exit_code=result.returncode, wall_seconds=time.time()-started))
        if result.returncode or (stage == "FORMAL_MODELS" and
                json.loads((ROOT / "tcdd_cellot_run_status.json").read_text())["status"] != "PREDICTIONS_COMPLETE"):
            status.update(status="STOPPED_REVIEW_REQUIRED", failed_stage=stage)
            path.write_text(json.dumps(status, indent=2))
            raise SystemExit(1)
    status.update(status="COMPLETE", finished_utc=datetime.now(timezone.utc).isoformat())
    path.write_text(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
