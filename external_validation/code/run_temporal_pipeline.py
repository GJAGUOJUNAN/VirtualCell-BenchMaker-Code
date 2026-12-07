"""Run the isolated external temporal preparation and native repeats with durable receipts."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    path=ROOT/"temporal_pipeline_status.json"
    status=dict(pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),status="PREPARING",stages=[])
    def save():path.write_text(json.dumps(status,indent=2))
    save()
    stages=[("SELECTED_EXPRESSION","extract_jerber_selected.py",ROOT/"sources/Jerber2021_selected_expression_receipt.json"),
            ("PANELS","prepare_jerber_panels.py",ROOT/"sources/Jerber2021_panel_ready.json"),
            ("FORMAL_MODELS","run_temporal_external.py",None),
            ("SCORING","score_temporal_external.py",ROOT/"results/temporal/summary.json")]
    for name,script,receipt in stages:
        status.update(status=name,current_script=script);save()
        if receipt is not None and receipt.exists():
            status["stages"].append(dict(stage=name,status="EXISTING_RECEIPT"));save();continue
        start=time.time()
        maximum=3 if name=="SELECTED_EXPRESSION" else 1
        for attempt in range(1,maximum+1):
            result=subprocess.run([sys.executable,"-u",str(ROOT/"code"/script)],cwd=ROOT)
            if result.returncode==0:break
            if attempt<maximum:time.sleep(60)
        entry=dict(stage=name,exit_code=result.returncode,attempts=attempt,wall_seconds=time.time()-start)
        status["stages"].append(entry);save()
        if result.returncode:
            status.update(status="STOPPED_REVIEW_REQUIRED",failed_stage=name);save()
            raise SystemExit(result.returncode)
        if name=="FORMAL_MODELS":
            native=json.loads((ROOT/"temporal_run_status.json").read_text())
            if native["status"]!="PREDICTIONS_COMPLETE":
                status.update(status="STOPPED_REVIEW_REQUIRED",failed_stage=name);save()
                raise SystemExit("Some native fits remain incomplete; test scores not opened")
    status.update(status="COMPLETE",finished_utc=datetime.now(timezone.utc).isoformat());save()


if __name__=="__main__":main()
