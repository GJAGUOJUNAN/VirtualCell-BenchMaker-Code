"""Bounded connection recovery, source upload and launch of the prespecified mouse validation."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/data/gja/virtual_cell_external_validation_20261203"
OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
           "-o", "IPQoS=none", "-o", "KexAlgorithms=curve25519-sha256"]


def run(command, **kwargs):
    return subprocess.run(command, check=True, capture_output=True, text=True, timeout=90, **kwargs)


def main():
    status_path = ROOT / "sources/tcdd_deployment_status.json"
    status = dict(status="WAITING_FOR_SSH", started_utc=datetime.now(timezone.utc).isoformat(), attempts=[])
    status_path.write_text(json.dumps(status, indent=2))
    snapshot = "\n".join([
        "import pathlib,json",
        f"r=pathlib.Path({REMOTE!r})",
        "p=r/'raw/GSE184506/GSE184506_log_norm.mtx.gz'",
        "s=r/'temporal_run_status.json'",
        "d=json.loads((r/'protocol/design.json').read_text())",
        "print(json.dumps(dict(matrix_ready=p.exists() and p.stat().st_size==883218471,temporal=json.loads(s.read_text()) if s.exists() else None,design_version=d['version'])))",
    ])
    for attempt in range(1, 13):
        try:
            result = run(["ssh", *OPTIONS, "huawei-pcos", "python3", "-"], input=snapshot)
            state = json.loads(result.stdout)
            assert state["design_version"] >= 3, "Model-specific external-validation amendment not deployed"
            if state["temporal"] is not None:
                target = ROOT / "sources/runtime/temporal_run_status.json"
                target.parent.mkdir(exist_ok=True)
                target.write_text(json.dumps(state["temporal"], indent=2))
            print(json.dumps(dict(connection="RESTORED", attempt=attempt, matrix_ready=state["matrix_ready"])), flush=True)
            break
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            status["attempts"].append(dict(attempt=attempt, error=type(exc).__name__, utc=datetime.now(timezone.utc).isoformat()))
            status_path.write_text(json.dumps(status, indent=2))
            print(json.dumps(status["attempts"][-1]), flush=True)
            if attempt == 12:
                status.update(status="CONNECTION_UNAVAILABLE_NO_TCDD_MODELS_STARTED")
                status_path.write_text(json.dumps(status, indent=2))
                return
            time.sleep(60)
    # Only upload new extension files, never a frozen adapter or an active temporal worker.
    scripts = ["ingest_workstation_ranges.py", "prepare_tcdd_panels.py", "run_tcdd_cellot.py",
               "score_tcdd_cellot.py", "run_tcdd_pipeline.py", "launch_tcdd_pipeline.py"]
    run(["scp", "-q", *OPTIONS, *[str(ROOT / "code" / name) for name in scripts], "huawei-pcos:" + REMOTE + "/code/"])
    protocols = ["TCDD2022_cohort.json", "TCDD2022_selected_cells.json", "TCDD2022_CellOT_task.json"]
    run(["scp", "-q", *OPTIONS, *[str(ROOT / "protocol" / name) for name in protocols], "huawei-pcos:" + REMOTE + "/protocol/"])
    if not state["matrix_ready"]:
        archive = ROOT / "raw/workstation_assist/TCDD2022/GSE184506_log_norm.mtx.gz.assist.tar"
        assert archive.exists(), "Cached original-source bundle missing"
        destination = REMOTE + "/incoming/" + archive.name
        run(["scp", "-q", *OPTIONS, str(archive), "huawei-pcos:" + destination])
        run(["ssh", *OPTIONS, "huawei-pcos", "python3", REMOTE + "/code/ingest_workstation_ranges.py", "--archive", destination])
    result = run(["ssh", *OPTIONS, "huawei-pcos", "python3", REMOTE + "/code/launch_tcdd_pipeline.py"])
    receipt = json.loads(result.stdout)
    status.update(status="TCDD_PIPELINE_LAUNCHED", receipt=receipt, completed_utc=datetime.now(timezone.utc).isoformat())
    status_path.write_text(json.dumps(status, indent=2))
    print(json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
