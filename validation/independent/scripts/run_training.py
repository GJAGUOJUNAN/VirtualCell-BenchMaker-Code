"""Run the nine predeclared fits using the shared exclusive CPU leases."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "protocol.json").read_text())


def run(fold, seed):
    out = ROOT / "formal_runs" / f"fold{fold}" / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "fit.json").exists():
        return dict(fold=fold, seed=seed, status="PREDICTION_COMPLETE")
    environment = os.environ.copy()
    environment.update({name: "8" for name in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")})
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, str(ROOT / "scripts/train_cmonge_conditioned.py"),
               "--fold", str(fold), "--seed", str(seed)]
    with (out / "execution.log").open("a") as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        (out / "process_handle.json").write_text(json.dumps(dict(pid=child.pid, command=command)))
        result = child.wait()
    return dict(fold=fold, seed=seed, exit_code=result,
                status="PREDICTION_COMPLETE" if result == 0 else "FAILED")


def main():
    record = dict(status="RUNNING", pid=os.getpid(), started_unix=time.time(), completed=[])
    path = ROOT / "formal_training_status.json"
    path.write_text(json.dumps(record, indent=2))
    with ThreadPoolExecutor(max_workers=9) as executor:
        futures = [executor.submit(run, fold["fold"], seed)
                   for fold in PROTOCOL["folds"] for seed in PROTOCOL["seeds"]]
        for future in as_completed(futures):
            record["completed"].append(future.result())
            record["updated_unix"] = time.time()
            path.write_text(json.dumps(record, indent=2))
    record["status"] = "PREDICTIONS_COMPLETE" if all(
        row["status"] == "PREDICTION_COMPLETE" for row in record["completed"]) else "FAILED"
    path.write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
