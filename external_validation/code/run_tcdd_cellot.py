"""Run only the input-compatible CellOT model; other models need their own native admission."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
FROZEN = Path("/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison")
WORK = ROOT / "runs/TCDD2022_CellOT_v1"
PYTHON = Path("/home/gja/最终版_Benchmark_运行环境/envs/vc_cellot/bin/python")


def main():
    ready = json.loads((ROOT / "sources/TCDD2022_panel_ready.json").read_text())
    design = json.loads((ROOT / "protocol/design.json").read_text())
    assert design["version"] >= 3 and design["external_hpo"] is False
    for name in ("code", "sources", "protocol"):
        (WORK / name).mkdir(parents=True, exist_ok=True)
    (WORK / "sources/Panel_Inventory.json").write_text(json.dumps(ready["folds"], indent=2))
    (WORK / "protocol/effective_protocol.json").write_text(json.dumps(dict(training_budget_seconds=1800)))
    source = FROZEN / "code/cellot_native_cpu_trial_v3.py"
    original = source.read_text()
    guard = "assert a.board=='best','CPU capacity dispatch is best-only; original budget board preserved'"
    assert original.count(guard) == 1
    adapted = original.replace(guard, "assert a.board=='budget','External fixed-configuration 30-minute protocol'")
    compile(adapted, "cellot_external.py", "exec")
    code = WORK / "code/cellot_external.py"
    if code.exists() and code.read_text() != adapted:
        raise RuntimeError("External adapter changed; do not alter an existing version")
    code.write_text(adapted)
    lease = (ROOT / "runs/temporal_native_v1/code/resource_lease.py").read_text()
    assert "GLOBAL_PROTOCOL" in lease and ".open('r')" in lease
    (WORK / "code/resource_lease.py").write_text(lease)
    (WORK / "sources/adapter_provenance.json").write_text(json.dumps(dict(
        frozen_source=str(source), frozen_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        external_source_sha256=hashlib.sha256(code.read_bytes()).hexdigest(),
        change="Remove old dispatch-only best-board restriction; unchanged native CPU loss, architecture, optimizer and 30-minute budget function",
        model_developer_dataset_exposure="This study was used in scVIDR development; not claimed unseen to every model developer"), indent=2))
    candidate = design["inherited_configurations"]["CellOT"]["candidate"]
    status = dict(status="FORMAL_TRAINING", model="CellOT", planned_fits=9, completed=[],
                  seeds=[11017, 22039, 33071], folds=3, test_scores_opened=False, started_unix=time.time())
    path = ROOT / "tcdd_cellot_run_status.json"
    path.write_text(json.dumps(status, indent=2))

    def worker(fold, seed):
        dataset = f"EVC_TCDD2022_F{fold}"
        out = WORK / "runs/budget" / (dataset + "_CellOT") / f"repeat_c{candidate}_s{seed}"
        out.mkdir(parents=True, exist_ok=True)
        if (out / "fit.json").exists():
            assert (out / "predictions.npz").exists()
            return dict(fold=fold, seed=seed, status="PREDICTION_COMPLETE", reused=True)
        env = os.environ.copy()
        env.update({name: "8" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
        command = [str(PYTHON), str(code), "--dataset", dataset, "--board", "budget", "--phase", "repeat",
                   "--candidate", str(candidate), "--seed", str(seed)]
        started = time.time()
        with (out / "execution.log").open("a") as log:
            process = subprocess.Popen(command, cwd=WORK, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT)
            (out / "process.json").write_text(json.dumps(dict(pid=process.pid, command=command, started_unix=started)))
            exit_code = process.wait()
        return dict(fold=fold, seed=seed, exit_code=exit_code, wall_seconds=time.time()-started,
                    status="PREDICTION_COMPLETE" if exit_code == 0 and (out / "fit.json").exists()
                    and (out / "predictions.npz").exists() else "FAILED_REVIEW_REQUIRED")

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(worker, fold, seed) for seed in status["seeds"] for fold in range(3)]
        for future in as_completed(futures):
            result = future.result()
            status["completed"].append(result)
            path.write_text(json.dumps(status, indent=2))
            print(json.dumps(result), flush=True)
    status["status"] = "PREDICTIONS_COMPLETE" if all(row["status"] == "PREDICTION_COMPLETE" for row in status["completed"]) else "REVIEW_REQUIRED"
    path.write_text(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
