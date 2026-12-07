"""Resume formal donor curves from receipts and adopt their existing workers."""
import argparse
import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import run_d065 as temporal
import run_soskic_paired as paired
from prepare_d065 import MODEL_SEEDS

QUEUES = {
    "formal_30min": ("D065", tuple(temporal.ADAPTERS), 4),
    "soskic_16h_formal_scvidr_cmonge": ("Soskic16h", ("scVIDR", "CMonge"), 2),
    "soskic_16h_formal_cellot": ("Soskic16h", ("CellOT",), 2),
}
FITTING_SIZES = {"D065": (6, 10, 20), "Soskic16h": (6, 10, 20)}
SECONDS = 1800


def save(path, obj):
    tmp = path.with_name(path.name + ".new")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def scheduling(root, name):
    dataset, models, workers = QUEUES[name]
    temporal.check_dataset_scope(root, dataset)
    sizes = FITTING_SIZES[dataset]
    if dataset == "D065":
        manifest = json.loads((root / "D065/manifest.json").read_text())["configurations"]
        jobs = [(item, model, seed) for item in manifest if item["training_donors"] in sizes
                for model in item["models"] for seed in item["model_seeds"]]
    else:
        path = root / "cohorts/Soskic2022/paired_16h_panels/manifest.json"
        manifest = json.loads(path.read_text())
        manifest.sort(key=lambda item: (item["fit_donors"], item["case"], item["cell_type"]))
        jobs = [(item, model, seed) for item in manifest if item["fit_donors"] in sizes
                for model in models for seed in MODEL_SEEDS]
    expected = len(models) * 5 * len(sizes) * len(MODEL_SEEDS)
    assert len(jobs) == expected * (1 if dataset == "D065" else 2)
    return dict(dataset=dataset, models=models, workers=workers, planned_fits=len(jobs),
                fit_donors=sizes, removed_fit_donors=[50, "full"], cap_seconds=SECONDS), jobs


def native_paths(group, dataset, job):
    item, model, seed = job
    if dataset == "D065":
        name, context = item["id"], ()
    else:
        name, context = item["case"], (item["cell_type"],)
    output = group.joinpath(name, *context, model, f"seed{seed}")
    board = "best" if model == "CellOT" else "budget"
    suffix = "_sync_v3" if model == "CMonge" else ""
    native = output / "runs" / board / f"{dataset}_{model}" / f"repeat_c0_s{seed}{suffix}"
    return output, native


def process_start(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return stat[19] if stat[0] != "Z" else None
    except OSError:
        return None


def recover_scores(item, dataset, output, native):
    roles = item["roles"]
    baseline = json.loads((output / "baseline_selection.json").read_text())
    raw_path = native / ("sample_efficiency_scores.csv" if dataset == "D065" else "paired_donor_scores.csv")
    if raw_path.exists():
        with raw_path.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        donors = set(temporal.read(roles["test"]["path"])["group"])
        if len(rows) != len(donors) or {row["donor"] for row in rows} != donors:
            raise ValueError("Preexisting donor-score table is incomplete")
        model = np.array([float(row["model_mse"]) for row in rows])
        base = np.array([float(row["baseline_mse"]) for row in rows])
        if not np.isfinite(model).all() or not np.isfinite(base).all():
            raise ValueError("Preexisting donor-score table contains non-finite values")
        if dataset == "D065":
            return {"mean_donor_relative_mse": np.mean(model / base)}
        score = dict(donors_scored=len(rows), model_mse=model.mean(), baseline_mse=base.mean())
    elif dataset == "D065":
        return {"mean_donor_relative_mse": temporal.score(native, item, baseline)}
    else:
        train = paired.read(roles["train"]["path"])
        means = [train["x"][train["label"] == label].mean(axis=0, dtype=float)
                 for label in ("control", paired.STIM)]
        score = paired.score(roles, native, paired.BASELINES.index(baseline["winner"]), means)
    return dict(score, baseline=baseline["winner"])


def resume(group, dataset, job, children):
    item, model, seed = job
    output, native = native_paths(group, dataset, job)
    receipt = output / "receipt.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    inherited = children.get(str(output))
    if inherited:
        while process_start(inherited["pid"]) == inherited["start_ticks"]:
            time.sleep(2)
    if inherited or (native / "fit.json").exists():
        step = dict(case=item.get("id", item.get("case")), model=model, seed=seed, mode="formal",
                    training_donors=item.get("training_donors", item.get("fit_donors")),
                    training_cap_s=SECONDS, resumed_native_worker=True)
        if dataset == "D065":
            step["path"] = str(native)
        else:
            step.update(cell_type=item["cell_type"], native_path=str(native))
        try:
            fit = json.loads((native / "fit.json").read_text())
            step.update(recover_scores(item, dataset, output, native))
            for key in ("training_seconds", "validation_seconds", "inference_seconds",
                        "peak_rss_kib", "cpu_process_seconds", "total_seconds", "adapter_sha256"):
                if key in fit:
                    step[key] = fit[key]
            step["status"] = "SCORED"
        except Exception as exc:
            step.update(status="FAILED", error=f"{type(exc).__name__}: {exc}. See execution.log")
        save(receipt, step)
        print(json.dumps(step), flush=True)
        return step
    if output.exists():
        archive = group / "dispatch_cutover_archive" / output.relative_to(group)
        archive.parent.mkdir(parents=True, exist_ok=True)
        output.rename(archive)
    if dataset == "D065":
        return temporal.run_one(group, job, SECONDS, False)
    return paired.run_one(group, item, model, seed, SECONDS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--cohort", required=True, choices=QUEUES)
    parser.add_argument("--cutover", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    queue, jobs = scheduling(root, args.cohort)
    if args.cutover is None:
        print(json.dumps(queue))
        return
    record = json.loads(args.cutover.read_text())
    group = root / args.cohort
    if not group.is_dir():
        raise FileNotFoundError(group)
    old_pid = record["dispatchers"][args.cohort]
    if process_start(old_pid["pid"]) == old_pid["start_ticks"]:
        raise RuntimeError("Prior dispatcher is still running")
    save(group / "queue_revised.json", queue)
    children = record["children"]
    with ThreadPoolExecutor(max_workers=queue["workers"]) as pool:
        results = list(pool.map(lambda job: resume(group, queue["dataset"], job, children), jobs))
    save(group / "summary.json", results)


if __name__ == "__main__":
    main()
