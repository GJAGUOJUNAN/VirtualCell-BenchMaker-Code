"""Prepare and score paired 16-hour Soskic expression with native treatment adapters."""
import argparse
import csv
import gzip
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

from run_d065 import ENVIRONMENTS, FROZEN, check_dataset_scope, digest, mse, read
from prepare_d065 import MODEL_SEEDS

DATASET = "Soskic16h"
STIM = "stimulated16h"
CELL_TYPES = ("CD4_Naive", "CD4_Memory")
ADAPTERS = {"CellOT": ("vc_cellot", "cellot_native_cpu_trial_v3.py"),
            "scVIDR": ("vc_scvidr", "scvidr_native_cpu_trial_v3.py"),
            "CMonge": ("vc_cmonge", "cmonge_native_trial_v3.py")}
BASELINES = ("No change", "Training stimulated mean", "Paired response shift")


def prepare(source, output):
    selection = source / "soskic_metadata"
    raw = source / "selected_expression"
    manifest = json.loads((raw / "expression_manifest.json").read_text())
    if manifest["count_matrix_state"] != "selected_counts_verified":
        raise ValueError("The count matrix has not passed source verification")
    plan = manifest["paired_16h"]
    rows_file = selection / plan["cell_selection_file"]
    matrix_file = raw / plan["counts"]["file"]
    if digest(rows_file) != plan["cell_selection_sha256"] or digest(matrix_file) != plan["counts"]["sha256"]:
        raise ValueError("Cell panel or count matrix checksum differs")
    with gzip.open(rows_file, "rt", encoding="utf-8", newline="") as stream:
        meta = list(csv.DictReader(stream))
    columns = {key: np.asarray([row[key] for row in meta])
               for key in ("role", "Donor", "Cell_type", "Cell_state", "index", "Cell_culture_batch")}
    genes = np.load(raw / "gene_ids.npy", allow_pickle=False)
    assert len(np.unique(columns["index"])) == len(meta)
    assert set(columns["Cell_state"]) == {"uns", "stim"}
    counts = load_npz(matrix_file)
    assert counts.shape == (len(meta), len(genes))
    norm = counts.multiply(10000 / counts.sum(axis=1).A).tocsr()
    norm.data = np.log1p(norm.data)
    calibration = norm[(columns["role"] == "calibration") & (columns["Cell_state"] == "uns")]
    variance = np.asarray(calibration.power(2).mean(axis=0) - np.square(calibration.mean(axis=0))).ravel()
    index = np.sort(np.argsort(-variance, kind="stable")[:256])
    features = norm[:, index].toarray().astype(np.float32)
    labels = np.where(columns["Cell_state"] == "uns", "control", STIM)
    output.mkdir(parents=True, exist_ok=False)

    def panel(path, keep, role_labels):
        np.savez_compressed(path, x=features[keep], genes=genes[index], label=labels[keep],
                            cell_id=columns["index"][keep], group=columns["Donor"][keep],
                            batch=columns["Cell_culture_batch"][keep])
        return dict(path=str(path.resolve()), sha256=digest(path), labels=list(role_labels))

    draws = [(f"draw{i:02d}_n{n}", donors) for i, draw in enumerate(plan["draws"], 1)
             for n, donors in draw["donors_by_training_size"].items() if int(n) in (6, 10, 20)]
    result = []
    for cell_type in CELL_TYPES:
        folder = output / cell_type
        folder.mkdir()
        cell_mask = columns["Cell_type"] == cell_type
        validation = columns["role"] == "calibration"
        test = columns["role"] == "test"
        roles = {"val": panel(folder / "val.npz", cell_mask & validation, ("control", STIM)),
                 "query": panel(folder / "query.npz", cell_mask & test & (labels == "control"), ("control",)),
                 "test": panel(folder / "test.npz", cell_mask & test & (labels == STIM), (STIM,))}
        for case, donors in draws:
            train = cell_mask & (columns["role"] == "fit_pool") & np.isin(columns["Donor"], donors)
            assert train.sum() == 128 * len(donors)
            roles_case = dict(roles, train=panel(folder / f"{case}.npz", train, ("control", STIM)))
            result.append(dict(case=case, cell_type=cell_type, roles=roles_case, dataset=DATASET,
                               fit_donors=len(donors)))
    (output / "manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def baseline_predictions(source, control_mean, treatment_mean):
    return source, treatment_mean[None], np.maximum(0, source + treatment_mean - control_mean)


def baseline_fit(roles, path):
    train, val = [read(roles[role]["path"]) for role in ("train", "val")]
    means = [train["x"][train["label"] == label].mean(axis=0, dtype=float) for label in ("control", STIM)]
    errors = []
    for donor in np.unique(val["group"]):
        selected = val["group"] == donor
        source = val["x"][selected & (val["label"] == "control")]
        target = val["x"][selected & (val["label"] == STIM)]
        assert len(source) == len(target) == 64
        errors.append([mse(estimated, target) for estimated in baseline_predictions(source, *means)])
    means_error = np.mean(errors, axis=0)
    best = int(np.argmin(means_error))
    path.write_text(json.dumps({"winner": BASELINES[best],
                                "validation_donor_macro_mse": dict(zip(BASELINES, means_error.tolist()))},
                               indent=2), encoding="utf-8")
    return best, means


def score(roles, folder, choice, means):
    query, test = [read(roles[role]["path"]) for role in ("query", "test")]
    forecast = read(folder / "predictions.npz")
    predicted = forecast["pred"][0]
    assert forecast["labels"].tolist() == [STIM]
    assert np.array_equal(forecast["genes"], query["genes"])
    assert np.array_equal(forecast["query_control"], query["x"])
    assert predicted.shape == query["x"].shape and np.isfinite(predicted).all()
    donors = np.unique(query["group"])
    assert len(donors) == 17 and np.array_equal(donors, np.unique(test["group"]))
    rows = []
    for donor in donors:
        source_mask = query["group"] == donor
        target = test["x"][test["group"] == donor]
        source = query["x"][source_mask]
        assert len(source) == len(target) == 64
        comparator = baseline_predictions(source, *means)[choice]
        rows.append(dict(donor=donor, model_mse=mse(predicted[source_mask], target),
                         baseline_mse=mse(comparator, target)))
    with (folder / "paired_donor_scores.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return dict(donors_scored=len(rows), model_mse=np.mean([r["model_mse"] for r in rows]),
                baseline_mse=np.mean([r["baseline_mse"] for r in rows]))


def run_one(output, item, model, seed, seconds):
    name = item["case"]
    folder = output.resolve() / name / item["cell_type"] / model / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    result = dict(case=name, cell_type=item["cell_type"], model=model, seed=seed,
                  training_donors=item["fit_donors"], training_cap_s=seconds)
    try:
        env_name, adapter = ADAPTERS[model]
        for name in ("code", "protocol", "sources"):
            (folder / name).mkdir()
        # Budget and outputs belong to the new study. CPU exclusion uses the existing global locks.
        lease = (FROZEN / "code/resource_lease.py").read_text()
        lease = lease.replace("def active_affinity_reservations():",
                              f"LOCKS = Path({str(FROZEN / 'protocol')!r})\ndef active_affinity_reservations():")
        lease = lease.replace("F/'protocol/inherited_affinity_reservations.json'", "LOCKS/'inherited_affinity_reservations.json'")
        lease = lease.replace("F/'protocol'/('cpu_block_'", "LOCKS/('cpu_block_'").replace(".open('a')", ".open('r')")
        assert "LOCKS/('cpu_block_'" in lease and ".open('a')" not in lease
        (folder / "code/resource_lease.py").write_text(lease, encoding="utf-8")
        (folder / "protocol/effective_protocol.json").write_text(json.dumps(
            {"training_budget_seconds": seconds, "training_best_seconds": seconds}), encoding="utf-8")
        original = FROZEN / "code" / adapter
        script = folder / "code" / adapter
        source = original.read_text()
        if model == "CMonge":
            assert source.count("d=='D015'") == 2 and source.count("condition=='lps4'") == 1
            source = source.replace("d=='D015'", f"d in ('D015', {DATASET!r})")
            source = source.replace("condition=='lps4'", f"condition in ('lps4', {STIM!r})")
            source = source.replace("Known categorical LPS identity", "Known categorical stimulus identity")
        if model == "CellOT":
            # Write the checkpoint and retain its exact weights in RAM for old PyTorch.
            choose = "if vm<best:best=vm;bad=0;checkpoint(out/'best_checkpoint.pt')"
            loop = "  for iteration in range(1,100001):"
            assert source.count(choose) == source.count(loop) == 1
            source = source.replace(loop, "  best_snapshot=None\n" + loop)
            source = source.replace(choose, choose + ";best_snapshot={str(s):"
                                    "{k:{n:t.detach().clone() for n,t in m.state_dict().items()} "
                                    "for k,m in zip(('f','g'), pair)} for s,pair in models.items()}")
            first = source.index("   if (out/'best_checkpoint.pt').exists():")
            last = source.index("   q=read(panel", first)
            source = source[:first] + ("   if best_snapshot is not None:\n"
                                      "    for s,(f,g) in models.items():"
                                      "f.load_state_dict(best_snapshot[s]['f']);"
                                      "g.load_state_dict(best_snapshot[s]['g'])\n") + source[last:]
        compile(source, str(script), "exec")
        script.write_text(source, encoding="utf-8")
        result["original_adapter_sha256"] = digest(original)
        result["adapter_sha256"] = digest(script)
        board = "best" if model == "CellOT" else "budget"   # Native CellOT CPU adapter CLI.
        roles = item["roles"]
        assert all(digest(Path(role["path"])) == role["sha256"] for role in roles.values())
        (folder / "sources/Panel_Inventory.json").write_text(json.dumps([item], indent=2), encoding="utf-8")
        winner, means = baseline_fit(roles, folder / "baseline_selection.json")
        environment = dict(os.environ, OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8",
                           MKL_NUM_THREADS="8", MPLBACKEND="Agg", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
        with (folder / "execution.log").open("w", encoding="utf-8") as stream:
            subprocess.run([str(ENVIRONMENTS / env_name / "bin/python"), str(script), "--dataset", DATASET,
                            "--board", board, "--phase", "repeat", "--candidate", "0", "--seed", str(seed)],
                           check=True, stdout=stream, stderr=subprocess.STDOUT, cwd=folder,
                           env=environment, timeout=seconds + 900)
        suffix = "_sync_v3" if model == "CMonge" else ""
        native = folder / "runs" / board / f"{DATASET}_{model}" / f"repeat_c0_s{seed}{suffix}"
        fit = json.loads((native / "fit.json").read_text())
        result.update(score(roles, native, winner, means))
        for key in ("training_seconds", "validation_seconds", "inference_seconds", "peak_rss_kib", "cpu_process_seconds"):
            result[key] = fit.get(key)
        result.update(status="SCORED", baseline=BASELINES[winner], native_path=str(native))
    except Exception as exc:
        result.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
    (folder / "receipt.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)
    return result


def run_batch(panels, out, seconds, models, pilot, workers):
    manifest = json.loads((panels / "manifest.json").read_text())
    manifest.sort(key=lambda item: (item["fit_donors"], item["case"], item["cell_type"]))
    cases = [item for item in manifest if item["fit_donors"] in (6, 10, 20)
             if not pilot or item["case"] == "draw01_n6"]
    seeds = MODEL_SEEDS[:1] if pilot else MODEL_SEEDS
    jobs = [(item, model, seed) for item in cases for model in models for seed in seeds]
    assert len(jobs) == len(CELL_TYPES) * len(models) * len(seeds) * (1 if pilot else 15)
    out.mkdir(parents=True, exist_ok=False)
    (out / "queue.json").write_text(json.dumps({"pilot": pilot, "models": models, "workers": workers,
                                               "planned_fits": len(jobs), "cap_seconds": seconds}, indent=2))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        receipts = list(pool.map(lambda job: run_one(out, *job, seconds), jobs))
    (out / "summary.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--panels", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke", type=Path)
    group.add_argument("--formal", type=Path)
    parser.add_argument("--pilot-seconds", type=int, default=75)
    parser.add_argument("--models", nargs="+", choices=ADAPTERS, default=["CellOT", "scVIDR"])
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    options = parser.parse_args()
    check_dataset_scope(options.source.resolve().parents[1], DATASET)
    if not (options.panels / "manifest.json").exists():
        prepare(options.source, options.panels)
    if options.smoke:
        run_batch(options.panels, options.smoke, options.pilot_seconds, options.models, True, options.workers)
    elif options.formal:
        run_batch(options.panels, options.formal, 1800, options.models, False, options.workers)
