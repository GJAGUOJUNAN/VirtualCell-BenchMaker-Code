"""Score the fixed independent study after all nine fits have completed."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    protocol = json.loads((ROOT / "protocol.json").read_text())
    manifest = json.loads((ROOT / "panels/manifest.json").read_text())
    clock_receipts = []
    for fold in protocol["folds"]:
        for seed in protocol["seeds"]:
            directory = ROOT / "formal_runs" / f"fold{fold['fold']}" / f"seed{seed}"
            fit_path = directory / "fit.json"
            if not fit_path.exists():
                raise SystemExit("All nine fits must complete before test scoring")
            fit = json.loads(fit_path.read_text())
            if fit["test_expression_loaded"] or fit["pretrained_weights_used"]:
                raise ValueError("Unexpected training information access")
            if sorted(fit["celltype_context"]) != sorted(manifest["selected_celltypes"]):
                raise ValueError("Celltype information mismatch")
            if digest(directory / "predictions.npz") != fit["prediction_sha256"]:
                raise ValueError("Prediction checksum mismatch")
            if fit["protocol_sha256"] != digest(ROOT / "protocol.json"):
                raise ValueError("Training receipt references a different effective protocol")
            replay_path = ROOT / "verification" / f"weight_replay_fold{fold['fold']}_seed{seed}.json"
            replay = json.loads(replay_path.read_text())
            if not replay["passed"] or replay["prediction_sha256"] != fit["prediction_sha256"]:
                raise ValueError("Saved weight replay verification failed")
            if replay["checkpoint_sha256"] != digest(directory / "best_checkpoint.msgpack"):
                raise ValueError("Checkpoint changed after replay verification")
            clocks = [json.loads(line) for line in (directory / "native_update_clock.jsonl").read_text().splitlines()]
            if not clocks or any(row["start_elapsed"] >= protocol["budget_seconds"] for row in clocks):
                raise ValueError("A native optimizer step started outside the frozen budget")
            if len(clocks) != fit["steps"]:
                raise ValueError("Optimizer update clock count mismatch")
            clock_receipts.append(dict(fold=fold["fold"], seed=seed, steps=fit["steps"],
                                       last_update_end_seconds=clocks[-1]["end_elapsed"],
                                       last_update_started_below_cap=True,
                                       final_validation_seconds=fit["final_validation_seconds"],
                                       prediction_and_save_seconds=fit["prediction_and_save_seconds"]))
    rows = []
    for fold, receipt in zip(protocol["folds"], manifest["folds"]):
        panel = ROOT / "panels" / f"fold{fold['fold']}"
        for role, record in receipt["roles"].items():
            if digest(panel / f"{role}.npz") != record["sha256"]:
                raise ValueError(f"Panel changed at fold{fold['fold']} {role}")
        selection = json.loads((ROOT / "baselines" / f"fold{fold['fold']}" / "selection.json").read_text())
        if selection["test_expression_loaded"]:
            raise ValueError("Baseline selection used test expression")
        if selection["selected_candidate"] != int(np.argmin(selection["validation_mse"])):
            raise ValueError("Baseline selection disagrees with validation scores")
        if selection["selected_name"] != protocol["baseline_candidates"][selection["selected_candidate"]]:
            raise ValueError("Baseline candidate identity mismatch")
        baseline = load(ROOT / "baselines" / f"fold{fold['fold']}" / "predictions.npz")
        if not np.array_equal(baseline["selected"], baseline["all_candidates"][:, selection["selected_candidate"]]):
            raise ValueError("Baseline prediction and selection mismatch")
        query = load(panel / "query.npz")
        truth = load(panel / "test.npz")
        train = load(panel / "train.npz")
        validation = load(panel / "val.npz")
        donors = [set(data["donor"]) for data in (train, validation, truth)]
        if any(donors[i] & donors[j] for i in range(3) for j in range(i)):
            raise ValueError("Donor leakage")
        if set(query["barcode"]) & set(truth["barcode"]):
            raise ValueError("Query/test cell overlap")
        for data in (train, validation, query, baseline):
            if not np.array_equal(truth["genes"], data["genes"]):
                raise ValueError("Evaluation gene mismatch")
        units = baseline["units"]
        observed = np.asarray([truth["x"][truth["unit"] == unit].mean(axis=0, dtype=np.float64)
                               for unit in units])
        reference_errors = np.mean((baseline["all_candidates"] - observed[:, None]) ** 2, axis=2)
        for seed in protocol["seeds"]:
            directory = ROOT / "formal_runs" / f"fold{fold['fold']}" / f"seed{seed}"
            prediction = load(directory / "predictions.npz")
            if not np.array_equal(prediction["barcode"], query["barcode"]):
                raise ValueError("Prediction/query barcode mismatch")
            if not np.array_equal(prediction["genes"], truth["genes"]):
                raise ValueError("Prediction/test gene mismatch")
            for index, unit in enumerate(units):
                mask = prediction["unit"] == unit
                predicted = prediction["pred"][mask].mean(axis=0, dtype=np.float64)
                error = float(np.mean((predicted - observed[index]) ** 2))
                donor, kind = str(unit).split("::", 1)
                row = dict(fold=fold["fold"], seed=seed, donor=donor, celltype=kind,
                           model_mse=error, baseline_mse=float(reference_errors[index, selection["selected_candidate"]]),
                           selected_baseline=selection["selected_name"],
                           test_cells=int(np.sum(truth["unit"] == unit)), query_cells=int(mask.sum()))
                row.update({name + "_mse": float(reference_errors[index, i])
                            for i, name in enumerate(protocol["baseline_candidates"])})
                rows.append(row)
    donor_seed = defaultdict(list)
    for row in rows:
        donor_seed[row["donor"], row["seed"]].append(row)
    donor_seed_rows = []
    for (donor, seed), units in sorted(donor_seed.items()):
        model = float(np.mean([row["model_mse"] for row in units]))
        baseline = float(np.mean([row["baseline_mse"] for row in units]))
        donor_seed_rows.append(dict(donor=donor, seed=seed, celltypes=len(units),
                                    model_mse=model, baseline_mse=baseline,
                                    gain_pct=100 * (1 - model / baseline)))
    seed_rows = []
    for seed in protocol["seeds"]:
        donors = [row for row in donor_seed_rows if row["seed"] == seed]
        if len(donors) != 6:
            raise ValueError("Exactly six held-out donors required")
        model = float(np.mean([row["model_mse"] for row in donors]))
        baseline = float(np.mean([row["baseline_mse"] for row in donors]))
        gain = 100 * (1 - model / baseline)
        seed_rows.append(dict(seed=seed, donors=6, model_mse=model, baseline_mse=baseline,
                              gain_pct=gain, decision="PASS" if gain > 1 else "FAIL"))
    donor_rows = []
    for donor in sorted({row["donor"] for row in donor_seed_rows}):
        seeds = [row for row in donor_seed_rows if row["donor"] == donor]
        model = float(np.mean([row["model_mse"] for row in seeds]))
        baseline = seeds[0]["baseline_mse"]
        donor_rows.append(dict(donor=donor, model_mse=model, baseline_mse=baseline,
                               gain_pct=100 * (1 - model / baseline),
                               better_all_seeds=all(row["gain_pct"] > 0 for row in seeds)))
    result = dict(study=protocol["study"], independent_original_studies=1,
                  model="CMonge", fits=9, test_donors=6,
                  celltypes=manifest["selected_celltypes"],
                  decision="PASS" if all(row["decision"] == "PASS" for row in seed_rows) else "FAIL",
                  seed_results=seed_rows, donor_results=donor_rows,
                  protocol_sha256=digest(ROOT / "protocol.json"),
                  baseline_selections=[json.loads((ROOT / "baselines" / f"fold{fold['fold']}" / "selection.json").read_text())["selected_name"]
                                       for fold in protocol["folds"]],
                  budget_clock_receipts=clock_receipts,
                  source_and_panel_hashes_verified=True, donor_and_barcode_isolation_verified=True,
                  saved_weights_reproduce_query_predictions=True,
                  computational_seeds_are_biological_replicates=False)
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    write_csv(output / "unit_scores.csv", rows)
    write_csv(output / "donor_seed_scores.csv", donor_seed_rows)
    write_csv(output / "seed_summary.csv", seed_rows)
    write_csv(output / "donor_summary.csv", donor_rows)
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(dict(decision=result["decision"], seed_results=seed_rows)))


if __name__ == "__main__":
    main()
