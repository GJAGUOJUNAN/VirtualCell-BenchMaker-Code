"""Read-only secondary analyses of the frozen fair-review artifacts."""

import csv
import json
import math
import os
import statistics
from collections import defaultdict
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "code"))
from resource_lease import acquire_cpu_block

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
lease, lease_file = acquire_cpu_block(8)

import numpy as np

SEEDS = trial_analysis["SEEDS"]
read_json = trial_analysis["read_json"]
common_units = trial_analysis["common_units"]


def analyze_donors(groups):
    details, summaries = [], []
    for (track, board, dataset), models in sorted(groups.items()):
        if (track, dataset) != ("C", "D065"):
            continue
        all_scores = [scores for trials in models.values() for scores in trials.values()]
        units = common_units(all_scores)
        if len(units) != 12 or any(set(scores) != set(units) for scores in all_scores):
            raise ValueError("D065 requires the same 12 scored units across models and seeds")
        if len({all_scores[0][unit][5] for unit in units}) != 1:
            raise ValueError("D065 requires a single held-out stage")
        for model, trials in sorted(models.items()):
            scores_path = next(
                row["path"] for row in inventory
                if (row["dataset"], row["board"], row["model"], row["seed"])
                == (dataset, board, model, SEEDS[0])
            )
            with (Path(scores_path) / "scores.csv").open() as handle:
                donor_ids = {row["unit"]: row["donor"] for row in csv.DictReader(handle)}
            if len(set(donor_ids.values())) != 12 or "" in donor_ids.values():
                raise ValueError("D065 test units must be distinct donors")
            values = np.array([[trials[seed][unit][:3] for unit in units] for seed in SEEDS])
            errors = values[:, :, 0]
            for field, baseline_name in ((1, "original"), (2, "optimized")):
                reference = values[0, :, field]
                if reference.sum() <= 0:
                    raise ValueError("D065 pooled reference must be positive")
                wins = errors < reference
                for i, unit in enumerate(units):
                    details.append(dict(board=board, model=model, donor=donor_ids[unit],
                                        baseline=baseline_name, baseline_mse=float(reference[i]),
                                        **{f"mse_seed_{seed}": float(errors[k, i])
                                           for k, seed in enumerate(SEEDS)},
                                        seeds_better=int(wins[:, i].sum())))
                pooled = errors.mean(axis=0)
                draws = np.random.default_rng(737).integers(0, len(units), (20000, len(units)))
                denominators = reference[draws].sum(axis=1)
                valid = denominators > 0
                gains = 100 * (1 - pooled[draws[valid]].sum(axis=1) / denominators[valid])
                summaries.append(dict(board=board, model=model, baseline=baseline_name,
                                      donors=len(units), better_each_seed=wins.sum(axis=1).tolist(),
                                      better_all_seeds=int(wins.all(axis=0).sum()),
                                      worse_all_seeds=int((errors > reference).all(axis=0).sum()),
                                      better_seed_average=int((pooled < reference).sum()),
                                      pooled_gain_pp=float(100 * (1 - pooled.sum() / reference.sum())),
                                      donor_bootstrap_95_pp=np.quantile(gains, [.025, .975]).tolist(),
                                      bootstrap_draws=int(valid.sum())))
    if not summaries:
        raise ValueError("No complete D065 board")
    return details, summaries


def condition_targets(test_x, test_labels, controls, condition):
    target = test_x[test_labels == condition].mean(axis=0, dtype=np.float64)
    observed = target - controls
    ordered = np.argsort(-np.abs(observed), kind="stable")
    gene_sets = {}
    for fraction in (.05, .10):
        count = math.ceil(fraction * observed.size)
        ids = ordered[:count]
        gene_sets[fraction] = ids[observed[ids] != 0]
    return target, observed, gene_sets


def prediction_means(path, genes, conditions):
    # The NPY payload is stored as a single array. Compute its means once per repeat.
    with np.load(path, allow_pickle=False) as payload:
        if not np.array_equal(payload["genes"], genes):
            raise ValueError(f"Gene axis mismatch: {path}")
        labels = payload["labels"].astype(str)
        if len(set(labels)) != len(labels) or not set(conditions) <= set(labels):
            raise ValueError(f"Condition axis mismatch: {path}")
        predictions = payload["pred"]
        return {label: predictions[i].mean(axis=0, dtype=np.float64)
                for i, label in enumerate(labels) if label in conditions}


def direction_accuracy(mean, controls, observed, ids):
    if not len(ids):
        return None
    predicted = np.sign((mean - controls)[ids])
    return float(np.mean(predicted == np.sign(observed[ids])))


def analyze_genetics(groups):
    panels = {x["dataset"]: x for x in read_json(Path("sources/Panel_Inventory.json"))}
    details, coverage = [], []
    for dataset in sorted({d for t, _, d in groups if t == "A"}):
        panel = panels[dataset]
        with np.load(panel["roles"]["test"]["path"], allow_pickle=False) as test:
            genes, test_x, labels = test["genes"], test["x"], test["label"].astype(str)
            test_group = test["group"].astype(str)
        with np.load(panel["roles"]["query"]["path"], allow_pickle=False) as query:
            if not np.array_equal(query["genes"], genes):
                raise ValueError(f"Control gene axis mismatch: {dataset}")
            controls = query["x"].mean(axis=0, dtype=np.float64)
            control_groups = set(query["group"].astype(str))
        root = Path("baselines") / dataset
        index = {x["unit"]: x["array_index"] for x in read_json(root / "prediction_index.json")}
        for board in ("best", "budget"):
            models = groups.get(("A", board, dataset), {})
            if not models:
                continue
            trial_rows = [r for r in inventory if (r["track"], r["board"], r["dataset"])
                          == ("A", board, dataset) and r["model"] in models]
            all_scores = [scores for trials in models.values() for scores in trials.values()]
            units = common_units(all_scores)
            targets = {u: condition_targets(test_x, labels, controls, u) for u in units}
            with np.load(root / "predictions.npz", allow_pickle=False) as base:
                opt = {u: base[f"optimized_{index[u]}"].mean(axis=0, dtype=np.float64)
                       for u in units}
            group_counts = [len(set(test_group[labels == u]) & control_groups) for u in units]
            coverage.append(dict(dataset=dataset, board=board, complete_models=len(models),
                                 scored_repeats=len(trial_rows), shared_conditions=len(units),
                                 frozen_test_conditions=len(set(labels)),
                                 conditions_with_two_matched_group_labels=sum(n >= 2 for n in group_counts),
                                 min_matched_group_labels=min(group_counts),
                                 max_matched_group_labels=max(group_counts)))
            for row in trial_rows:
                model, seed = row["model"], row["seed"]
                means = prediction_means(Path(row["path"]) / "predictions.npz", genes, units)
                for label, (target, observed, gene_sets) in targets.items():
                    score = models[model][seed][label]
                    for mean, expected in zip((means[label], controls, opt[label]), score[:3]):
                        if not math.isclose(float(np.mean((mean - target) ** 2)), expected,
                                            rel_tol=1e-5, abs_tol=1e-9):
                            raise ValueError(f"Cannot reproduce frozen MSE: {row['path']} {label}")
                    for fraction, ids in gene_sets.items():
                        details.append(dict(dataset=dataset, board=board, model=model, seed=seed,
                                            condition=label, fraction=fraction, genes=len(ids),
                                            model_mse=score[0], optimized_mse=score[2],
                                            model_accuracy=direction_accuracy(means[label], controls, observed, ids),
                                            optimized_accuracy=direction_accuracy(opt[label], controls, observed, ids)))
    if not details:
        raise ValueError("No genetic predictions were scored")
    grouped = defaultdict(list)
    for row in details:
        grouped[tuple(row[k] for k in ("dataset", "board", "model", "fraction", "seed"))].append(row)
    summaries = []
    for (dataset, board, model, fraction, seed), rows in sorted(grouped.items()):
        valid = [r for r in rows if r["genes"]]
        if not valid:
            continue
        model_accuracy = statistics.mean(r["model_accuracy"] for r in valid)
        baseline_accuracy = statistics.mean(r["optimized_accuracy"] for r in valid)
        model_mse = statistics.mean(r["model_mse"] for r in valid)
        baseline_mse = statistics.mean(r["optimized_mse"] for r in valid)
        summaries.append(dict(dataset=dataset, board=board, model=model,
                              fraction=fraction, seed=seed, conditions=len(valid),
                              model_direction_pct=100 * model_accuracy,
                              baseline_direction_pct=100 * baseline_accuracy,
                              direction_gap_pp=100 * (model_accuracy - baseline_accuracy),
                              model_mse=model_mse, baseline_mse=baseline_mse))
    return details, dict(coverage=coverage, seed_summary=summaries,
                         scope="Observed pooled query-referenced shifts in the top 5% and 10% by absolute size. "
                               "Ties use frozen gene order. Zero observed shifts are omitted and predicted "
                               "zero shifts are counted as no correct direction. Conditions are weighted equally. "
                               "D029 test is one author run. D036 and D045 group labels are technical. "
                               "The score is descriptive and does not validate differential expression.")


groups, inventory, incomplete = trial_analysis["load_trials"]()
mode = os.environ["VC_NM_FOLLOWUP"]
if mode == "donors":
    details, summary = analyze_donors(groups)
else:
    details, summary = analyze_genetics(groups)
print(json.dumps(dict(mode=mode, seeds=SEEDS, details=details, summary=summary),
                 ensure_ascii=True, allow_nan=False))


