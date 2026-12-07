"""Rebuild manuscript analysis tables from the bundled, frozen score inputs."""

import argparse
import csv
import gzip
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

from pipeline.analyze_cross_dataset_advantage import SEEDS, analyze, compare_datasets

ROOT = Path(__file__).resolve().parent


def read_data(name):
    with gzip.open(ROOT / "data" / f"{name}.json.gz", "rt", encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def donor_summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["board"], row["model"], row["baseline"]].append(row)
    results = []
    for (board, model, baseline), donors in sorted(grouped.items()):
        ref = [row["baseline_mse"] for row in donors]
        values = [[row[f"mse_seed_{seed}"] for seed in SEEDS] for row in donors]
        wins = [sum(mse < b for mse in seed_errors)
                for b, seed_errors in zip(ref, values)]
        results.append(dict(board=board, model=model, baseline=baseline, donors=len(donors),
                            better_each_seed=[sum(e[i] < b for e, b in zip(values, ref))
                                              for i in range(len(SEEDS))],
                            better_all_seeds=wins.count(len(SEEDS)),
                            pooled_gain_pct=100 * (1 - sum(map(statistics.mean, values)) / sum(ref))))
    return results


def genetic_summary(rows):
    grouped = defaultdict(list)
    fields = ("dataset", "board", "model", "fraction", "seed")
    for row in rows:
        if row["genes"]:
            grouped[tuple(row[field] for field in fields)].append(row)
    results = []
    for key, conditions in sorted(grouped.items()):
        means = {field: statistics.mean(row[field] for row in conditions)
                 for field in ("model_accuracy", "optimized_accuracy", "model_mse", "optimized_mse")}
        results.append(dict(zip(fields, key), conditions=len(conditions),
                            model_direction_pct=100 * means["model_accuracy"],
                            baseline_direction_pct=100 * means["optimized_accuracy"],
                            direction_gap_pp=100 * (means["model_accuracy"] - means["optimized_accuracy"]),
                            model_mse=means["model_mse"], baseline_mse=means["optimized_mse"]))
    return results


def verify_inputs():
    manifest = json.loads((ROOT / "data" / "sha256.json").read_text(encoding="utf-8"))
    for name, digest in manifest.items():
        if hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input checksum mismatch: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    verify_inputs()
    snapshot = read_data("score_snapshot")
    groups = {(track, board, dataset): {
        model: {int(seed): units for seed, units in trials.items()}
        for model, trials in models.items()
    } for track, board, dataset, models in snapshot["groups"]}
    model_gains, pairs = analyze(groups)
    sensitivity = {str(threshold): compare_datasets(pairs, threshold)[0]
                   for threshold in (0., 1., 5.)}
    _, reversals = compare_datasets(pairs, 1.)
    donor_rows = donor_summary(read_data("donor_scores"))
    genetic_rows = genetic_summary(read_data("genetic_direction_scores"))

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("model_gains", model_gains), ("reversals", reversals),
                           ("donor_summary", donor_rows), ("genetic_summary", genetic_rows)):
        write_csv(out / f"{filename}.csv", rows)
    summary = dict(scored_repeats=snapshot["scored_repeats"],
                   expected_repeats=snapshot["expected_repeats"],
                   incomplete_groups=snapshot["incomplete"], model_board_groups=len(model_gains),
                   reversal_threshold_pp=1, reversals=len(reversals),
                   threshold_sensitivity=sensitivity, donor_comparisons=len(donor_rows),
                   genetic_seed_comparisons=len(genetic_rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "threshold_sensitivity"}))


if __name__ == "__main__":
    main()
