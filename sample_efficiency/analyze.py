"""Summarize completed D065 model runs and estimate conditional sample thresholds."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from prepare_d065 import MODELS

LEVELS = (6, 10, 20)


def table(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def gain(model, baseline, axis):
    return 100 * (1 - np.mean(model, axis=axis) / np.mean(baseline, axis=axis))


def summarize(root, cohort, output):
    manifest = json.loads((root / "D065/manifest.json").read_text())
    with np.load(manifest["fixed"]["test"]["path"], allow_pickle=False) as test:
        groups = dict(zip(test["group"].astype(str), test["experiment"].astype(str)))
    donors = sorted(groups)
    strata = [np.array([i for i, d in enumerate(donors) if groups[d] == e])
              for e in sorted(set(groups.values()))]
    scores, receipts = [], []
    by_group = defaultdict(dict)
    for path in sorted((root / cohort).glob("*/**/receipt.json")):
        receipt = json.loads(path.read_text())
        if receipt["training_donors"] not in LEVELS:
            continue
        receipts.append(receipt)
        if receipt["status"] != "SCORED":
            continue
        native = Path(receipt["path"])
        with (native / "sample_efficiency_scores.csv").open(encoding="utf-8") as stream:
            rows = {row["donor"]: row for row in csv.DictReader(stream)}
        assert set(rows) == set(donors)
        model = np.array([float(rows[d]["model_mse"]) for d in donors])
        baseline = np.array([float(rows[d]["baseline_mse"]) for d in donors])
        model_energy = np.array([float(rows[d]["model_energy_16"]) for d in donors])
        baseline_energy = np.array([float(rows[d]["baseline_energy_16"]) for d in donors])
        assert np.isfinite(model).all() and np.isfinite(baseline).all() and np.all(baseline > 0)
        assert np.isfinite(model_energy).all() and np.isfinite(baseline_energy).all()
        key = (receipt["model"], receipt["training_donors"])
        by_group[key][receipt["case"], receipt["seed"]] = (model, baseline)
        scores.append({
            **{k: receipt[k] for k in ("mode", "model", "training_donors", "case", "seed")},
            "donor_macro_model_mse": model.mean(), "donor_macro_baseline_mse": baseline.mean(),
            "gain_pct": gain(model, baseline, 0), "better_donors": int((model < baseline).sum()),
            "donor_macro_model_energy_16": model_energy.mean(),
            "donor_macro_baseline_energy_16": baseline_energy.mean(),
            **{k: receipt.get(k) for k in ("training_seconds", "validation_seconds",
                                          "inference_seconds", "peak_rss_kib", "cpu_process_seconds")},
        })
    output.mkdir(parents=True, exist_ok=True)
    table(output / "scored_runs.csv", scores)
    results, thresholds = [], []
    for model in MODELS:
        for n in LEVELS:
            observed = by_group[model, n]
            expected = 15
            record = dict(model=model, fit_donors=n, calibration_donors=6,
                          scored=len(observed), planned=expected, gain_mean_pct=None,
                          lower_one_sided_pct=None, proportion_runs_improved=None,
                          supports_advantage=None)
            if len(observed) == expected and cohort == "formal_30min":
                # Entire ordered subset draws are resampled with all compute seed outcomes retained.
                pairs = [observed[key] for key in sorted(observed)]
                a, b = (np.stack(x).reshape((-1, 3, len(donors))) for x in zip(*pairs))
                score = gain(a, b, 2)
                rng = np.random.default_rng(88117)
                bootstrap = []
                for _ in range(10000):
                    cols = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
                    draws = rng.integers(0, a.shape[0], size=a.shape[0])
                    bootstrap.append(gain(a[draws][:, :, cols], b[draws][:, :, cols], 2).mean())
                lower = float(np.quantile(bootstrap, .05 / len(LEVELS)))
                fraction = float(np.mean(score > 0))
                record.update(gain_mean_pct=float(score.mean()), lower_one_sided_pct=lower,
                              proportion_runs_improved=fraction, supports_advantage=lower > 1 and fraction >= .8)
            results.append(record)
        assessment = [p for p in results if p["model"] == model]
        if any(r["supports_advantage"] is None for r in assessment):
            status, threshold = "PENDING", None
        else:
            threshold = next((n for i, n in enumerate(LEVELS)
                              if all(r["supports_advantage"] for r in assessment[i:])), None)
            status = "REACHED" if threshold is not None else "NOT_REACHED_IN_OBSERVED_RANGE"
        thresholds.append(dict(model=model, status=status, fit_donors=threshold,
                               with_calibration_donors=threshold + 6 if threshold else None))
    table(output / "learning_curves.csv", results)
    table(output / "sample_thresholds.csv", thresholds)
    (output / "receipts.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")
    return scores, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    scores, results = summarize(options.root, options.cohort, options.out)
    print(json.dumps({"scored": len(scores), "complete_curve_points": sum(r["gain_mean_pct"] is not None for r in results)}))
