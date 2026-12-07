"""Read sealed scoring artifacts and compare matched models across datasets."""

import csv
import itertools
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path.cwd()
SEEDS = (11017, 22039, 33071)
ENDPOINTS = {"A": "genetic", "B": "chemical_or_stimulus", "D": "regulatory"}
THRESHOLDS_PP = (0., 1., 5.)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_scores(path, dataset, model):
    result = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            unit = row.get("unit") or row["condition"]
            original = row.get("baseline_mean_mse") or row["no_change_mse"]
            values = tuple(float(x) for x in (
                row["mean_expression_mse"], original, row["optimized_baseline_mse"],
            ))
            if (unit in result or not unit or row["dataset"] != dataset
                    or row["model"] != model or not all(map(math.isfinite, values))
                    or min(values) < 0 or not row["test_sha256"] or not row["query_sha256"]):
                raise ValueError(f"Invalid score record: {path}: {unit}")
            result[unit] = (*values, row["test_sha256"], row["query_sha256"],
                            row.get("stage") or "")
    if not result:
        raise ValueError(f"No scores: {path}")
    return result


def load_trials():
    roster = read_json(ROOT / "sources/Priority96_Run_Status.json")["rows"]
    versions = read_json(ROOT / "configs/current_trial_versions.json")
    groups = defaultdict(dict)
    inventory, incomplete = [], []
    for row in roster:
        if row["status"] != "REAL_PREDICTION_SCORED":
            continue
        dataset, model, track = (row[k] for k in ("dataset", "model", "track"))
        suffix = versions.get(model, "")
        for board in ("best", "budget"):
            candidates = {}
            root = ROOT / "runs" / board / f"{dataset}_{model}"
            pattern = re.compile(r"repeat_c([0-2])_s(11017|22039|33071)" + re.escape(suffix))
            for path in sorted(root.glob("repeat*")):
                match = pattern.fullmatch(path.name)
                if not match or not (path / "score_acceptance.json").is_file():
                    continue
                candidate, seed = map(int, match.groups())
                fit = read_json(path / "fit.json")
                status = read_json(path / "status.json")
                if (seed in candidates or fit.get("seed") != seed
                        or fit.get("candidate") != candidate
                        or status.get("status") != "PREDICTION_COMPLETE"):
                    raise ValueError(f"Unexpected trial identity or status: {path}")
                scores = read_scores(path / "scores.csv", dataset, model)
                candidates[seed] = (candidate, scores)
                inventory.append(dict(track=track, board=board, dataset=dataset,
                                      model=model, seed=seed, candidate=candidate,
                                      score_units=len(scores),
                                      path=str(path.relative_to(ROOT))))
            if set(candidates) != set(SEEDS):
                incomplete.append(dict(track=track, board=board, dataset=dataset,
                                       model=model, present_seeds=sorted(candidates)))
                continue
            if len({x[0] for x in candidates.values()}) != 1:
                raise ValueError(f"Seeds disagree on the candidate: {root}")
            groups[track, board, dataset][model] = {
                seed: candidates[seed][1] for seed in SEEDS
            }
    return groups, inventory, incomplete


def matches(left, right):
    return (left[3:] == right[3:] and all(math.isclose(left[i], right[i],
            rel_tol=1e-9, abs_tol=1e-12) for i in (1, 2)))


def macro(scores, units, field):
    stages = defaultdict(list)
    for unit in units:
        row = scores[unit]
        stages[row[5]].append(row[field])
    return statistics.mean(statistics.mean(v) for v in stages.values())


def common_units(scores):
    units = sorted(set.intersection(*(set(x) for x in scores)))
    if not units:
        raise ValueError("No shared test units")
    for unit in units:
        if not all(matches(scores[0][unit], x[unit]) for x in scores[1:]):
            raise ValueError(f"Test/query/scope or baseline mismatch on {unit}")
    return units


def gains(trials, units, baseline):
    if baseline <= 0:
        raise ValueError("Nonpositive baseline")
    return [100 * (1 - macro(trials[seed], units, 0) / baseline) for seed in SEEDS]


def direction(interval, threshold):
    lo, hi = interval
    return 1 if lo > threshold else -1 if hi < -threshold else 0


def endpoint(track, dataset):
    if track != "C":
        return ENDPOINTS[track]
    return "interpolation" if dataset == "D027" else "future_prediction"


def analyze(groups):
    model_rows, pair_rows = [], []
    for (track, board, dataset), models in sorted(groups.items()):
        for model, trials in sorted(models.items()):
            units = common_units(list(trials.values()))
            ref = trials[SEEDS[0]]
            orig = gains(trials, units, macro(ref, units, 1))
            opt = gains(trials, units, macro(ref, units, 2))
            model_rows.append(dict(track=track, board=board, dataset=dataset,
                                   endpoint=endpoint(track, dataset), model=model,
                                   units=len(units), seed_gain_original_pp=orig,
                                   seed_gain_optimized_pp=opt))
        for a, b in itertools.combinations(sorted(models), 2):
            try:
                units = common_units([*models[a].values(), *models[b].values()])
                ref = models[a][SEEDS[0]]
                den = macro(ref, units, 2)
                x, y = (gains(models[m], units, den) for m in (a, b))
            except ValueError as exc:
                pair_rows.append(dict(track=track, board=board, dataset=dataset,
                                      model_a=a, model_b=b, excluded=str(exc)))
                continue
            interval = [min(x) - max(y), max(x) - min(y)]
            pair_rows.append(dict(track=track, board=board, dataset=dataset,
                                  endpoint=endpoint(track, dataset), model_a=a, model_b=b,
                                  shared_units=len(units), shared_unit_ids=units,
                                  minimum_unit_coverage=len(units) / max(len(z) for m in
                                      (a, b) for z in models[m].values()),
                                  gap_pp=statistics.mean(x)-statistics.mean(y),
                                  across_seed_gap_pp=interval,
                                  model_a_gain_pp=x, model_b_gain_pp=y))
    return model_rows, pair_rows


def compare_datasets(pairs, threshold):
    grouped = defaultdict(list)
    for r in pairs:
        if "excluded" not in r:
            grouped[tuple(r[k] for k in ("track", "board", "model_a", "model_b"))].append(r)
    counts = defaultdict(int)
    reversals = []
    for rows in grouped.values():
        for a, b in itertools.combinations(rows, 2):
            x, y = (direction(r["across_seed_gap_pp"], threshold) for r in (a, b))
            label = "reversal" if x*y == -1 else "consistent" if x*y == 1 else "unresolved"
            counts[label] += 1
            if label == "reversal":
                reversals.append(dict(track=a["track"], board=a["board"], model_a=a["model_a"],
                                      model_b=a["model_b"], dataset_a=a["dataset"],
                                      dataset_b=b["dataset"], gap_a_pp=a["gap_pp"],
                                      gap_b_pp=b["gap_pp"], range_a_pp=a["across_seed_gap_pp"],
                                      range_b_pp=b["across_seed_gap_pp"],
                                      shared_units_a=a["shared_units"], shared_units_b=b["shared_units"]))
    return dict(counts), reversals


if __name__ == "__main__":
    groups, inventory, incomplete = load_trials()
    models, pairs = analyze(groups)
    sensitivity = {str(t): compare_datasets(pairs, t)[0] for t in THRESHOLDS_PP}
    reversals = compare_datasets(pairs, 1.)[1]
    print(json.dumps(dict(status="PROVISIONAL_NOT_FINAL_FAIRNESS_ACCEPTANCE",
                          statistic="Reference-normalized macro MSE; donor equal within stage, "
                                    "stage equal across stages. Seed ranges are descriptive.",
                          seed_order=SEEDS, inventory=inventory, incomplete_groups=incomplete,
                          model_dataset_gains=models, within_dataset_pairwise=pairs,
                          cross_dataset_sensitivity=sensitivity, reversals_at_1pp=reversals),
                     allow_nan=False, ensure_ascii=True))
