"""Evaluate the fixed biological outcomes on verified existing predictions."""

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results"


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def average(values):
    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values)]
    return float(valid.mean()) if len(valid) else None


def correlation(first, second):
    first = first - first.mean()
    second = second - second.mean()
    norm = np.linalg.norm(first) * np.linalg.norm(second)
    return float(first @ second / norm) if norm > 0 else np.nan


def response_scores(observed, predicted, fraction):
    count = math.ceil(len(observed) * fraction)
    truth_ids = np.argsort(-np.abs(observed), kind="stable")[:count]
    truth_ids = truth_ids[observed[truth_ids] != 0]
    predicted_ids = np.argsort(-np.abs(predicted), kind="stable")[:count]
    predicted_ids = predicted_ids[predicted[predicted_ids] != 0]
    if not len(truth_ids):
        return dict(recall=np.nan, direction=np.nan, response_mse=np.nan), truth_ids, predicted_ids
    scores = dict(recall=len(set(truth_ids) & set(predicted_ids)) / len(truth_ids),
                  direction=float(np.mean(np.sign(observed[truth_ids]) == np.sign(predicted[truth_ids]))),
                  response_mse=float(np.mean((observed[truth_ids] - predicted[truth_ids]) ** 2)))
    return scores, truth_ids, predicted_ids


def main():
    OUTPUT.mkdir(exist_ok=True)
    manifest = json.loads((ROOT / "profiles/manifest.json").read_text())
    current_protocol = hashlib.sha256((ROOT / "protocol.json").read_bytes()).hexdigest()
    if manifest["protocol_sha256"] != current_protocol:
        raise ValueError("Biological protocol changed after profile export")
    pathways = {}
    for line in (ROOT / "resources/hallmark2026.1.gmt").read_text().splitlines():
        name, _, *genes = line.split("\t")
        pathways[name] = set(genes)
    if len(pathways) != 50:
        raise ValueError("Unexpected Hallmark collection")
    references, programs, coverage = {}, {}, []
    for row in manifest["panels"]:
        path = ROOT / "profiles" / row["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Reference profile checksum changed")
        with np.load(path, allow_pickle=False) as data:
            reference = dict(data)
        key = row["dataset"], row["board"]
        references[key] = reference
        symbols = reference["symbols"].tolist()
        unique = {name: index for index, name in enumerate(symbols)
                  if name and symbols.count(name) == 1}
        programs[key] = {}
        for name, genes in sorted(pathways.items()):
            matched = sorted(set(unique) & genes)
            eligible = len(matched) >= 10 and len(matched) / len(genes) >= 0.1
            coverage.append(dict(dataset=key[0], board=key[1], pathway=name,
                                 measured_genes=len(matched), full_genes=len(genes),
                                 coverage_fraction=len(matched) / len(genes), eligible=eligible,
                                 matched_symbols="|".join(matched)))
            if eligible:
                programs[key][name] = np.asarray([unique[gene] for gene in matched])
    write_csv(OUTPUT / "pathway_coverage.csv", coverage)
    details, repeats, pathway_rows = [], [], []
    for row in manifest["predictions"]:
        path = ROOT / "profiles" / row["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Prediction mean checksum changed")
        with np.load(path, allow_pickle=False) as data:
            means = data["means"]
        key = row["dataset"], row["board"]
        reference = references[key]
        observed = reference["truth"] - reference["control"]
        predicted = means - reference["control"]
        baseline = reference["baseline"] - reference["control"]
        identity = {name: row[name] for name in ("dataset", "board", "model", "seed")}
        model_overall = float(np.mean((predicted - observed) ** 2))
        base_overall = float(np.mean((baseline - observed) ** 2))
        program_metrics = []
        for name, ids in programs[key].items():
            true_score = (observed[:, ids] / reference["scale"][ids]).mean(axis=1)
            predicted_score = (predicted[:, ids] / reference["scale"][ids]).mean(axis=1)
            base_score = (baseline[:, ids] / reference["scale"][ids]).mean(axis=1)
            nonzero = true_score != 0
            metrics = dict(model_program_mse=float(np.mean((predicted_score - true_score) ** 2)),
                           baseline_program_mse=float(np.mean((base_score - true_score) ** 2)),
                           model_program_direction=average(np.sign(predicted_score[nonzero]) == np.sign(true_score[nonzero])),
                           baseline_program_direction=average(np.sign(base_score[nonzero]) == np.sign(true_score[nonzero])))
            pathway_rows.append(dict(**identity, pathway=name, genes=len(ids), **metrics))
            program_metrics.append(metrics)
        program_summary = {field: average([item[field] for item in program_metrics]) for field in (
            "model_program_mse", "baseline_program_mse", "model_program_direction", "baseline_program_direction")}
        correlations = [correlation(first, second) for first, second in zip(observed, predicted)]
        baseline_correlations = [correlation(first, second) for first, second in zip(observed, baseline)]
        for fraction in (0.05, 0.10):
            condition_rows = []
            for index, unit in enumerate(reference["units"]):
                scores, true_ids, predicted_ids = response_scores(observed[index], predicted[index], fraction)
                base, _, _ = response_scores(observed[index], baseline[index], fraction)
                item = dict(**identity, condition=str(unit), fraction=fraction, response_genes=len(true_ids),
                            **{"model_" + field: value for field, value in scores.items()},
                            **{"baseline_" + field: value for field, value in base.items()},
                            observed_response_genes="|".join(reference["genes"][true_ids]),
                            predicted_response_genes="|".join(reference["genes"][predicted_ids]))
                details.append(item)
                condition_rows.append(item)
            summary = {prefix + field: average([item[prefix + field] for item in condition_rows])
                       for prefix in ("model_", "baseline_")
                       for field in ("recall", "direction", "response_mse")}
            repeats.append(dict(**identity, fraction=fraction, conditions=len(condition_rows),
                                overall_mse_gain_pct=100 * (1 - model_overall / base_overall),
                                **summary, model_delta_pearson=average(correlations),
                                baseline_delta_pearson=average(baseline_correlations),
                                eligible_programs=len(program_metrics), **program_summary))
    write_csv(OUTPUT / "condition_response_scores.csv", details)
    write_csv(OUTPUT / "repeat_summary.csv", repeats)
    write_csv(OUTPUT / "pathway_model_scores.csv", pathway_rows)
    grouped = defaultdict(list)
    for row in repeats:
        grouped[tuple(row[name] for name in ("dataset", "board", "model", "fraction"))].append(row)
    decisions = []
    for key, rows in sorted(grouped.items()):
        if len(rows) != 3:
            raise ValueError("Expected all three computational seeds")
        record = dict(zip(("dataset", "board", "model", "fraction"), key))
        record.update(conditions=rows[0]["conditions"], eligible_programs=rows[0]["eligible_programs"],
                      overall_mse_better_all_seeds=all(row["overall_mse_gain_pct"] > 0 for row in rows),
                      overall_mse_gain_min_pct=min(row["overall_mse_gain_pct"] for row in rows),
                      overall_mse_gain_max_pct=max(row["overall_mse_gain_pct"] for row in rows))
        for field, larger in (("recall", True), ("direction", True), ("response_mse", False),
                              ("program_mse", False), ("program_direction", True)):
            valid = all(row["model_" + field] is not None and row["baseline_" + field] is not None for row in rows)
            gaps = [row["model_" + field] - row["baseline_" + field] for row in rows] if valid else []
            improved = all(gap > 0 if larger else gap < 0 for gap in gaps)
            record[field + "_decision"] = "PASS" if valid and improved else "FAIL" if valid else "UNSCORABLE"
            record[field + "_gap_min"] = min(gaps) if gaps else None
            record[field + "_gap_max"] = max(gaps) if gaps else None
        record["gene_joint_decision"] = "PASS" if all(record[field + "_decision"] == "PASS"
                                                      for field in ("recall", "direction", "response_mse")) else "FAIL"
        decisions.append(record)
    write_csv(OUTPUT / "endpoint_decisions.csv", decisions)
    primary = [row for row in decisions if row["fraction"] == 0.05]
    result = dict(protocol_sha256=current_protocol, verified_prediction_repeats=len(manifest["predictions"]),
                  dataset_board_model_comparisons=len(primary),
                  primary_gene_joint_pass=sum(row["gene_joint_decision"] == "PASS" for row in primary),
                  decisions=primary)
    (OUTPUT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "decisions"}))


if __name__ == "__main__":
    main()
