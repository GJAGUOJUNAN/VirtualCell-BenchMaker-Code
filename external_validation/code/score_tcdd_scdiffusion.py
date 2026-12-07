"""Use the existing three baseline strategies, selected within each fold's validation mice."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "runs/TCDD2022_scDiffusion_v1"
NAMES = ("no_change", "known_training_condition_mean", "query_anchored_response_transfer")


def read(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def main():
    status_path = ROOT / "tcdd_scdiffusion_run_status.json"
    status = json.loads(status_path.read_text())
    assert status["status"] == "PREDICTIONS_COMPLETE" and len(status["completed"]) == 9
    output = ROOT / "results/tcdd_scdiffusion"
    output.mkdir(parents=True, exist_ok=True)
    panels = json.loads((ROOT / "sources/TCDD2022_panel_ready.json").read_text())["folds"]
    choices, data = [], []
    # Complete all baseline choices before opening any test target matrix.
    for panel in panels:
        train, val = (read(panel["roles"][role]["path"]) for role in ("train", "val"))
        ctrl = train["x"][train["label"] == "control"].mean(0, dtype=np.float64)
        targets = {label: train["x"][train["label"] == label].mean(0, dtype=np.float64)
                   for label in sorted(set(train["label"]) - {"control"})}
        source = val["x"][val["label"] == "control"]

        def means(label):
            target = targets[label]
            return [source.mean(0, dtype=np.float64), target,
                    np.maximum(0, source.astype(np.float64)+target-ctrl).mean(0)]

        errors = [[float(np.mean((estimate-val["x"][val["label"] == label].mean(0, dtype=np.float64))**2))
                   for estimate in means(label)] for label in targets]
        values = np.mean(errors, axis=0)
        selected = int(np.argmin(values))
        choices.append(dict(fold=panel["fold"], candidates=NAMES, validation_mse=values.tolist(),
                            selected=selected, test_used=False, selection_scope="This fold's validation animals only; no selection pooled across folds"))
        data.append((panel, train, ctrl, targets, selected))
    (output / "baseline_selection.json").write_text(json.dumps(choices, indent=2))
    rows = []
    for panel, train, ctrl, targets, selected in data:
        truth = read(panel["roles"]["test"]["path"])
        query = read(panel["roles"]["query"]["path"])
        for seed in status["seeds"]:
            paths = list((WORK / "runs/budget" / (panel["dataset"] + "_scDiffusion")).glob(f"repeat_c*_s{seed}/predictions.npz"))
            assert len(paths) == 1
            prediction = read(paths[0])
            assert np.array_equal(prediction["genes"], train["genes"])
            for label in targets:
                index, = np.flatnonzero(prediction["labels"] == label)
                mask = truth["label"] == label
                mouse, = set(truth["group"][mask])
                baseline = [query["x"].mean(0, dtype=np.float64), targets[label],
                            np.maximum(0, query["x"].astype(np.float64)+targets[label]-ctrl).mean(0)][selected]
                y = truth["x"][mask].mean(0, dtype=np.float64)
                mm = float(np.mean((prediction["pred"][index].mean(0, dtype=np.float64)-y)**2))
                bm = float(np.mean((baseline-y)**2))
                assert np.isfinite(mm) and bm > 0
                rows.append(dict(model="scDiffusion", fold=panel["fold"], seed=seed, mouse=mouse, condition=label,
                                 model_mse=mm, baseline_mse=bm, gain_pct=100*(1-mm/bm)))
    with (output / "mouse_scores.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    seed_rows = []
    for seed in status["seeds"]:
        selected = [row for row in rows if row["seed"] == seed]
        assert len(selected) == len({row["mouse"] for row in selected}) == 15
        gain = 100*(1-np.mean([row["model_mse"] for row in selected])/np.mean([row["baseline_mse"] for row in selected]))
        seed_rows.append(dict(seed=seed, gain_pct=float(gain), treated_animals=15))
    result = dict(study="TCDD2022", model="scDiffusion", native_fits=9, independent_mice=18,
                  treated_test_mice=15, shared_vehicle_mice=3, seeds=seed_rows,
                  decision="PASS" if all(row["gain_pct"] > 1 for row in seed_rows) else "FAIL",
                  scope="One external original study, known-dose prediction in held-out mice; no paired same-animal treatment, independent-fold or universal validity claim")
    (output / "summary.json").write_text(json.dumps(result, indent=2))
    status.update(status="SCORED", test_scores_opened=True)
    status_path.write_text(json.dumps(status, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
