"""Select the fixed simple-baseline portfolio using validation donors only."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "protocol.json").read_text())


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def mean_for(data, unit, label):
    mask = (data["unit"] == unit) & (data["label"] == label)
    if not mask.any():
        raise ValueError(f"Missing paired cells for {unit} {label}")
    return data["x"][mask].mean(axis=0, dtype=np.float64)


def main():
    for fold in PROTOCOL["folds"]:
        panel = ROOT / "panels" / f"fold{fold['fold']}"
        out = ROOT / "baselines" / f"fold{fold['fold']}"
        out.mkdir(parents=True, exist_ok=True)
        if (out / "selection.json").exists():
            raise SystemExit("Baseline selection is immutable")
        train, validation, query = [load(panel / f"{role}.npz") for role in ("train", "val", "query")]
        paired = []
        for unit in sorted(set(train["unit"])):
            kind = str(train["celltype"][train["unit"] == unit][0])
            control = mean_for(train, unit, "control")
            treated = mean_for(train, unit, "LMQ")
            paired.append((kind, control, treated))
        kinds = sorted({row[0] for row in paired})
        treated_means = {kind: np.mean([row[2] for row in paired if row[0] == kind], axis=0)
                         for kind in kinds}
        deltas = {kind: np.mean([row[2] - row[1] for row in paired if row[0] == kind], axis=0)
                  for kind in kinds}
        features = np.asarray([row[1] for row in paired])
        response = np.asarray([row[2] - row[1] for row in paired])
        feature_mean, response_mean = features.mean(axis=0), response.mean(axis=0)
        centered = features - feature_mean
        coefficients = centered.T @ np.linalg.solve(
            centered @ centered.T + 10 * np.eye(len(centered)), response - response_mean)

        def predictions(data, units):
            result = []
            for unit in units:
                kind = str(data["celltype"][data["unit"] == unit][0])
                controls = data["x"][(data["unit"] == unit) & (data["label"] == "control")]
                mean = controls.mean(axis=0, dtype=np.float64)
                ridge_delta = (mean - feature_mean) @ coefficients + response_mean
                result.append(np.asarray([
                    mean, treated_means[kind],
                    np.maximum(0, controls + deltas[kind]).mean(axis=0, dtype=np.float64),
                    np.maximum(0, controls + ridge_delta).mean(axis=0, dtype=np.float64),
                ]))
            return np.asarray(result)

        val_units = sorted(set(validation["unit"]))
        candidates = predictions(validation, val_units)
        observed = np.asarray([mean_for(validation, unit, "LMQ") for unit in val_units])
        errors = np.mean((candidates - observed[:, None]) ** 2, axis=(0, 2))
        selected = int(np.argmin(errors))
        query_units = sorted(set(query["unit"]))
        predicted = predictions(query, query_units)
        np.savez_compressed(out / "predictions.npz", units=np.asarray(query_units),
                            all_candidates=predicted, selected=predicted[:, selected],
                            genes=train["genes"])
        selection = dict(fold=fold["fold"], selected_candidate=selected,
                         selected_name=PROTOCOL["baseline_candidates"][selected],
                         validation_mse=errors.tolist(), alpha=10,
                         test_expression_loaded=False,
                         protocol_sha256=hashlib.sha256((ROOT / "protocol.json").read_bytes()).hexdigest(),
                         input_sha256={role: hashlib.sha256((panel / f"{role}.npz").read_bytes()).hexdigest()
                                       for role in ("train", "val", "query")})
        (out / "selection.json").write_text(json.dumps(selection, indent=2))
        print("Validation-selected baseline", fold["fold"], selection["selected_name"], flush=True)


if __name__ == "__main__":
    main()
