"""Verify the frozen scores and export existing mean expression profiles."""

from collections import Counter
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FAIR = Path("/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison")
os.chdir(FAIR)
sys.path.insert(0, str(FAIR / "code"))
from resource_lease import acquire_cpu_block

lease, lease_file = acquire_cpu_block(8)
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
import h5py
import numpy as np

sys.path.insert(0, str(ROOT / "scripts"))
from trial_records import common_units, load_trials


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_column(group, key):
    value = group[key]
    if isinstance(value, h5py.Group):
        codes = value["codes"][:]
        result = value["categories"].asstr()[:][np.maximum(codes, 0)]
        result[codes < 0] = ""
        return result
    return value.asstr()[:]


def main():
    protocol = json.loads((ROOT / "protocol.json").read_text())
    with gzip.open(ROOT / "sources/score_snapshot.json.gz", "rt") as handle:
        snapshot = json.load(handle)
    frozen = {(track, board, dataset): models
              for track, board, dataset, models in snapshot["groups"] if track in ("A", "B")}
    groups, inventory, incomplete = load_trials()
    panels = {row["dataset"]: row for row in json.loads((FAIR / "sources/Panel_Inventory.json").read_text())}
    output = ROOT / "profiles"
    output.mkdir(exist_ok=True)
    manifest = dict(protocol_sha256=sha256(ROOT / "protocol.json"),
                    frozen_score_sha256=sha256(ROOT / "sources/score_snapshot.json.gz"),
                    cpu_resource_lease=lease, panels=[], predictions=[])
    prior_manifest = output / "manifest.json"
    if prior_manifest.exists():
        previous = json.loads(prior_manifest.read_text())
        manifest["previous_protocol_sha256"] = previous["protocol_sha256"]
        manifest["panels"] = previous["panels"]
        manifest["predictions"] = previous["predictions"]
    completed = {(row["dataset"], row["board"]) for row in manifest["panels"]}
    for key, expected in sorted(frozen.items()):
        track, board, dataset = key
        models = groups[key]
        if set(models) != set(expected):
            raise ValueError(f"Frozen model roster changed for {key}")
        for model, seeds in models.items():
            for seed, scores in seeds.items():
                actual = sorted(tuple(row) for row in scores.values())
                previous = sorted(tuple(row) for row in expected[model][str(seed)].values())
                if actual != previous:
                    raise ValueError(f"Frozen score values changed for {key} {model} {seed}")
        if (dataset, board) in completed:
            continue
        units = common_units([scores for seeds in models.values() for scores in seeds.values()])
        panel = panels[dataset]
        with np.load(panel["roles"]["test"]["path"], allow_pickle=False) as data:
            genes = data["genes"].astype(str)
            x, labels = data["x"], data["label"].astype(str)
            truth = np.asarray([x[labels == unit].mean(axis=0, dtype=np.float64) for unit in units])
        with np.load(panel["roles"]["query"]["path"], allow_pickle=False) as data:
            if not np.array_equal(genes, data["genes"]):
                raise ValueError("Control gene mismatch")
            control = data["x"].mean(axis=0, dtype=np.float64)
        with np.load(panel["roles"]["train"]["path"], allow_pickle=False) as data:
            controls = data["x"][data["label"].astype(str) == "control"]
            if len(controls) < 2:
                raise ValueError("Insufficient training control cells for scaling")
            scale = np.maximum(controls.std(axis=0, ddof=1, dtype=np.float64), 0.1)
        symbols = genes.copy()
        mapping_source = "original gene symbols"
        if dataset == "D045":
            source = Path(panel["manifest"]["source"])
            with h5py.File(source) as data:
                ids = read_column(data["var"], "gene_id")
                names = read_column(data["var"], "gene_name")
            counts = Counter(names)
            mapping = {identifier: name for identifier, name in zip(ids, names)
                       if name and counts[name] == 1}
            symbols = np.asarray([mapping.get(gene, "") for gene in genes])
            mapping_source = str(source) + " var/gene_id and var/gene_name"
        if dataset == "D007":
            source = Path(panel["manifest"]["source"]).parent / "GSE206741_gene_metadata.tsv.gz"
            with gzip.open(source, "rt") as handle:
                gene_rows = list(csv.DictReader(handle, delimiter="\t"))
            counts = Counter(item["gene_short_name"] for item in gene_rows)
            mapping = {item["id"]: item["gene_short_name"] for item in gene_rows
                       if item["gene_short_name"] and counts[item["gene_short_name"]] == 1}
            symbols = np.asarray([mapping.get(gene, "") for gene in genes])
            mapping_source = str(source)
        if dataset == "D015":
            symbols = np.asarray([""] * len(genes))
            mapping_source = "Mouse experiment with uppercase processed identifiers. Source-backed human orthologue mapping unavailable in the frozen panel"
        indexes = json.loads((FAIR / "baselines" / dataset / "prediction_index.json").read_text())
        index = {row["unit"]: row["array_index"] for row in indexes}
        with np.load(FAIR / "baselines" / dataset / "predictions.npz", allow_pickle=False) as data:
            baseline = np.asarray([data[f"optimized_{index[unit]}"].mean(axis=0, dtype=np.float64)
                                   for unit in units])
        path = output / f"{dataset}_{board}_reference.npz"
        np.savez_compressed(path, genes=genes, symbols=symbols, units=np.asarray(units),
                            truth=truth, control=control, baseline=baseline, scale=scale)
        manifest["panels"].append(dict(dataset=dataset, board=board, conditions=len(units),
                                       models=sorted(models), mapping_source=mapping_source,
                                       file=path.name, sha256=sha256(path)))
        records = [row for row in inventory if row["track"] == track
                   and row["dataset"] == dataset and row["board"] == board]
        for row in records:
            run = FAIR / row["path"]
            acceptance = json.loads((run / "score_acceptance.json").read_text())
            prediction_path = run / "predictions.npz"
            prediction_hash = sha256(prediction_path)
            if acceptance.get("prediction_sha256") != prediction_hash:
                raise ValueError(f"Prediction hash mismatch at {run}")
            if acceptance.get("scores_sha256") != sha256(run / "scores.csv"):
                raise ValueError(f"Score hash mismatch at {run}")
            with np.load(prediction_path, allow_pickle=False) as data:
                if not np.array_equal(genes, data["genes"]):
                    raise ValueError("Prediction gene mismatch")
                predicted_labels = data["labels"].astype(str)
                if len(set(predicted_labels)) != len(predicted_labels):
                    raise ValueError("Duplicate prediction labels")
                lookup = {label: i for i, label in enumerate(predicted_labels)}
                predictions = data["pred"]
                means = np.asarray([predictions[lookup[unit]].mean(axis=0, dtype=np.float64)
                                    for unit in units])
            recorded = models[row["model"]][row["seed"]]
            for values, field in ((means, 0), (np.broadcast_to(control, truth.shape), 1), (baseline, 2)):
                errors = np.mean((values - truth) ** 2, axis=1)
                expected_errors = np.asarray([recorded[unit][field] for unit in units])
                if not np.allclose(errors, expected_errors, rtol=1e-5, atol=1e-9):
                    raise ValueError(f"Frozen MSE cannot be reproduced at {run}")
            path = output / f"{dataset}_{board}_{row['model']}_{row['seed']}.npz"
            np.savez_compressed(path, means=means)
            manifest["predictions"].append(dict(dataset=dataset, board=board, model=row["model"],
                                                seed=row["seed"], file=path.name, sha256=sha256(path),
                                                source_prediction_sha256=prediction_hash))
            print("Verified and exported", path.name, flush=True)
        (output / "manifest.partial.json").write_text(json.dumps(manifest, indent=2))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Complete", len(manifest["predictions"]), "frozen prediction repeats", flush=True)


if __name__ == "__main__":
    main()
