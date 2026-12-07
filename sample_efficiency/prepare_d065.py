"""Prepare isolated, donor- and experiment-disjoint learning curves from Cuomo et al."""
import argparse
import csv
import hashlib
import io
import json
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SIZES = (6, 10, 20)
DRAW_SEEDS = (40103, 40111, 40123, 40127, 40129)
MODEL_SEEDS = (11017, 22039, 33071)
MODELS = ("MIOFlow", "PROFET", "TIGON", "scChronos", "scNODE")
CELLS = 16


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def metadata(path):
    with path.open(encoding="utf-8") as handle:
        fields = handle.readline().rstrip("\r\n").split("\t")
        return [dict(zip(fields, line.rstrip("\r\n").split("\t")[1:])) for line in handle]


def donor_split(rows):
    groups = defaultdict(set)
    indices = defaultdict(list)
    for i, row in enumerate(rows):
        if row["day"] not in {"day0", "day1", "day2", "day3"} or row["used_in_expt"] != "TRUE":
            continue
        donor, exp = row["donor"], row["experiment"]
        if donor in {"", "NA"} or exp in {"", "NA"}:
            continue
        groups[donor].add(exp)
        indices[donor, int(row["day"][-1])].append(i)
    tests = {"expt_44", "expt_45"}
    validation = {"expt_43"}
    splits = {"train": [], "val": [], "test": []}
    for donor, experiments in sorted(groups.items()):
        if min(len(indices[donor, day]) for day in range(4)) < CELLS:
            continue
        role = "test" if experiments & tests else "val" if experiments & validation else "train"
        if role != "train" and not experiments <= (tests if role == "test" else validation):
            raise ValueError(f"Cross-split experiment membership for {donor}")
        splits[role].append(donor)
    assert [len(splits[role]) for role in ("train", "val", "test")] == [51, 6, 12]
    for left, right in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert set(splits[left]).isdisjoint(splits[right])
        assert set().union(*(groups[d] for d in splits[left])).isdisjoint(
            set().union(*(groups[d] for d in splits[right])))
    return splits, groups, indices


def subset_order(donors, experiments, seed):
    # Ordered experiment blocks balance small cohorts while preserving exact batch labels.
    ranked = sorted(donors, key=lambda donor: (min(experiments[donor]), donor))
    strata = np.array_split(ranked, 4)
    rng = np.random.default_rng(seed)
    pools = [list(rng.permutation(s)) for s in strata]
    targets = [len(s) / len(donors) for s in strata]
    taken = Counter()
    order = []
    for step in range(1, len(donors) + 1):
        group = max((i for i in range(len(pools)) if pools[i]),
                    key=lambda i: (step * targets[i] - taken[i], -i))
        order.append(str(pools[group].pop()))
        taken[group] += 1
    return order


def extract(count_zip, rows, selected):
    ids = [row["cell_name"] for row in rows]
    values, features = [], []
    with zipfile.ZipFile(count_zip) as archive, archive.open("raw_counts.csv") as handle:
        if next(csv.reader([handle.readline().decode()]))[1:] != ids:
            raise ValueError("Count columns do not match author metadata")
        for line in handle:
            name, counts = line.split(b",", 1)
            gene = name.strip(b'"').decode()
            if gene.startswith(("ERCC-", "MT-")):
                continue
            fields = counts.rstrip().split(b",")
            assert len(fields) == len(ids)
            values.append(np.array([fields[i] for i in selected], dtype=np.float32))
            features.append(gene)
    expression = np.stack(values, axis=1)
    depth = expression.sum(axis=1, dtype=np.float64)
    assert np.isfinite(expression).all() and expression.min() >= 0 and depth.min() > 0
    return np.log1p(expression * (10000 / depth[:, None])).astype(np.float32), np.asarray(features)


def prepare(args):
    rows = metadata(args.metadata)
    splits, groups, indices = donor_split(rows)
    if args.split_only:
        print(json.dumps({"train": 51, "validation": 6, "test": 12, "donor_overlap": 0,
                          "experiment_overlap": 0, "schedules": len(DRAW_SEEDS) * len(SIZES)}))
        return
    args.out.mkdir(parents=True, exist_ok=False)
    cell_rng = np.random.default_rng(88411)
    spec = {"train": ("train", (0, 1)), "val": ("val", (2,)), "validation_query": ("val", (0,)),
            "test": ("test", (3,)), "query": ("test", (0,))}
    samples = {}
    for name, (split, days) in spec.items():
        samples[name] = sorted(int(i) for d in splits[split] for day in days
                               for i in cell_rng.choice(indices[d, day], CELLS, replace=False))
    chosen = sorted(set().union(*map(set, samples.values())))
    assert len(chosen) == sum(map(len, samples.values()))
    expression, genes = extract(args.counts, rows, chosen)
    reverse = {idx: i for i, idx in enumerate(chosen)}
    # Keep the response-variable panel fixed across all sizes. Only calibration day 0
    # contributes to feature selection, not test or the larger training subsets.
    calibration_x = expression[[reverse[i] for i in samples["validation_query"]]]
    feature_idx = np.sort(np.argsort(-calibration_x.var(axis=0), kind="stable")[:256])
    expression = expression[:, feature_idx]
    genes = genes[feature_idx]

    def write_panel(path, selected):
        np.savez_compressed(
            path, x=expression[[reverse[i] for i in selected]],
            genes=genes, label=np.asarray([int(rows[i]["day"][-1]) for i in selected]),
            group=np.asarray([rows[i]["donor"] for i in selected]),
            cell_id=np.asarray([rows[i]["cell_name"] for i in selected]),
            experiment=np.asarray([rows[i]["experiment"] for i in selected]),
        )
        return {"path": str(path.resolve()), "sha256": digest(path)}

    common = args.out / "fixed"
    common.mkdir()
    shared = {role: write_panel(common / f"{role}.npz", ids)
              for role, ids in samples.items() if role != "train"}
    shared["test"]["labels"] = [3]
    schedules = [(f"draw{draw:02d}_n{n}", n, seed, subset_order(splits["train"], groups, seed)[:n])
                 for draw, seed in enumerate(DRAW_SEEDS, 1) for n in SIZES]
    manifest = {"source": "Zenodo 3625024", "original_dataset": "D065",
                "metadata_sha256": digest(args.metadata), "counts_sha256": digest(args.counts),
                "n_genes": len(genes), "genes_selected_on": "fixed validation query day0",
                "cohorts": {role: {"donors": len(ds), "experiments": sorted(set().union(*(groups[d] for d in ds)))}
                            for role, ds in splits.items()},
                "cells_per_donor_per_day": CELLS, "fixed": shared, "configurations": []}
    for name, n, seed, donor_ids in schedules:
        panel = args.out / name
        panel.mkdir()
        picked = set(donor_ids)
        train = [i for i in samples["train"] if rows[i]["donor"] in picked]
        assert len(train) == n * CELLS * 2
        roles = dict(shared, train=write_panel(panel / "train.npz", train))
        entry = {"id": name, "training_donors": n, "additional_calibration_donors": 6,
                 "subset_seed": seed, "roles": roles, "model_seeds": MODEL_SEEDS, "models": MODELS}
        manifest["configurations"].append(entry)
        print(name, len(train), flush=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--counts", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--split-only", action="store_true")
    prepare(parser.parse_args())
