"""Select paired metadata for the public Soskic 2022 donor panels."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from io import TextIOWrapper
from pathlib import Path

import numpy as np

from prepare_d065 import DRAW_SEEDS, SIZES, digest, subset_order

SOURCE = "https://www.nature.com/articles/s41588-022-01066-3"
CELL_TYPES = ("CD4_Naive", "CD4_Memory")
PAIRED = (("uns", "16h"), ("stim", "16h"))
TRAJECTORY = (*PAIRED, ("stim", "40h"), ("stim", "5d"))
CELLS_PER_ARM = 64


def load_metadata(path):
    cells = defaultdict(list)
    cultures = defaultdict(set)
    sample_cultures = defaultdict(set)
    fields = ("index", "Donor", "Cell_type", "Cell_state", "Time_point",
              "Cell_culture_batch", "Sample_id", "Sample_description")
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row_id, row in enumerate(csv.DictReader(stream), 1):
            donor = row["Donor"]
            if row["Deconvolution_status"] != "assigned" or row["cellranger_status"] != "Passed":
                continue
            if not donor or not row["Cell_culture_batch"] or not row["Sample_id"]:
                raise ValueError(f"Missing donor, culture or sequencing sample at row {row_id}")
            culture = row["Cell_culture_batch"]
            key = (donor, row["Cell_type"], row["Cell_state"], row["Time_point"])
            cells[key].append((row_id, *(row[name] for name in fields)))
            cultures[donor].add(culture)
            sample_cultures[row["Sample_id"]].add(culture)
    if any(len(group) != 1 for group in (*cultures.values(), *sample_cultures.values())):
        raise ValueError("Culture batches do not independently partition donors and libraries")
    return cells, {donor: next(iter(batch)) for donor, batch in cultures.items()}, fields


def split_donors(eligible, donor_culture, seed):
    batches = sorted({donor_culture[d] for d in eligible})
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        order = rng.permutation(batches)
        groups = {"calibration": order[:2], "test": order[2:5], "fit_pool": order[5:]}
        roles = {role: sorted(d for d in eligible if donor_culture[d] in group)
                 for role, group in groups.items()}
        if len(roles["calibration"]) >= 6 and len(roles["test"]) >= 12 and len(roles["fit_pool"]) > 50:
            return roles, {role: sorted(group.tolist()) for role, group in groups.items()}
    raise ValueError("No disjoint culture split meets calibration, test and fit requirements")


def make_recipe(cells, donor_culture, fields, conditions, name, output):
    arms = [(t, s, h) for t in CELL_TYPES for s, h in conditions]
    eligible = sorted(d for d in donor_culture if
                      all(len(cells.get((d, *arm), [])) >= CELLS_PER_ARM for arm in arms))
    roles, batches = split_donors(eligible, donor_culture, seed=28027)
    fit = roles["fit_pool"]
    donor_groups = {d: {donor_culture[d]} for d in fit}
    draws = []
    for seed in DRAW_SEEDS:
        order = subset_order(fit, donor_groups, seed)
        draws.append({"seed": seed, "donors_by_training_size": {str(n): order[:n] for n in SIZES}})
    rng = np.random.default_rng(28109)
    role_rows = defaultdict(list)
    for role, donors in roles.items():
        for donor in donors:
            for arm in arms:
                population = cells[(donor, *arm)]
                selected = rng.choice(len(population), CELLS_PER_ARM, replace=False)
                role_rows[role].extend(population[i] for i in selected)
    selection = output / f"{name}_cells.csv.gz"
    with selection.open("wb") as handle, gzip.GzipFile(filename="", fileobj=handle, mode="wb", mtime=0) as binary:
        with TextIOWrapper(binary, encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("role", "matrix_row_1based", *fields))
            for role, rows in role_rows.items():
                writer.writerows((role, *r) for r in sorted(rows))
    return {"eligible_donors": len(eligible), "donors": roles, "culture_batches": batches,
            "n_cells": {role: len(rows) for role, rows in role_rows.items()},
            "draws": draws, "cell_selection_file": selection.name, "cell_selection_sha256": digest(selection)}


def prepare(metadata, out):
    out.mkdir(parents=True, exist_ok=True)
    cells, cultures, fields = load_metadata(metadata)
    manifest = {
        "source": SOURCE,
        "public_metadata_sha256": digest(metadata),
        "source_public_donors": len(cultures),
        "cells_per_donor_per_cell_type_per_condition": CELLS_PER_ARM,
        "count_matrix_state": "not_yet_validated",
        "paired_16h": make_recipe(cells, cultures, fields, PAIRED, "paired_16h", out),
        "activation_trajectory": make_recipe(cells, cultures, fields, TRAJECTORY, "activation_trajectory", out),
    }
    (out / "soskic_metadata_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for name in ("paired_16h", "activation_trajectory"):
        recipe = manifest[name]
        print(name, recipe["eligible_donors"], {k: len(v) for k, v in recipe["donors"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.metadata, args.out)
