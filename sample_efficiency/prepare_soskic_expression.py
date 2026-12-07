"""Materialize the preselected Soskic donors from the official count matrix."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import mmread
from scipy.sparse import csr_matrix, save_npz
from threadpoolctl import threadpool_limits

from prepare_d065 import digest

EXPECTED_SHAPE = (713403, 23537)
EXPECTED_NNZ = 1466970838
EXPECTED_MD5 = "874a536d5a12a375dff97a6520101d9b"
RECIPES = ("paired_16h", "activation_trajectory")


def load_selections(root, genes, metadata):
    manifest = json.loads((root / "soskic_metadata_manifest.json").read_text(encoding="utf-8"))
    if digest(metadata) != manifest["public_metadata_sha256"]:
        raise ValueError("Cell metadata differs from the input used for the donor split")
    with gzip.open(genes, "rt", encoding="utf-8", newline="") as stream:
        gene_ids = np.array([r["gene_ids"] for r in csv.DictReader(stream)])
    selections = {}
    for name in RECIPES:
        plan = manifest[name]
        path = root / plan["cell_selection_file"]
        if digest(path) != plan["cell_selection_sha256"]:
            raise ValueError(f"Cell selection hash differs for {name}")
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            selections[name] = list(csv.DictReader(stream))
    return manifest, gene_ids, selections


def prepare(counts, genes, metadata, selection_root, output):
    manifest, gene_ids, selections = load_selections(selection_root, genes, metadata)
    with counts.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != EXPECTED_MD5:
            raise ValueError("Count matrix checksum does not match the public object")
    if len(gene_ids) != EXPECTED_SHAPE[1] or len(set(gene_ids)) != len(gene_ids):
        raise ValueError("Invalid gene ID indexing")
    selected_rows = {name: np.array([int(row["matrix_row_1based"]) - 1 for row in selections[name]])
                     for name in RECIPES}
    union = np.unique(np.concatenate(list(selected_rows.values())))
    if union.min() < 0 or union.max() >= EXPECTED_SHAPE[0]:
        raise ValueError("Selected cell ID falls outside the public matrix")
    print(f"Reading official count matrix for {len(union)} distinct preselected cells", flush=True)
    with gzip.open(counts, "rb") as stream, threadpool_limits(limits=4):
        coo = mmread(stream)
    if coo.shape != EXPECTED_SHAPE or coo.nnz != EXPECTED_NNZ:
        raise ValueError("Public count matrix dimensions or stored entry count differ")
    inverse = np.full(EXPECTED_SHAPE[0], -1, dtype=np.int32)
    inverse[union] = np.arange(len(union), dtype=np.int32)
    keep = inverse[coo.row] >= 0
    values = coo.data[keep]
    if (not np.isfinite(values).all() or (values < 0).any() or
            (values != np.floor(values)).any() or values.max() > np.iinfo(np.int32).max):
        raise ValueError("Selected entries contain invalid RNA counts")
    matrix = csr_matrix((values.astype(np.int32), (inverse[coo.row[keep]], coo.col[keep])),
                        shape=(len(union), len(gene_ids)))
    if np.any(matrix.sum(axis=1).A.ravel() <= 0):
        raise ValueError("A selected cell has zero counts")
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "gene_ids.npy", gene_ids, allow_pickle=False)
    for name in RECIPES:
        index = np.searchsorted(union, selected_rows[name])
        subset = matrix[index]
        target = output / f"{name}_counts.npz"
        save_npz(target, subset, compressed=True)
        manifest[name]["counts"] = {"file": target.name, "shape": list(subset.shape),
                                    "sha256": digest(target)}
        print(f"{name}: {subset.shape[0]} cells", flush=True)
    manifest.update(count_matrix_state="selected_counts_verified", public_counts_md5=EXPECTED_MD5,
                    gene_metadata_sha256=digest(genes))
    (output / "expression_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("--counts", "--genes", "--metadata", "--selection-root", "--out"):
        parser.add_argument(flag, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.counts, args.genes, args.metadata, args.selection_root, args.out)
