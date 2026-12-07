"""Build the locked mouse-held-out panels from the unchanged author log-normalized matrix."""
import gc
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.io import mmread
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started = time.time()
    raw = ROOT / "raw/GSE184506"
    matrix_path = raw / "GSE184506_log_norm.mtx.gz"
    assert matrix_path.stat().st_size == 883218471
    receipt_path = ROOT / "sources/GSE184506_workstation_acquisition_receipt.json"
    if receipt_path.exists():
        source_receipt = json.loads(receipt_path.read_text())
        assert sha(matrix_path) == source_receipt["sha256"] and source_receipt["gzip_crc_verified"]
    else:
        with gzip.open(matrix_path, "rb") as handle:
            while handle.read(8 * 1024 * 1024):
                pass
        source_receipt = dict(path=str(matrix_path), bytes=matrix_path.stat().st_size, sha256=sha(matrix_path),
                              gzip_crc_verified=True, original_declared_checksum_verified=False)
    with gzip.open(raw / "GSE184506_log_norm.genes.tsv.gz", "rt") as handle:
        genes = np.array([line.strip() for line in handle], dtype=str)
    with gzip.open(raw / "GSE184506_log_norm.barcodes.tsv.gz", "rt") as handle:
        barcodes = np.array([line.strip() for line in handle], dtype=str)
    selection_path = ROOT / "protocol/TCDD2022_selected_cells.json"
    selected = json.loads(selection_path.read_text())
    cohort = json.loads((ROOT / "protocol/TCDD2022_cohort.json").read_text())
    assert len(selected) == 2304 and cohort["selected_mice"] == 18
    barcode_index = {name: index for index, name in enumerate(barcodes)}
    positions = np.array([barcode_index[row["barcode"]] for row in selected])
    assert len(set(positions)) == len(selected)
    available_kib = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:"))
    if available_kib < 16 * 1024 * 1024:
        raise RuntimeError("Less than16GiB available; defer the full original sparse-matrix import")
    with threadpool_limits(limits=8):
        full = mmread(matrix_path).tocsc()
    assert full.shape == (len(genes), len(barcodes)) == (22213, 131613)
    values = full[:, positions].T.tocsr().astype(np.float32)
    del full
    gc.collect()
    assert np.isfinite(values.data).all() and values.data.min(initial=0) >= 0
    mice = np.array([row["mouse"] for row in selected])
    dose = np.array([row["dose"] for row in selected], dtype=float)
    labels = np.array(["control" if amount == 0 else f"TCDD_{amount:g}" for amount in dose])
    pools = np.array([cohort["physical_mouse_map"][mouse]["library_batch"] for mouse in mice])
    unique, counts = np.unique(genes, return_counts=True)
    duplicates = set(unique[counts > 1])
    eligible = np.array([not gene.upper().startswith(("MT-", "ERCC-")) and gene not in duplicates for gene in genes])
    panels = []
    for fold in cohort["folds"]:
        target = ROOT / "panels/TCDD2022" / f"fold{fold['fold']}"
        if (target / "manifest.json").exists():
            raise RuntimeError("Panel already exists; do not overwrite a locked fold")
        target.mkdir(parents=True, exist_ok=True)
        train_mask = np.isin(mice, fold["roles"]["train"])
        train = values[train_mask].astype(np.float64)
        variance = np.asarray(train.power(2).mean(0) - np.square(train.mean(0))).ravel()
        candidate = np.flatnonzero(eligible & np.isfinite(variance) & (variance > 0))
        columns = np.sort(candidate[np.argsort(-variance[candidate], kind="stable")[:256]])
        assert len(columns) == 256
        x = values[:, columns].toarray()
        masks = {role: np.isin(mice, fold["roles"][role]) for role in ("train", "val", "test")}
        masks["validation_query"] = masks["val"] & (dose == 0)
        masks["query"] = masks["test"] & (dose == 0)
        roles = {}
        for name, keep in masks.items():
            # A held-out vehicle is a query reference, not a treated test outcome.
            if name == "test":
                keep = keep & (dose > 0)
            path = target / (name + ".npz")
            np.savez_compressed(path, x=x[keep], label=labels[keep], group=mice[keep], batch=pools[keep],
                                genes=genes[columns], cell_id=barcodes[positions[keep]], dose=dose[keep])
            roles[name] = dict(path=str(path.resolve()), sha256=sha(path), cells=int(keep.sum()),
                               labels=sorted(set(labels[keep])), mice=sorted(set(mice[keep]), key=int))
        dataset = f"EVC_TCDD2022_F{fold['fold']}"
        manifest = dict(dataset=dataset, source_study="TCDD2022", fold=fold["fold"], roles=roles,
                        task="Known-dose response in held-out mice; different vehicle and treated animals",
                        feature_selection="Top256 training-fold variance genes, no test/validation feature fitting",
                        normalization="Unchanged original author log_norm values", selection_sha256=sha(selection_path),
                        source_receipt=source_receipt, true_doses_mg_per_kg=sorted(cohort["dose_groups"], key=float),
                        all_fold_roles=fold["roles"], shared_vehicle_reference=True)
        (target / "manifest.json").write_text(json.dumps(manifest, indent=2))
        panels.append(manifest)
    result = dict(status="PANELS_READY", folds=panels, preparation_seconds=time.time()-started,
                  independent_animals=18, treated_test_animals_across_folds=15, vehicle_test_references=3,
                  folds_independent=False, genes_per_fold=256)
    (ROOT / "sources/TCDD2022_panel_ready.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "folds"}), flush=True)


if __name__ == "__main__":
    main()
