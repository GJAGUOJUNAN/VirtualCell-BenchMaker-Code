"""Create donor-isolated panels from the verified raw count layer."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
PROTOCOL = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
SOURCE = WORKSPACE / "07_Global_Single_Cell_Dataset_Resource_Library/downloads/drug/Fergusson2025/stimulation_6donors.h5ad"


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
        if (codes < 0).any():
            raise ValueError(f"Missing categorical values in {key}")
        return value["categories"].asstr()[:][codes]
    return value.asstr()[:]


def normalized_chunk(raw, start, end, features):
    pointers = raw["indptr"][start:end + 1]
    first, last = int(pointers[0]), int(pointers[-1])
    values = raw["data"][first:last]
    if not (np.isfinite(values).all() and (values >= 0).all()
            and np.equal(values, np.floor(values)).all()):
        raise ValueError("Invalid raw counts")
    matrix = sparse.csr_matrix(
        (values.astype(np.float64), raw["indices"][first:last], pointers - first),
        shape=(end - start, features),
    )
    library = np.asarray(matrix.sum(axis=1)).ravel()
    if (library <= 0).any():
        raise ValueError("Zero-count source cell")
    matrix = matrix.multiply((10000 / library)[:, None]).tocsr()
    np.log1p(matrix.data, out=matrix.data)
    return matrix


def main():
    target = ROOT / "panels"
    if target.exists():
        raise SystemExit("Existing panels are immutable")
    digest = sha256(SOURCE)
    if digest != PROTOCOL["source_sha256"]:
        raise ValueError("Source checksum changed")
    target.mkdir(parents=True)
    with h5py.File(SOURCE) as source:
        obs = source["obs"]
        meta = pd.DataFrame({key: read_column(obs, key)
                             for key in ("donor_id", "sample_id", "celltypes")})
        meta["barcode"] = read_column(obs, "index")
        meta["condition"] = meta["sample_id"].str.rsplit("_", n=1).str[-1]
        if not set(meta["condition"]) == {"sCTRL", "sLMQ"}:
            raise ValueError("Unexpected conditions")
        if not meta["barcode"].is_unique:
            raise ValueError("Duplicate source barcodes")
        counts = meta.groupby(["celltypes", "donor_id", "condition"]).size()
        counts = counts.unstack(["donor_id", "condition"], fill_value=0)
        types = sorted(counts.index[counts.min(axis=1) >= 50])
        if not types:
            raise ValueError("No eligible author cell types")
        counts.to_csv(target / "celltype_eligibility_counts.csv")
        meta["eligible"] = meta["celltypes"].isin(types)
        meta["unit"] = meta["donor_id"] + "::" + meta["celltypes"]
        meta["query_eligible"] = False
        controls = meta[meta["eligible"] & (meta["condition"] == "sCTRL")]
        for _, cells in controls.groupby("unit", sort=True):
            ordered = sorted(cells.index, key=lambda i: hashlib.sha256(
                str(meta.at[i, "barcode"]).encode()).hexdigest())
            meta.loc[ordered[:256], "query_eligible"] = True
        feature_ids = read_column(source["raw/var"], "_index")
        symbols = read_column(source["raw/var"], "gene_names")
        if len(set(feature_ids)) != len(feature_ids):
            raise ValueError("Duplicate feature identifiers")
        raw = source["raw/X"]
        shape = tuple(map(int, raw.attrs["shape"]))
        if shape != (len(meta), len(feature_ids)):
            raise ValueError("Raw feature or cell axis mismatch")
        moments = []
        for fold in PROTOCOL["folds"]:
            mask = (meta["eligible"] & meta["donor_id"].isin(fold["train"])).to_numpy()
            moments.append(dict(mask=mask, count=int(mask.sum()),
                                sums=np.zeros(shape[1]), squares=np.zeros(shape[1])))
        for start in range(0, shape[0], 2048):
            end = min(start + 2048, shape[0])
            matrix = normalized_chunk(raw, start, end, shape[1])
            for state in moments:
                selected = matrix[state["mask"][start:end]]
                state["sums"] += np.asarray(selected.sum(axis=0)).ravel()
                state["squares"] += np.asarray(selected.power(2).sum(axis=0)).ravel()
            if start % 20480 == 0:
                print("Training-only feature statistics", start, shape[0], flush=True)
        features = []
        expression = []
        for state in moments:
            variance = state["squares"] / state["count"] - (state["sums"] / state["count"]) ** 2
            chosen = np.argsort(-variance, kind="stable")[:256]
            features.append(chosen)
            expression.append(np.empty((shape[0], 256), dtype=np.float32))
        for start in range(0, shape[0], 2048):
            end = min(start + 2048, shape[0])
            matrix = normalized_chunk(raw, start, end, shape[1])
            for chosen, values in zip(features, expression):
                values[start:end] = matrix[:, chosen].toarray()
        inventory = []
        for fold, chosen, values in zip(PROTOCOL["folds"], features, expression):
            directory = target / f"fold{fold['fold']}"
            directory.mkdir()
            eligible = meta["eligible"]
            train = eligible & meta["donor_id"].isin(fold["train"])
            validation = eligible & meta["donor_id"].isin(fold["val"])
            validation &= (meta["condition"] == "sLMQ") | meta["query_eligible"]
            test_donors = meta["donor_id"].isin(fold["test"])
            test = eligible & test_donors & (meta["condition"] == "sLMQ")
            query = eligible & test_donors & meta["query_eligible"]
            roles = {}
            for role, mask in dict(train=train, val=validation, test=test, query=query).items():
                cells = meta.loc[mask]
                path = directory / f"{role}.npz"
                np.savez_compressed(
                    path, x=values[mask], genes=feature_ids[chosen].astype(str),
                    gene_symbols=symbols[chosen].astype(str),
                    label=np.where(cells["condition"] == "sCTRL", "control", "LMQ"),
                    donor=cells["donor_id"].to_numpy(dtype=str),
                    celltype=cells["celltypes"].to_numpy(dtype=str),
                    unit=cells["unit"].to_numpy(dtype=str),
                    barcode=cells["barcode"].to_numpy(dtype=str),
                )
                roles[role] = dict(rows=len(cells), sha256=sha256(path))
            gene_path = directory / "genes.csv"
            pd.DataFrame({"feature_id": feature_ids[chosen], "symbol": symbols[chosen]}).to_csv(gene_path, index=False)
            inventory.append(dict(fold=fold, roles=roles))
            print("Saved", directory.name, roles, flush=True)
        meta.to_csv(target / "cell_metadata.csv.gz", index=False)
        record = dict(source_sha256=digest, protocol_sha256=sha256(ROOT / "protocol.json"),
                      selected_celltypes=types, donor_count=6, source_shape=shape,
                      folds=inventory, test_used_for_gene_selection=False)
        (target / "manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
