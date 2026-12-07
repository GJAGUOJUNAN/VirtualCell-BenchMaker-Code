"""Extract original donor/pool/time metadata without loading outcome expression."""
import hashlib
import json
from pathlib import Path
import time

import h5py
import numpy as np
from inspect_jerber_ranges import ITEM, PublicRanges, ROOT


def strings(values):
    return [value.decode() if isinstance(value, bytes) else str(value) for value in values]


def main():
    started = time.time()
    target = ROOT / "sources/Jerber2021_metadata"
    target.mkdir(exist_ok=True)
    reader = PublicRanges(ITEM["url"], ITEM["bytes"])
    with h5py.File(reader, "r") as handle:
        columns = ["donor_id", "pool_id", "time_point", "treatment", "sample_id", "celltype"]
        metadata = handle["obs"].fields(columns)[:]
        categories = {name:strings(handle["uns"][name+"_categories"][:]) for name in columns}
        genes = strings(handle["var"].fields("index")[:])
    np.savez_compressed(target / "metadata.npz", **{name:metadata[name] for name in columns})
    (target / "categories.json").write_text(json.dumps(categories, indent=2))
    (target / "genes.json").write_text(json.dumps(genes))
    receipt = dict(cells=len(metadata), measured_genes=len(genes),
                   categorical_values={name:categories[name] if name != "donor_id" else categories[name][:8] for name in columns},
                   donor_labels=len(categories["donor_id"]), range_requests=reader.requests,
                   transferred_bytes=reader.transferred_bytes, elapsed_seconds=time.time()-started,
                   files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in target.iterdir()},
                   expression_values_loaded=False, whole_source_checksum_verified=False)
    (target / "receipt.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
