"""Inspect biological-unit metadata in the original 15 benchmark datasets."""
import gzip
import json
import shutil
from pathlib import Path

import h5py
import pandas as pd
from anndata.io import read_elem

ROOT = Path("/data/gja/最终版_Benchmark")
RETAINED = ROOT / "12_Global_Benchmark_Preparation_v1/retained_data"
STUDY = Path("/data/gja/virtual_cell_sample_efficiency_20261202")
OUTPUT = STUDY / "existing_dataset_selection"


def profile(name, path, obs):
    fields = {}
    for column in obs:
        key = str(column)
        if any(part in key.lower() for part in ("sample", "donor", "batch", "replic", "plate",
                                                "cell_line", "cellline", "patient", "embryo",
                                                "species", "condition", "perturb", "run", "time",
                                                "experiment", "treat", "stage", "day", "group")):
            values = obs[column].astype(str)
            fields[key] = {"unique": int(values.nunique()), "top": values.value_counts().head(12).to_dict()}
    record = {"dataset": name, "source_path": str(path), "cells": len(obs),
              "columns": list(map(str, obs.columns)), "fields": fields}
    (OUTPUT / f"{name}_metadata_profile.json").write_text(
        json.dumps(record, indent=2, default=str), encoding="utf-8")
    print(name, len(obs), list(obs.columns), flush=True)
    return obs


def h5_metadata(name, path):
    with h5py.File(path, "r") as handle:
        obs = read_elem(handle["obs"])
    return profile(name, path, obs)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = {"D012": ROOT / "14_Priority96_Real_Runs_v1/cache/crossPatient.h5ad",
             "D015": ROOT / "14_Priority96_Real_Runs_v1/cache/crossSpecies.h5ad",
             "D027": RETAINED / "D027/WeinrebKlein2020.h5ad",
             "D036": RETAINED / "D036/NormanWeissman2019_filtered.h5ad",
             "D045": RETAINED / "D045/replogle.h5ad",
             "D046": RETAINED / "D046/SchiebingerLander2019_GSE106340.h5ad"}
    for name, path in files.items():
        obs = h5_metadata(name, path)
        if name == "D012":
            obs.to_csv(OUTPUT / "D012_obs.csv.gz", index=True)
        if name in ("D036", "D045"):
            grouping = [c for c in obs if any(s in str(c).lower() for s in ("replic", "batch", "sample", "gem", "guide", "condition"))]
            if grouping:
                obs[grouping].to_csv(OUTPUT / f"{name}_grouping.csv.gz", index=False)
    gz = RETAINED / "D048/sciplex3.h5ad.gz"
    expanded = OUTPUT / "D048_sciplex3.h5ad"
    if not expanded.exists():
        with gzip.open(gz, "rb") as source, expanded.open("xb") as target:
            shutil.copyfileobj(source, target)
    h5_metadata("D048", expanded)
    csvs = {
        "D007": (RETAINED / "D007/GSE206741_cell_metadata.tsv.gz", "\t"),
        "D029": (RETAINED / "D029/LUHMES_cell_information.csv", ","),
        "D008": (ROOT / "14_Priority96_Real_Runs_v1/additional_data/D008/subsample_meta_data.csv", ","),
        "D055": (ROOT / "14_Priority96_Real_Runs_v1/additional_data/D055/meta.csv", ","),
        "D059": (ROOT / "14_Priority96_Real_Runs_v1/additional_data/D059/meta_data.csv", ","),
    }
    for name, (path, sep) in csvs.items():
        obs = profile(name, path, pd.read_csv(path, sep=sep, low_memory=False))
    for filename in ("Tahoe_cell_line_metadata_parquet.csv", "Tahoe_sample_metadata_parquet.csv",
                     "representative_shard_cell_metadata.csv.gz"):
        path = RETAINED / "D054" / filename
        obs = pd.read_csv(path, low_memory=False)
        profile("D054_" + filename.split(".")[0], path, obs)


if __name__ == "__main__":
    main()
