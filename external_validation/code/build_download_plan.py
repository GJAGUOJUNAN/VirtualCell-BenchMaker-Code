"""Declare expression-source downloads from retrieved primary repository metadata."""
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
files = []
selections = {
    "GSE150062": ("perturbseq_barcodes.tsv.gz", "perturbseq_counts.mtx.gz", "perturbseq_features.tsv.gz",
                  "sgrna_barcodes.tsv.gz", "sgrna_counts.mtx.gz", "sgrna_features.tsv.gz"),
    "GSE184506": ("metadata.txt.gz", "log_norm.barcodes.tsv.gz", "log_norm.genes.tsv.gz", "log_norm.mtx.gz"),
    "GSE167576": ("metadata.csv.gz", "metadata2.csv.gz", "count_matrix_spliced.csv.gz", "count_matrix_unspliced.csv.gz"),
}
for accession, suffixes in selections.items():
    text = gzip.decompress((ROOT / "sources/metadata" / (accession + "_soft.soft.gz")).read_bytes()).decode()
    urls = [line.split(" = ",1)[1].replace("ftp://", "https://") for line in text.splitlines()
            if line.startswith("!Series_supplementary_file = ")]
    for suffix in suffixes:
        url, = [value for value in urls if value.endswith("_" + suffix)]
        files.append(dict(study=accession, url=url, path=f"raw/{accession}/{url.rsplit('/',1)[1]}"))
record = json.loads((ROOT / "sources/metadata/jerber_zenodo.json").read_text())
file, = [value for value in record["files"] if value["key"] == "all_timepoints_subsampled.h5"]
files.append(dict(study="Jerber2021", url=file["links"]["self"], path="raw/Jerber2021/"+file["key"],
                  bytes=file["size"], checksum=file["checksum"]))
def priority(row):
    path = row["path"]
    if row["study"] == "Jerber2021":
        return 0
    if "metadata" in path:
        return 1
    if path.endswith(("features.tsv.gz", "barcodes.tsv.gz", "genes.tsv.gz")):
        return 2
    if "perturbseq_counts" in path:
        return 3
    if "count_matrix" in path:
        return 4
    return 5
files.sort(key=priority)
plan = dict(scope="Candidate input acquisition only; model/test protocol remains gated on metadata eligibility.",
            files=files)
(ROOT / "sources/download_plan.json").write_text(json.dumps(plan, indent=2)+"\n", encoding="utf-8")
print(json.dumps(dict(files=len(files), studies=sorted({row["study"] for row in files}))))
