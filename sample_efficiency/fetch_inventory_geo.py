"""Retrieve small original GEO family records and preserve sample characteristics."""
import csv
import gzip
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SERIES = ("GSE133344", "GSE206741", "GSE148842", "GSE190149",
          "GSE106340", "GSE140802", "GSE256008", "GSE139944")
OUTPUT = Path(__file__).resolve().parent / "independent_sample_inventory/sources"


def fetch(series):
    prefix = series[:-3] + "nnn"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{series}/soft/{series}_family.soft.gz"
    target = OUTPUT / f"{series}_family.soft.gz"
    try:
        if not target.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "VirtualCell-BenchMaker metadata inventory"})
            with urllib.request.urlopen(request, timeout=20) as response:
                data = response.read(5_000_001)
            if len(data) > 5_000_000:
                raise ValueError("GEO metadata exceeds the metadata-only size limit")
            gzip.decompress(data)
            target.write_bytes(data)
        content = gzip.decompress(target.read_bytes()).decode("utf-8")
        rows, current = [], None
        for line in content.splitlines():
            if line.startswith("^SAMPLE = "):
                current = {"accession": line.split(" = ", 1)[1]}
                rows.append(current)
            elif line.startswith("^"):
                current = None
            elif current is not None and line.startswith("!Sample_") and " = " in line:
                key, value = line.split(" = ", 1)
                key = key.removeprefix("!Sample_")
                current.setdefault(key, []).append(value)
        (OUTPUT / f"{series}_samples.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        return {"series": series, "url": url, "status": "RETRIEVED", "sample_records": len(rows)}
    except Exception as exc:
        return {"series": series, "url": url, "status": "UNAVAILABLE", "error": str(exc)}


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fetch, SERIES))
    (OUTPUT / "geo_retrieval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for result in results:
        print(json.dumps(result), flush=True)
