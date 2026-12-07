"""Retrieve primary metadata for external-validation candidate studies, without fitting models."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sources/metadata"
GEO = ["GSE174292", "GSE190604", "GSE190846", "GSE314342", "GSE72859", "GSE112824",
       "GSE167576", "GSE150062", "GSE184506", "GSE149383"]
SOURCES = {name + "_soft":
           f"https://ftp.ncbi.nlm.nih.gov/geo/series/{name[:-3]}nnn/{name}/soft/{name}_family.soft.gz"
           for name in GEO}
SOURCES.update({
    "jerber_paper": "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7610897/fullTextXML",
    "schmidt_paper": "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9307090/fullTextXML",
    "regvelo_tree": "https://api.github.com/repos/theislab/regvelo_reproducibility/git/trees/main?recursive=1",
    "regvelo_readme": "https://raw.githubusercontent.com/theislab/regvelo_reproducibility/main/README.md",
    "jerber_hca": "https://service.azul.data.humancellatlas.org/index/projects/20f37aaf-caa1-40e6-9123-be6ce8feb2d6",
    "cytokine_dictionary_paper": "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12724453/fullTextXML",
    "gata1_tree": "https://api.github.com/repos/mebarile/Gata1_Erythroid_kinetics/git/trees/master?recursive=1",
    "neural_perturb_tree": "https://api.github.com/repos/davidwumdphd/dualgenomewide/git/trees/master?recursive=1",
    "jerber_author_tree": "https://api.github.com/repos/single-cell-genetics/singlecell_neuroseq_paper/git/trees/master?recursive=1",
    "jerber_zenodo": "https://zenodo.org/api/records/4333872",
    "regvelo_hemato_preprocess": "https://raw.githubusercontent.com/theislab/regvelo_reproducibility/main/scripts/hematopoiesis/1_preprocessing.py",
    "regvelo_hemato_perturb": "https://raw.githubusercontent.com/theislab/regvelo_reproducibility/main/scripts/hematopoiesis/4_perturbation.py",
})


def fetch(item):
    name, url = item
    record = dict(name=name, url=url, retrieved_utc=datetime.now(timezone.utc).isoformat())
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "VirtualCell-BenchMaker external research"})
        with urllib.request.urlopen(request, timeout=40) as response:
            data = response.read(12 * 1024 * 1024 + 1)
            if len(data) > 12 * 1024 * 1024:
                raise ValueError("Metadata exceeds 12 MiB limit")
            record.update(http_status=response.status, final_url=response.url)
        content = gzip.decompress(data) if url.endswith(".gz") else data
        text = content.decode("utf-8")
        if name.endswith("_soft"):
            if "^SERIES = " not in text:
                raise ValueError("Not a GEO family SOFT file")
            summary = [line for line in text.splitlines() if line.startswith((
                "!Series_title", "!Series_summary", "!Series_overall_design", "!Series_pubmed_id",
                "!Series_supplementary_file", "!Sample_title", "!Sample_characteristics_ch1"))]
            record["study_summary"] = summary[:250]
        elif "paper" in name:
            document = ET.fromstring(content)
            record["article_title"] = " ".join(document.find(".//article-title").itertext())
            record["article_type"] = document.attrib.get("article-type")
            record["identifiers"] = [{"type": node.attrib.get("pub-id-type"), "id": node.text}
                                     for node in document.findall(".//article-id")]
            record["links"] = sorted(set(re.findall(r'https?://[^\s<>"\x27]+', text)))
        elif "tree" in name:
            document = json.loads(content)
            record["related_paths"] = [node["path"] for node in document["tree"]
                                       if any(token in node["path"].lower() for token in ("hemato", "pancre", "data", "perturb"))]
        elif name.endswith("hca"):
            json.loads(content)
        suffix = ".soft.gz" if name.endswith("soft") else ".xml" if "paper" in name else ".json" if name in {"regvelo_tree", "jerber_hca"} else ".md"
        path = OUT / (name + suffix)
        path.write_bytes(data)
        record.update(status="RETRIEVED", bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                      local_path=path.relative_to(ROOT).as_posix())
    except Exception as exc:
        record.update(status="UNRESOLVED", error=str(exc))
    return record


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    existing_path = ROOT / "sources/discovery.json"
    existing = {row["name"]: row for row in json.loads(existing_path.read_text())} if existing_path.exists() else {}
    cached, pending = [], []
    for name, url in SOURCES.items():
        old = existing.get(name)
        if old and old["status"] == "RETRIEVED" and old["url"] == url:
            path = ROOT / old["local_path"]
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == old["sha256"]:
                cached.append(old)
                continue
        pending.append((name, url))
    records = cached
    with ThreadPoolExecutor(max_workers=5) as executor:
        for result in executor.map(fetch, pending):
            records.append(result)
            print(json.dumps({key: result.get(key) for key in ("name", "status", "bytes", "error")}), flush=True)
    (ROOT / "sources/discovery.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
