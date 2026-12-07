"""Freeze donor-held-out genetic validation using guide metadata and coverage, never RNA effects."""
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DONORS = ("D1", "D2", "D3", "D4")
SELECTION = "external_tcell_20261203_v1"


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    target = ROOT / "protocol/Tcell2026_cohort.json"
    if target.exists(): raise RuntimeError("Cohort already frozen; do not reselect after RNA access")
    directory = ROOT / "raw/Tcell2026/metadata"
    library_path = ROOT / "sources/metadata/tcell_sgrna_library_metadata.suppl_table.csv"
    with library_path.open(encoding="utf-8") as handle:
        library = {row["sgRNA"]: row for row in csv.DictReader(handle)}
    arrays, categories, coverage = {}, {}, {}
    gene_sets = []
    for donor in DONORS:
        receipt = json.loads((directory / (donor+"_Rest_receipt.json")).read_text())
        path = directory / (donor+"_Rest_codes.npz")
        assert sha(path) == receipt["metadata_sha256"]
        with np.load(path, allow_pickle=False) as archive: arrays[donor] = dict(archive)
        categories[donor] = json.loads((directory / (donor+"_Rest_categories.json")).read_text())
        data, cat = arrays[donor], categories[donor]
        valid = (data["low_quality"] == cat["low_quality"].index(False)) & (data["guide_id"] >= 0)
        targeting = valid & (data["guide_type"] == cat["guide_type"].index("targeting"))
        counts = np.bincount(data["guide_id"][targeting], minlength=len(cat["guide_id"]))
        coverage[donor] = {str(guide): int(count) for guide, count in zip(cat["guide_id"], counts)
                           if count >= 16 and str(guide) in library
                           and library[str(guide)]["target_gene_name"] == library[str(guide)]["designed_target_gene_name"]
                           and library[str(guide)]["note"] == "unique alignment, aligned to target gene"}
        genes = json.loads((directory / (donor+"_Rest_genes.json")).read_text())
        gene_sets.append({name for name, count in Counter(genes).items() if count == 1})
    common_genes = set.intersection(*gene_sets)
    common_guides = set.intersection(*(set(value) for value in coverage.values()))
    by_gene = defaultdict(list)
    for guide in common_guides:
        gene = library[guide]["target_gene_name"]
        if gene in common_genes: by_gene[gene].append(guide)
    eligible = {gene: sorted(guides) for gene, guides in by_gene.items() if len(guides) >= 2}
    genes = sorted(eligible, key=lambda gene: hashlib.sha256((SELECTION+":"+gene).encode()).hexdigest())[:16]
    assert len(genes) == 16
    selected_guides = {gene: eligible[gene][:2] for gene in genes}
    selected = []
    for donor in DONORS:
        data, cat = arrays[donor], categories[donor]
        good = (data["low_quality"] == cat["low_quality"].index(False)) & (data["guide_id"] >= 0)
        for gene in genes:
            for guide in selected_guides[gene]:
                candidates = np.flatnonzero(good & (data["guide_type"] == cat["guide_type"].index("targeting")) &
                                            (data["guide_id"] == cat["guide_id"].index(guide)))
                chosen = sorted(candidates, key=lambda index: hashlib.sha256(f"{SELECTION}:{donor}:{guide}:{index}".encode()).hexdigest())[:16]
                assert len(chosen) == 16
                selected.extend(dict(donor=donor, condition="Rest", source_row=int(row), label=gene, guide=guide) for row in chosen)
        controls = np.flatnonzero(good & (data["guide_type"] == cat["guide_type"].index("non-targeting")))
        chosen = sorted(controls, key=lambda index: hashlib.sha256(f"{SELECTION}:{donor}:control:{index}".encode()).hexdigest())[:128]
        assert len(chosen) == 128
        selected.extend(dict(donor=donor, condition="Rest", source_row=int(row), label="control",
                             guide=cat["guide_id"][int(data["guide_id"][row])]) for row in chosen)
    assert len(selected) == 2560
    folds = [dict(fold=index, test=[DONORS[index]], val=[DONORS[(index+1)%4]],
                  train=[donor for donor in DONORS if donor not in (DONORS[index], DONORS[(index+1)%4])]) for index in range(4)]
    protocol = dict(status="METADATA_COHORT_LOCKED_BEFORE_RNA_OUTCOMES_OR_FITTING", utc=datetime.now(timezone.utc).isoformat(),
                    study="ZhuDann2026", accession="GSE314342", doi="10.1016/j.cell.2026.08.002", condition="Rest",
                    independent_donors=4, technical_processing_batches=2, eligible_genes=len(eligible), target_genes=genes,
                    target_guides=selected_guides, cells_per_guide_donor=16, cells_per_target_donor=32,
                    controls_per_donor=128, selected_cells=2560, folds=folds, seed=SELECTION,
                    target_selection="SHA256 order among genes with two uniquely aligned, consistently annotated guides and at least16 eligible cells per guide in all4 donors; no DE/effect filtering",
                    heldout_scope="Known single-gene CRISPRi targets in held-out donors. Four folds share training/validation donors;64 donor-condition observations are not64 independent biological samples.",
                    source_library_sha256=sha(library_path), models=["GEARS","GPerturb","PerturbNet","Squidiff","State","scDFM"],
                    configuration="Inherited fixed budget configurations, three model seeds,1800seconds per fold/seed, no new HPO",
                    feature_selection="Each fold's training RNA only; include measured target genes, then top variance genes to256. Full original integer counts retained for models requiring native count inputs.",
                    baselines=["no_change","known_training_condition_mean","query_anchored_response_transfer"],
                    baseline_selection="Within-fold validation-donor condition-macro mean-RNA MSE only; no pooled cross-fold selection",
                    inference="Finite one-study/four-donor validation. No independent-fold, unseen-perturbation or universal external validity claim.")
    target.write_text(json.dumps(protocol, indent=2))
    (ROOT / "protocol/Tcell2026_selected_rows.json").write_text(json.dumps(selected, indent=2))
    print(json.dumps(dict(eligible_genes=len(eligible), target_genes=genes, donors=4, cells=len(selected), folds=4, RNA_read=False)))


if __name__ == "__main__": main()
