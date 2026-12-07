"""Create the 24-model scope and evidence-based candidate register without opening test expression."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKS = {
    "A": ["GEARS", "GPerturb", "PerturbNet", "Squidiff", "State", "scDFM"],
    "B": ["CMonge", "CPA", "CRISP", "CellOT", "MAP", "PRnet", "chemCPA", "scPILOT", "scVIDR"],
    "C": ["MIOFlow", "PROFET", "TIGON", "scChronos", "scNODE"],
    "D": ["CellOracle", "D-SPIN", "RegVelo", "scDiffusion"],
}
STUDIES = [
    dict(id="Wu2022", track="A", accession="GSE150062", doi="10.1016/j.xgen.2022.100177",
         title="Dual genome-wide coding and lncRNA screens in neural induction of induced pluripotent stem cells",
         source="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE150062",
         status="INPUT_ACQUISITION", original_15=False,
         available="Original RNA/guide matrices and author guide-call and cell metadata",
         eligibility_gap="Distinguish six reported batches from 10x lanes and establish independent culture identity; verify control/target coverage. Author use of wells as replicates alone does not establish independence.",
         potential_extension="TF subset may support track D if genuine spliced/unspliced inputs become available"),
    dict(id="TCDD2022", track="B", accession="GSE184506",
         title="Mouse liver TCDD dose-response single-nucleus RNA study",
         source="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE184506",
         status="INPUT_ACQUISITION", original_15=False, previous_resource_id="D051",
         available="24 individual mouse libraries; nine vehicle/dose levels; 2-3 animals per level; expression and mouse/cell metadata",
         eligibility_gap="Verify per-cell mouse mapping, normalization lineage and native mouse-gene/drug-dose inputs; retain only prespecified doses with enough animals for the chosen split.",
         limitation="External to the frozen 15-dataset comparison; this source was used in scVIDR development, so it is not unseen to all model developers. Dose groups are different animals, not paired same-animal treatment/control."),
    dict(id="Jerber2021", track="C", doi="10.1038/s41588-021-00801-6",
         source="https://zenodo.org/records/4333872",
         title="Population-scale single-cell RNA-seq profiling across dopaminergic neuron differentiation",
         status="INPUT_ACQUISITION", original_15=False,
         available="Author 20-percent cell subset across days 11, 30 and 52, with donor/pool metadata",
         eligibility_gap="Exclude donors overlapping D065/HipSci, confirm biological donor identity and time-point coverage, isolate donors and experimental pools, and retain actual physical times.",
         limitation="215 is the full published study size; the eligible nonoverlapping task-specific sample size remains unverified. An author cell subset is not the entire original study."),
    dict(id="Barile2021", track="D", accession="GSE167576", doi="10.1186/s13059-021-02414-y",
         source="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE167576",
         title="Coordinated changes in gene expression kinetics underlie both mouse and human erythroid maturation",
         status="REPLICATION_ELIGIBILITY_PENDING", original_15=False,
         available="Real spliced and unspliced count matrices, Gata1 knockout and host control metadata",
         eligibility_gap="Only two GEO libraries are listed (tdTomato positive/negative fractions). Establish independent embryo/pool identity and source overlap with D055 before any formal split. Two fractions are not two independent biological repeats.",
         limitation="Not admitted to confirmatory multi-model validation until independent-unit requirements are met; genuine S/U layers alone do not resolve biological replication."),
    dict(id="Soskic2022", track="B/C", doi="10.1038/s41588-022-01066-3",
         source="https://www.nature.com/articles/s41588-022-01066-3", original_15=False,
         status="PRIOR_PREDICTIONS_DISCLOSED_EXPLORATORY_RESERVE",
         eligibility_gap="Earlier pilot/partial formal predictions exist in this project; retain that history. No paused queue is resumed.",
         limitation="May supply a supplementary external-study comparison, but cannot be presented as a newly untouched blind confirmation."),
    dict(id="Oelen2022", track="B", source="https://www.nature.com/articles/s41467-022-30893-5",
         original_15=False, status="CONTROLLED_DATA_ACCESS_UNRESOLVED",
         eligibility_gap="Existing project evidence records EGA/DAC restrictions; no authorized individual-level expression access is available."),
    dict(id="GSE190846", track="A", source="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE190846",
         original_15=False, status="EXCLUDED_NOT_SINGLE_CELL_EXPRESSION_SUBSERIES",
         eligibility_gap="This is the supplemental pooled CRISPR screen read-count subseries. The actual CRISPRa Perturb-seq subseries is GSE190604."),
    dict(id="GSE190604", track="A", source="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE190604",
         original_15=False, status="RESERVE_DONOR_UNIT_MAPPING_PENDING",
         eligibility_gap="Donor and independent culture mapping must be established; eight wells cannot automatically be counted as eight biological samples."),
    dict(id="GSE314342", track="A", source="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE314342",
         original_15=False, status="RESERVE_PROCESSED_CELL_DONOR_MAPPING_PENDING",
         eligibility_gap="Four-donor primary T-cell screen. Separate scRNA from bulk validation subseries and obtain cell-level donor/guide mapping before selecting a feasible expression input."),
]


def main():
    protocol = ROOT / "protocol"
    if (protocol / "design.json").exists() or (ROOT / "model_scope.json").exists():
        raise RuntimeError("Registry already exists; preserve amendments and running-state records")
    protocol.mkdir(exist_ok=True)
    (ROOT / "candidate_studies.json").write_text(json.dumps(STUDIES, indent=2)+"\n", encoding="utf-8")
    primary = {"A":"Wu2022", "B":"TCDD2022", "C":"Jerber2021", "D":"Barile2021"}
    rows = []
    for track, models in TRACKS.items():
        for model in models:
            needs = "Measured RNA, correct intervention/time/context labels and native task support"
            if model == "RegVelo":
                needs += "; genuine spliced/unspliced counts and a traceable prior GRN"
            elif model == "CellOracle":
                needs += "; compatible transcription-factor prior and expressed target TF"
            elif model in {"chemCPA", "PRnet"}:
                needs += "; actual molecular/drug descriptors and native dose encoding"
            elif model == "CRISP":
                needs += "; valid native encoder input and species/gene-vocabulary mapping"
            rows.append(dict(track=track, model=model, candidate_study=primary[track],
                             status="DATA_AND_NATIVE_COMPATIBILITY_PENDING", required_inputs=needs,
                             training_started=False, biological_sample_count=None))
    (ROOT / "model_scope.json").write_text(json.dumps(rows, indent=2)+"\n", encoding="utf-8")
    with (ROOT / "model_scope.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plan = dict(version=1, date="2026-12-03", timezone="America/Los_Angeles",
                status="DESIGN_LOCKED_DATASET_PROTOCOLS_PENDING", question="Reproducibility of model-versus-strong-baseline comparisons in independent original studies, within native task scope",
                models=TRACKS, model_count=24, budgets_seconds=[1800],
                candidate_configurations_per_model=3, hpo_seed=44089,
                model_seeds=[11017,22039,33071], selection="Lowest validation-unit macro RNA MSE among the same three native configuration choices; external test expression stays unopened until final predictions are saved",
                primary_endpoint="Mean squared error of mean expression, equal weighting of independent test units within each predefined condition; exact unit/condition hierarchy frozen per admitted dataset",
                baseline="Reuse the task's existing validation-selected strong simple baseline portfolio; give it the same permitted training data, contexts, query controls and calibration information",
                advantage_rule="For a fixed dataset/model, each of the three seed-specific unit-macro gains must exceed 1 percent; report individual biological-unit effects and seed ranges regardless of pass/fail",
                statistical_scope="Finite external-study panels. Biological uncertainty uses actual independent units and split dependence; seeds, cells, wells and CV folds are not automatically biological repeats",
                costs="Record native training/preparation, validation and inference times, allocation and measured peak host/device memory; absent fields remain missing",
                eligibility_gates=["Distinct original-study identity and documented prior use", "Verified real experimental-unit identity and relevant control/treatment or time pairing", "Usable independent evaluation split without subject/pool leakage", "Native model requirements and interventions satisfied", "Pre-test frozen split, gene selection, configuration choices, baseline and endpoints"],
                no_automatic_actions=["No main-benchmark or sample-efficiency queue resumption", "No selection based on external test advantage", "No replacement of failed external validation", "No invented resource or biological sample counts"],
                original_snapshot_commit="672d12910a8edd745977a0d94c2a7460b60f3434")
    (protocol / "design.json").write_text(json.dumps(plan, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(dict(models=len(rows), track_counts={k:len(v) for k,v in TRACKS.items()},
                          candidates=len(STUDIES), formal_training_started=False)))


if __name__ == "__main__":
    main()
