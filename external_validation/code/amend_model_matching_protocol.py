"""Record the user's model-specific external-validation scope without changing fitted tasks."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def write(name, value):
    path = ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def archive(name, destination):
    source, target = ROOT / name, ROOT / destination
    if target.exists() and target.read_bytes() != source.read_bytes():
        raise RuntimeError(f"Historical version already exists: {destination}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())
    return hashlib.sha256(source.read_bytes()).hexdigest()


def main():
    design = load("protocol/design.json")
    if design.get("version") != 2:
        raise RuntimeError("One-time amendment requires design version2; do not reset a later protocol")
    stamp = datetime.now(timezone.utc).isoformat()
    previous = archive("protocol/design.json", "protocol/history/design_v2.json")
    design.update(
        version=3,
        question="Replication of each model's advantage over strong simple baselines in an external original study with independent biological evaluation units",
        selection_unit="Model-study-native-task combination; track labels organize results but do not require one shared dataset",
        matching_policy={
            "all_models_assessed": 24,
            "shared_data_required_for_entire_track": False,
            "prefer_shared_comparisons_when_compatible": True,
            "admission_basis": ["Public source and provenance", "Native inputs and task", "Real independent units and valid holdout", "Training-only feature selection and prespecified evaluation"],
            "selection_uses_external_test_scores": False,
            "no_forced_coverage": "An unresolved model remains unresolved; do not fabricate inputs or count libraries/cells as biological samples",
            "direct_comparison": "Same dataset, split, inputs available to each method, scoring genes, endpoint and baseline portfolio",
            "different_data": "Separate model-versus-baseline validation only; no pooled absolute-score ranking or claim of rank reversal across unmatched tasks",
        },
        evidence_reporting={
            "independent_external_validation": "Distinct original study plus genuinely held-out donors/animals/independent cultures; retain pool and batch hierarchy",
            "supporting_external_case": "A public external study lacking biological replication may support an explicitly limited case, but cannot replace confirmatory independent-unit validation",
            "prior_exposure": "Disclose original model-development use and any previous predictions in this project; external to the frozen benchmark is not universally unseen",
            "task_scope": "State exactly whether the test is a new donor, perturbation, time point, or direct weight transfer; do not interchange these claims",
        },
        scope_amendment={
            "utc": stamp,
            "previous_sha256": previous,
            "reason": "User explicitly requested matching external data to individual models rather than blocking an entire track on one common dataset",
            "existing_temporal_fits_unchanged": True,
            "changes_to_predictions_scoring_or_sample_split": False,
        },
    )
    write("protocol/design.json", design)

    cohort = load("protocol/Jerber2021_cohort.json")
    old_cohort = archive("protocol/Jerber2021_cohort.json", "protocol/history/Jerber2021_cohort_v2.json")
    cohort["deferred_task_proposals"] = cohort.pop("predefined_tasks", [])
    cohort.update(
        train_times_days=[11, 30, 52], validation_target_day=52, test_target_day=52,
        feature_selection="Common top256 variance genes on training-cohort day11 cells only; exclude MT-/ERCC genes and duplicate symbols",
        independence="12 distinct test donors in3 held-out experimental pools. Donor and pool hierarchy are both reported; donors within a pool are not separate culture experiments.",
        endpoint_documentation_correction={
            "utc": stamp,
            "previous_sha256": old_cohort,
            "reason": "Align stale summary fields with the day52-only panel builder, native runner and scorer already written before fitting",
            "timing": "Documentation corrected after fitting began; this is not a newly prespecified endpoint. Executable panel and scoring code already used day52 only. No predictions or test scores informed this correction.",
            "changes_to_executed_experiment": False,
        },
    )
    cohort["primary_task"].update(id="cross_donor_day52", validation_days=[52], test_days=[52])
    write("protocol/Jerber2021_cohort.json", cohort)

    runtime = ROOT / "sources/runtime/temporal_run_status.json"
    run = json.loads(runtime.read_text()) if runtime.exists() else {}
    completed = run.get("completed", [])
    scope = load("model_scope.json")
    for row in scope:
        model, track = row["model"], row["track"]
        row.update(status_as_of_utc=stamp, matching_unit="model-study-task", formal_admission=False,
                   native_gate="Unverified compatibility remains a gate, not an assertion of suitability")
        if track == "A":
            row.update(candidate_studies=["Wu2022", "GSE314342"], status="INDEPENDENT_CULTURE_OR_DONOR_MAPPING_PENDING",
                       remaining_gap="Wu2022 six wells are not verified independent cultures; alternative primary-cell study requires cell-level donor/guide mapping")
        elif track == "B":
            row.update(candidate_studies=["TCDD2022"], status="ANIMAL_COHORT_LOCKED_EXPRESSION_AND_NATIVE_INPUTS_PENDING",
                       biological_sample_count=18,
                       remaining_gap="RNA matrix download and model-specific dose/species/descriptor inputs; three rotating folds do not create more independent animals")
        elif track == "C":
            trials = [item for item in completed if item.get("model") == model and item.get("status") == "PREDICTION_COMPLETE"]
            row.update(candidate_studies=["Jerber2021"], status=run.get("status", "PANELS_READY"),
                       formal_admission=True, training_started=bool(run), completed_prediction_fits=len(trials),
                       biological_sample_count=50, test_donors=12, test_pools=3,
                       task="Observed-stage day52 prediction from day11 query cells in new donors/pools; not unseen-time extrapolation",
                       remaining_gap="Finish three native-seed fits and fixed-endpoint baseline comparison; full4.9GB source checksum remains pending")
        else:
            row.update(candidate_study=None, candidate_studies=[], status="MODEL_SPECIFIC_EXTERNAL_SOURCE_SEARCH",
                       excluded_confirmatory_candidate="Barile2021: one pool, two sorted fractions, not independent biological repeats",
                       remaining_gap="Find independently replicated perturbation data meeting this model's native inputs")
        extra = {
            "GEARS": "Measured gene perturbation/control labels, expressed target genes and supported gene/GO mapping",
            "PerturbNet": "Genuine nonnegative integer RNA counts and intervention labels for native scVI/genotype/flow stages; log-normalized RNA alone is insufficient",
            "MAP": "Native pretrained gene/species vocabulary plus authentic compound/knowledge-graph/molecule inputs; a generic stimulus label is insufficient",
            "PRnet": "Native intervention representation and valid dose encoding; chemical tasks require source-traceable descriptors",
            "chemCPA": "Authentic molecular representation when using the molecular branch, with actual drug identity and native dose encoding; do not invent a descriptor",
            "CRISP": "Native foundation-encoder gene/species coverage and condition representation must be verified",
            "scVIDR": "Use the published native continuous-dose branch for a multidose task; do not treat all doses as one binary target",
            "CellOracle": "Expressed target TF, measured perturbation/control RNA and compatible source-traceable TF regulatory prior",
            "RegVelo": "Genuine spliced/unspliced counts, RNA anchor, expressed intervention target and traceable prior GRN; layers are not generated from total RNA",
            "scChronos": "Native two-context forecasting requires at least three observed training stages; preserve actual times",
            "MIOFlow": "Preserve actual unequal sampling intervals through native TimeSeriesDataset, rather than silently replacing physical time by ranks",
        }
        if model in extra:
            row["required_inputs"] = extra[model]
    write("model_scope.json", scope)
    fields = list(dict.fromkeys(key for row in scope for key in row))
    with (ROOT / "model_scope.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                         for key, value in row.items()} for row in scope)
    print(json.dumps(dict(version=3, models=len(scope), independent_external_validation=True,
                          current_temporal_fits_unchanged=True, cross_dataset_absolute_ranking=False)))


if __name__ == "__main__":
    main()
