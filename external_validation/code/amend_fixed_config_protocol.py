"""Freeze reuse of old configurations and native-compatible temporal endpoints before new fitting."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    history = ROOT / "protocol/history"
    history.mkdir(exist_ok=True)
    path = ROOT / "protocol/design.json"
    old = json.loads(path.read_text())
    if old.get("version") != 1:
        raise SystemExit("This pre-fit amendment has already been recorded")
    shutil.copy2(path, history / "design_v1.json")
    reference = {"A":"D036", "B":"D015", "C":"D065", "D":"D055"}
    inherited = {}
    for track, models in old["models"].items():
        for model in models:
            reference_dataset="D048" if model=="MAP" else reference[track]
            source = ROOT / "sources/frozen_configurations" / f"{model}_budget_{reference_dataset}_selected.json"
            record = json.loads(source.read_text())
            assert record["test_used"] is False
            inherited[model] = dict(reference_dataset=reference_dataset, candidate=record["selected_candidate"],
                                    source=source.relative_to(ROOT).as_posix(), source_sha256=sha(source))
    old.update(version=2, external_hpo=False, candidate_configurations_per_model=0,
               selection="Use the existing frozen 30-minute configuration from the prespecified same-track reference. No new external HPO. Validation retains native early stopping and selects only the strong simple baseline.",
               inherited_configurations=inherited,
               amendment=dict(utc=datetime.now(timezone.utc).isoformat(), previous_design_sha256=sha(history/"design_v1.json"),
                              reason="User requested progress within approximately10hours. Reuse prior frozen configurations for a fixed-configuration external replication; do not spend the first run redoing HPO.",
                              before_new_model_fitting_and_test_scoring=True),
               test_data_access="Preparation writes held-out truth separately; model fitting, native validation and configuration selection do not read test target expression")
    path.write_text(json.dumps(old,indent=2)+"\n")
    cohort_path=ROOT / "protocol/Jerber2021_cohort.json"
    cohort=json.loads(cohort_path.read_text())
    shutil.copy2(cohort_path,history/"Jerber2021_cohort_v1.json")
    cohort.update(primary_task=dict(id="donor_trajectory",train_days=[11,30,52],validation_days=[30,52],
                                   test_days=[30,52],query_day=11,
                                   question="Prediction of observed developmental stages in new biological donors and held-out pools; this is not unseen-time extrapolation"),
                  secondary_tasks_status="The earlier leave-stage-out proposals are deferred. Native scChronos two-context forecasting needs three observed training stages; it cannot be trained as declared on only two.",
                  adapter_time_policy="Preserve real day11/day30/day52 and their19/22day intervals. MIOFlow uses its native low-level TimeSeriesDataset with affine physical times rather than silently factorizing unequal intervals.",
                  amendment=dict(utc=datetime.now(timezone.utc).isoformat(),
                                 reason="Native temporal training prerequisites checked before fitting; primary endpoint is cross-donor prediction with all three observed training stages.",
                                 previous_sha256=sha(history/"Jerber2021_cohort_v1.json"),before_new_model_fitting_and_test_scoring=True))
    cohort_path.write_text(json.dumps(cohort,indent=2)+"\n")
    print(json.dumps(dict(inherited_models=len(inherited),external_hpo=False,temporal_task=cohort["primary_task"])))


if __name__=="__main__":main()
