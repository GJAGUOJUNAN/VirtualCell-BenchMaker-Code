"""Check the headline results for the 2026-11-26 snapshot."""

import csv
import json
import math
from pathlib import Path

out = Path(__file__).resolve().parent / "output"
summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
assert summary["scored_repeats"] == 546
assert summary["expected_repeats"] == 552
assert summary["model_board_groups"] == 182
assert summary["reversals"] == 84
with (out / "donor_summary.csv").open(encoding="utf-8", newline="") as handle:
    donor = next(row for row in csv.DictReader(handle)
                 if (row["board"], row["model"], row["baseline"]) == ("best", "scChronos", "optimized"))
assert int(donor["better_all_seeds"]) == 11
assert math.isclose(float(donor["pooled_gain_pct"]), 13.65386665755, abs_tol=1e-8)
with (out / "genetic_summary.csv").open(encoding="utf-8", newline="") as handle:
    genetic = [r for r in csv.DictReader(handle)
               if (r["dataset"], r["model"], r["fraction"]) == ("D045", "GPerturb", "0.05")]
assert len(genetic) == 6
assert all(int(r["conditions"]) == 672
           and float(r["model_mse"]) < float(r["baseline_mse"])
           and float(r["direction_gap_pp"]) < 0 for r in genetic)
print("Frozen headline checks passed.")


closeout = json.loads((out.parent / "closeout.json").read_text(encoding="utf-8"))
assert closeout["scored_repeats"] == summary["scored_repeats"]
assert closeout["unfinished_repeats"] + closeout["scored_repeats"] == closeout["planned_repeats"]
assert sum(len(row["seeds"]) for row in closeout["missing"]) == closeout["unfinished_repeats"]
assert closeout["fair_condition_na_repeats"] == closeout["unfinished_repeats"] == 6
assert all(row["disposition"] == "FAIR_CONDITION_NA" for row in closeout["missing"])
assert closeout["all_planned_repeats_dispositioned"] is True
assert closeout["final_fairness_audit_complete"] is False
print("User closeout disposition checks passed.")
