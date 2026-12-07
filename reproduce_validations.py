"""Rescore archived predictions in an output copy; never train or alter frozen inputs."""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def compare(expected, actual, location="summary"):
    """Require the archived decisions and numeric summaries within rounding tolerance."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            raise ValueError(f"Key mismatch at {location}")
        for key, value in expected.items():
            compare(value, actual[key], f"{location}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ValueError(f"Length mismatch at {location}")
        for index, (left, right) in enumerate(zip(expected, actual)):
            compare(left, right, f"{location}[{index}]")
    elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
        if isinstance(actual, bool) or not isinstance(actual, (float, int)) or not math.isclose(
            expected, actual, rel_tol=1e-9, abs_tol=1e-10
        ):
            raise ValueError(f"Numeric mismatch at {location}: {expected} != {actual}")
    elif type(expected) is not type(actual) or expected != actual:
        raise ValueError(f"Value mismatch at {location}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "output/validations")
    args = parser.parse_args()
    output = args.out.resolve()
    source_root = (ROOT / "validation").resolve()
    # Only write into an output directory outside the archived study inputs.
    if output == ROOT or output in source_root.parents or output.is_relative_to(source_root):
        parser.error("--out must be a separate output directory outside validation/")
    report = {}
    studies = (
        ("independent", "score_independent.py"),
        ("biological", "evaluate_biology.py"),
    )
    for name, script in studies:
        source = source_root / name
        expected = json.loads((source / "results/summary.json").read_text(encoding="utf-8"))
        destination = output / name
        shutil.copytree(source, destination, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("results", "__pycache__", "*.pyc"))
        (destination / "results").mkdir(exist_ok=True)
        subprocess.run([sys.executable, "-X", "utf8", str(destination / "scripts" / script)],
                       cwd=destination, check=True)
        actual = json.loads((destination / "results/summary.json").read_text(encoding="utf-8"))
        compare(expected, actual, name)
        report[name] = {"matched_archived_summary": True}
        if name == "independent":
            report[name].update(fits=actual["fits"], decision=actual["decision"])
        else:
            report[name].update(prediction_repeats=actual["verified_prediction_repeats"],
                                comparisons=actual["dataset_board_model_comparisons"],
                                primary_gene_joint_pass=actual["primary_gene_joint_pass"])
    (output / "reproduction_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
