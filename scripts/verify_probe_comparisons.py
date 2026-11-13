"""Verify published scalar probe measurements and rebuild their aggregate table.

This checks retained measurements, not feature extraction or probe fitting.
"""
import argparse
import csv
import gzip
import importlib.util
import json
import math
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "paper/probe_supplement")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    script = args.root / "analysis/relation_prototypes/cross_question_consistency_20260926.py"
    spec = importlib.util.spec_from_file_location("_probe_cross_question", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    data = args.root / "outputs/relation_cross_question_20260926"
    numeric = {"replay", "n_objects", "lag", "source_index", "target_index", "same_call", "correct_x", "correct_y", "correct_joint", "source_initial_correct", "self_consistent_joint"}
    with gzip.open(data / "comparisons.csv.gz", "rt", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    labels = dict(LEFT=(-1,), RIGHT=(1,), NE=(1, 1), NW=(-1, 1), SE=(1, -1), SW=(-1, -1))
    initial = {}
    for row in rows:
        for key in numeric:
            row[key] = int(row[key]) if row[key] != "" else None
        signs = tuple(1 if float(row[k]) >= 0 else -1 for k in ["score_x", "score_y"] if row[k] != "")
        row["_signs"] = signs
        truth = labels[row["source_label"]]
        if len(signs) != len(truth):
            raise ValueError("Probe dimension mismatch")
        correct = [int(a == b) for a, b in zip(signs, truth)]
        if correct[0] != row["correct_x"] or int(all(correct)) != row["correct_joint"]:
            raise ValueError("Stored accuracy disagrees with score sign")
        if len(correct) == 2 and correct[1] != row["correct_y"]:
            raise ValueError("Stored vertical accuracy disagrees with score sign")
        if row["lag"] == 0:
            initial[row["dimension"], row["trajectory_id"], row["source_index"]] = row
    for row in rows:
        source = initial.get((row["dimension"], row["trajectory_id"], row["source_index"]))
        if source is not None:
            if source["correct_joint"] != row["source_initial_correct"]:
                raise ValueError("Initial accuracy differs across lags")
            if int(source["_signs"] == row["_signs"]) != row["self_consistent_joint"]:
                raise ValueError("Stored cross-question probe agreement differs")
    computed = module.aggregate(rows)
    with (data / "lag_metrics.csv").open(encoding="utf-8-sig") as stream:
        reference = list(csv.DictReader(stream))
    key = lambda r: (r["dimension"], r["group"], int(r["lag"]), r["subset"])
    actual = {key(r): r for r in computed}
    if set(actual) != {key(r) for r in reference}:
        raise ValueError("Aggregate table membership differs")
    fields = 0
    for row in reference:
        match = actual[key(row)]
        for field, value in row.items():
            observed = match.get(field)
            if value == "" and observed is None:
                continue
            if str(observed) == value:
                fields += 1
                continue
            try:
                equal = math.isclose(float(observed), float(value), rel_tol=1e-12, abs_tol=1e-12)
            except (TypeError, ValueError):
                equal = False
            if not equal:
                raise ValueError("Aggregate field mismatch: " + field)
            fields += 1
    report = dict(status="pass", comparisons=len(rows), aggregate_rows=len(computed), fields=fields,
                  scope="Scalar score/label/lag checks and aggregate recomputation; no hidden caches or trained weights loaded")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
