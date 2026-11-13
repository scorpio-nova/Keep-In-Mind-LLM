"""Rebuild formal external figures offline from the included scored snapshot."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import data
import plots
import panels
from stats import paired_estimate, summarize


def csvout(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_csv(expected, actual, dim=None):
    with expected.open() as f:
        left = list(csv.DictReader(f))
    with actual.open() as f:
        right = list(csv.DictReader(f))
    if dim is not None:
        left = [r for r in left if int(r['dim']) == dim]
    assert len(left) == len(right), (expected.name, len(left), len(right))
    assert set(left[0]) == set(right[0]), expected.name
    for a, b in zip(left, right):
        for key in a:
            if a[key] == b[key]:
                continue
            try:
                assert math.isclose(float(a[key]), float(b[key]), rel_tol=1e-12, abs_tol=1e-12)
            except (ValueError, AssertionError):
                raise AssertionError((expected.name, key, a, b))
    return len(left)


def summaries(directory):
    rows = []
    for dim in (1, 2):
        for model in data.MODELS:
            prefix = dict(series=model[0], replay=model[1], model=model[2], dim=dim)
            for metric in plots.TITLES:
                selected = plots.select(plots.observations(metric), model, dim)
                for group in ("inclusive", "strict"):
                    rows.append({**prefix, "metric": metric, "group": group,
                                 **summarize(selected, group)})
            for field in ("first_turn_leak", "following_turn_leak", "revision"):
                selected = [{**r, "y": float(r[field]) if isinstance(r[field], bool) else None}
                            for r in plots.select(plots.observations("consistency"), model, dim)]
                rows.append({**prefix, "metric": field, "group": "inclusive", **summarize(selected)})
    csvout(directory / "summary.csv", rows)
    paired = []
    pools = {"qwen3.8-27b": plots.data()["paired"], **plots.data().get("paired_by_model", {})}
    for model, values in pools.items():
        for dim in (1, 2):
            for metric in plots.TITLES:
                selected = [r for r in values if r["dim"] == dim and r["n"] >= 3 and r["metric"] == metric]
                estimate = paired_estimate(selected)
                if estimate:
                    paired.append(dict(model=model, dim=dim, metric=metric, **estimate))
    csvout(directory / "paired_summary.csv", paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "figures")
    parser.add_argument("--appendix-only", action="store_true",
                        help="Recompute only the three 1D appendix figures; leave all 2D assets unchanged")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    support = output / "data/external_eval"
    support.mkdir(parents=True, exist_ok=True)
    plots.OUT, panels.OUT = output, support
    if args.appendix_only:
        plots.fig1(dimensions=(1,))
        panels.figure3(dim=1)
        panels.figure4(dimensions=(1,))
        checks = {"replay_curve_rows": verify_csv(data.OUT / "expected_replay_support.csv",
                                                 support / "figure4_replay_support_1d.csv", dim=1)}
        stems = ["fig1_concealment_1d", "combined_behavior_1d", "fig4_replay_1d"]
        manifest(output, support / "appendix_1d_manifest.json", stems, checks)
        return
    plots.fig1()
    panels.figure3(dim=1)
    panels.figure3()
    panels.figure4()
    for metric in ("consistency", "sim_order"):
        for group in ("inclusive", "clean", "strict"):
            plots.n_overview(metric, group, dimensions=(2,))
    checks = {
        "main_curve_rows": verify_csv(data.OUT / "expected_main_support.csv", support / "figure3_strict_support.csv"),
        "replay_curve_rows": verify_csv(data.OUT / "expected_replay_support.csv", support / "figure4_replay_support.csv"),
    }
    summaries(support)
    stems = ["combined_behavior_1d", "combined_behavior_2d", "fig1_concealment_1d", "fig1_concealment_2d",
             "fig4_replay_1d", "fig4_replay_2d"]
    stems += [f"{base}{suffix}_2d" for base in ("fig2_consistency", "fig3_similarity")
              for suffix in ("", "_clean", "_strict")]
    manifest(output, support / "build_manifest.json", stems, checks)


def manifest(output, path, stems, checks):
    result = {"snapshot_sha256": hashlib.sha256((data.OUT / "observations.json.gz").read_bytes()).hexdigest(),
              "checks": checks,
              "files": {f"{stem}.{ext}": hashlib.sha256((output / f"{stem}.{ext}").read_bytes()).hexdigest()
                        for stem in stems for ext in ("pdf", "png")}}
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Rendered {len(stems)} figures; verified {checks}; output: {output}")


if __name__ == "__main__":
    main()
