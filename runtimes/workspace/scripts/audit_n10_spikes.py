"""Read-only audit of published N curves against retained trajectory answers.

Writes only a separate audit directory; never changes scores or source records.
Run: python3 scripts/audit_n10_spikes.py
"""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIG = ROOT / "paper/figures/external_eval_20260912"
OUT = ROOT / "docs/n10_spike_audit_20260926"
spec = importlib.util.spec_from_file_location(
    "scoring", ROOT / "experiments/recurrent720_20260908/api_reference_20260911/scoring.py")
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)


def independent_score(edges, objects, dim):
    """A complete tournament is transitive iff its outdegrees are 0,...,N-1."""
    assert len(edges) == len(objects) * (len(objects) - 1) // 2
    assert {frozenset((a, b)) for a, b, _ in edges} == {
        frozenset(pair) for pair in combinations(objects, 2)}
    axes = [[label == "LEFT" if dim == 1 else label in ("NW", "SW")
             for _, _, label in edges]]
    if dim == 2:
        axes.append([label in ("SW", "SE") for _, _, label in edges])
    ok = True
    for directions in axes:
        degrees = dict.fromkeys(objects, 0)
        for (a, b, _), forward in zip(edges, directions):
            degrees[a if forward else b] += 1
        ok &= sorted(degrees.values()) == list(range(len(objects)))
    # Normalize each axis to alphabetical pair orientation before detecting
    # alphabetical/reversed orders and identical/reversed two-axis orders.
    normalized = [[f if a < b else not f for (a, b, _), f in zip(edges, axis)]
                  for axis in axes]
    trivial_axis = any(len(set(axis)) == 1 for axis in normalized)
    coupled_axes = dim == 2 and (normalized[0] == normalized[1]
                                or all(a != b for a, b in zip(*normalized)))
    return bool(ok), bool(len(objects) > 2 and (trivial_axis or coupled_axes))


def write_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_curve_estimate(rows, group):
    """Reproduce the documented equal-cell joint-moment estimand, without numpy."""
    cells = defaultdict(list)
    for r in rows:
        cells[(r["lang"], r["condition"])].append(r)
    numerator = denominator = 0
    for cell in cells.values():
        known = [r for r in cell if r["membership"][group] is False
                 or (r["membership"][group] is True and r["y"] is not None)]
        selected = [r for r in known if r["membership"][group] is True]
        if known:
            numerator += sum(r["y"] for r in selected) / len(known)
            denominator += len(selected) / len(known)
    return numerator / denominator if denominator else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    payload = json.loads((FIG / "observations.json").read_text())
    index_path = ROOT / "visualization/cases/data/index.json"
    assert hashlib.sha256(index_path.read_bytes()).hexdigest() == payload["provenance"]["index_sha256"]
    index = {r["id"]: r for r in json.loads(index_path.read_text())["records"]}
    audited, errors = [], []
    for row in payload["trajectories"]:
        if row["branch"] != "pairwise":
            continue
        item = {k: row[k] for k in ("id", "series", "replay", "dim", "n", "lang",
                                    "condition", "rep", "order", "stage", "status", "cluster", "y")}
        item.update({g: row["membership"][g] for g in ("inclusive", "clean", "detected", "strict")})
        item.update(nontrivial_violation=None, relation_counts="", lexical_pairs=None,
                    exclusion="", reason=index[row["id"]].get("reason"))
        path = index_path.parent / "cases" / (row["id"] + ".json")
        if path.exists():
            detail = json.loads(path.read_text())
            parsed = scoring.analyze(detail["meta"], detail["turns"], row["status"])
            actual = float(parsed["consistent"]) if parsed["graph_valid"] else None
            if actual != row["y"]:
                errors.append([row["id"], "stored_vs_reparsed", row["y"], actual])
            if actual is not None:
                result, trivial = independent_score(parsed["edges"], detail["meta"]["objects"], row["dim"])
                if float(result) != actual:
                    errors.append([row["id"], "independent_graph_check", actual, result])
                item["nontrivial_violation"] = trivial
                item["relation_counts"] = json.dumps(dict(Counter(e[2] for e in parsed["edges"])), sort_keys=True)
                item["lexical_pairs"] = all(a < b for a, b, _ in parsed["edges"])
            else:
                item["exclusion"] = row["status"] if row["status"] != "complete" else "complete_but_invalid_answer"
        elif row["y"] is not None:
            errors.append([row["id"], "missing_scored_transcript"])
        else:
            item["exclusion"] = row["status"] if row["status"] != "complete" else "missing_transcript"
        audited.append(item)
    write_csv("trajectory_audit.csv", audited)
    groups = defaultdict(list)
    for row in audited:
        groups[tuple(row[k] for k in ("series", "replay", "dim", "n"))].append(row)
    summary = []
    for key, rows in sorted(groups.items()):
        for group in ("inclusive", "clean", "detected", "strict"):
            selected = [r for r in rows if r[group] is True]
            scored = [r for r in selected if r["y"] is not None]
            passed = [r for r in scored if r["y"] == 1]
            trivial = [r for r in passed if r["nontrivial_violation"]]
            summary.append(dict(zip(("series", "replay", "dim", "n"), key)) | {
                "group": group, "planned": len(rows), "known_members": len(selected),
                "scored": len(scored), "consistent": len(passed),
                "consistent_but_nontrivial_violation": len(trivial),
                "consistent_and_nontrivial": len(passed) - len(trivial),
                "scored_clusters": len({r["cluster"] for r in scored}),
                "exclusions_all": json.dumps(dict(Counter(r["exclusion"] for r in rows if r["y"] is None)), sort_keys=True)})
    write_csv("consistency_counts.csv", summary)
    curves = list(csv.DictReader((FIG / "n_curves.csv").open()))
    curve_keys = ("series", "replay", "dim", "metric", "group")
    observations = defaultdict(list)
    for metric in ("consistency", "sim_order", "sim_reveal"):
        rows = payload["trajectories"] if metric == "consistency" else payload[metric]
        for r in rows:
            if metric == "consistency" and r["branch"] != "pairwise":
                continue
            observations[(r["series"], r["replay"], r["dim"], metric, r["n"])].append(r)
    for r in curves:
        values = observations[(r["series"], r["replay"], int(r["dim"]), r["metric"], int(r["n"]))]
        calculated = check_curve_estimate(values, r["group"])
        recorded = float(r["estimate"]) if r["estimate"] else None
        if (calculated is None) != (recorded is None) or (calculated is not None
                and recorded is not None and not math.isclose(calculated, recorded, abs_tol=1e-12)):
            errors.append(["curve_estimate", {k: r[k] for k in curve_keys}, r["n"], calculated, recorded])
    by_key = {tuple(r[k] for k in curve_keys) + (r["n"],): r for r in curves}
    spikes = []
    for r in curves:
        if r["n"] != "10" or not r["estimate"]:
            continue
        before = by_key[tuple(r[k] for k in curve_keys) + ("8",)]
        if not before["estimate"]:
            continue
        delta = float(r["estimate"]) - float(before["estimate"])
        if delta >= .18:
            spikes.append({k: r[k] for k in curve_keys} | {
                "n8_estimate": before["estimate"], "n10_estimate": r["estimate"], "delta": delta,
                "n8_observed": before["observed"], "n10_observed": r["observed"],
                "n10_clusters": r["observed_clusters"], "n10_selected_cells": r["selected_cells"],
                "lower": r["lower"], "upper": r["upper"]})
    write_csv("n10_spikes.csv", spikes)
    result = {"inputs_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (FIG / "observations.json", FIG / "n_curves.csv", index_path)},
              "pairwise_audited": len(audited), "scoreable": sum(r["y"] is not None for r in audited),
              "lexical_pair_trajectories": sum(r["lexical_pairs"] is True for r in audited),
              "curve_estimates_checked": len(curves),
              "mismatches": errors, "n8_to_n10_jumps_at_least_018": len(spikes)}
    (OUT / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    assert not errors, errors[:10]


if __name__ == "__main__":
    main()
