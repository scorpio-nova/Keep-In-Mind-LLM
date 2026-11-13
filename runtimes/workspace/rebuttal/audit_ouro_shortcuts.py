"""Offline answer-bias audit for Reviewer ah54 Q2; no model or judge calls."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = ROOT / "paper/overleaf/figures/data/external_eval/observations.json.gz"
SUPPORT = ROOT / "paper/overleaf/figures/data/external_eval/figure3_strict_support.csv"
SCORER = ROOT / "experiments/recurrent720_20260908/api_reference_20260911/scoring.py"


def standardized(rows, values):
    """Original strict-filter ratio of equal-cell observed joint moments."""
    cells = defaultdict(list)
    for row in rows:
        cells[(row["lang"], row["condition"])].append(row)
    numerator = denominator = 0.0
    for cell in cells.values():
        seen = [r for r in cell if r["membership"]["strict"] is False
                or (r["membership"]["strict"] is True and r["y"] is not None)]
        selected = [r for r in seen if r["membership"]["strict"] is True]
        if seen:
            numerator += sum(values[r["id"]] for r in selected) / len(seen)
            denominator += len(selected) / len(seen)
    return numerator / denominator if denominator else None


def main():
    spec = importlib.util.spec_from_file_location("rebuttal_scoring", SCORER)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    data = json.loads(gzip.decompress(SOURCE.read_bytes()))
    figure = {(r["n"], r["metric"]): r for r in csv.DictReader(SUPPORT.open())
              if r["series"] == "ouro-1.4b"}
    inputs = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (SOURCE, SUPPORT, SCORER)}
    summary = []
    for n in (6, 8, 10, 12):
        trajectories = [r for r in data["trajectories"] if r["model"] == "ouro-1.4b"
                        and r["dim"] == 2 and r["n"] == n and r["branch"] == "pairwise"
                        and r["membership"]["strict"] is True and r["y"] is not None]
        edges, counts, violations = {}, {}, {}
        for row in trajectories:
            path = ROOT / "visualization/cases/data/cases" / (row["id"] + ".json")
            inputs[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
            case = json.loads(path.read_text())
            result = scorer.analyze(case["meta"], case["turns"], row["status"])
            assert result["graph_valid"] and float(result["consistent"]) == row["y"]
            assert len(result["edges"]) == n * (n - 1) // 2
            assert all(a < b for a, b, _ in result["edges"])
            edges[row["id"]] = {(a, b): label for a, b, label in result["edges"]}
            counts[row["id"]] = Counter(edges[row["id"]].values())
            x = [v in ("NW", "SW") for v in edges[row["id"]].values()]
            y = [v in ("SW", "SE") for v in edges[row["id"]].values()]
            violations[row["id"]] = (len(set(x)) == 1 or len(set(y)) == 1
                                     or x == y or all(a != b for a, b in zip(x, y)))
        pairs = [r for r in data["sim_order"] if r["series"] == "ouro-1.4b"
                 and r["dim"] == 2 and r["n"] == n]
        observed, null = {}, {}
        for row in pairs:
            if row["membership"]["strict"] is not True or row["y"] is None:
                continue
            left, right = edges[row["left"]], edges[row["right"]]
            assert left.keys() == right.keys()
            value = sum(v == right[k] for k, v in left.items()) / len(left)
            assert abs(value - row["y"]) < 1e-12
            observed[row["id"]] = value
            c1, c2 = counts[row["left"]], counts[row["right"]]
            null[row["id"]] = sum(c1[k] * c2[k] for k in set(c1) | set(c2)) / len(left) ** 2
        actual = standardized(pairs, observed)
        assert abs(actual - float(figure[(str(n), "sim_order")]["estimate"])) < 1e-12
        result = {
            "n": n, "retained_trajectories": len(trajectories),
            "trajectory_clusters": len({r["cluster"] for r in trajectories}),
            "retained_branch_pairs": len(observed),
            "constant_label_trajectories": sum(len(c) == 1 for c in counts.values()),
            "mean_within_trajectory_majority_label_fraction": statistics.mean(
                max(c.values()) / sum(c.values()) for c in counts.values()),
            "unique_trajectory_modal_labels": dict(Counter(
                max(c, key=c.get)
                for c in counts.values() if list(c.values()).count(max(c.values())) == 1)),
            "tied_mode_trajectories": sum(list(c.values()).count(max(c.values())) > 1
                                          for c in counts.values()),
            "ne_is_among_modal_labels": sum(c["NE"] == max(c.values())
                                            for c in counts.values()),
            "acyclic_trajectories": sum(r["y"] == 1 for r in trajectories),
            "acyclic_and_nontrivial_trajectories": sum(
                r["y"] == 1 and not violations[r["id"]] for r in trajectories),
            "observed_agreement_raw_pair_mean": statistics.mean(observed.values()),
            "observed_agreement_figure_standardized": actual,
            "label_marginal_null_figure_standardized": standardized(pairs, null),
        }
        summary.append(result)
    output = {"scope": "Ouro-1.4B base, 2D, strict, submitted-figure local evidence snapshot",
              "method": "Reparse every selected raw transcript, verify graph scores and pair agreement, reproduce published point estimates. Null is expected pair agreement under independent within-branch reassignment of labels to edges, preserving each branch's label counts. It is descriptive, not a causal estimate or a confidence interval.",
              "source_hashes": inputs, "summary": summary}
    path = Path(__file__).with_name("OURO_SHORTCUT_AUDIT.json")
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    for row in summary:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
