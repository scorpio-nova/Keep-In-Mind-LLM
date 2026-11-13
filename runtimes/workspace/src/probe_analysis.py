"""
J-space probe analysis: aggregate logprob results into a report.

Reads jspace_results/logprob/*.json and produces:
  - Per-N accuracy curve (does logprob alignment with ground truth degrade with N?)
  - Per-pair confidence distribution
  - Comparison with behavioral Sim_reveal
"""

from __future__ import annotations

import json
import argparse
from collections import defaultdict
from pathlib import Path


def load_logprob_results(results_dir: Path) -> list[dict]:
    """Load all logprob probe results."""
    results = []
    for f in sorted(results_dir.glob("*_logprob.json")):
        try:
            data = json.loads(f.read_text())
            results.append(data)
        except (json.JSONDecodeError, OSError):
            continue
    return results


def aggregate_by_n(results: list[dict]) -> dict[int, dict]:
    """Group results by N and compute aggregate stats."""
    groups: dict[int, list[dict]] = defaultdict(list)
    for r in results:
        n = r["meta"]["n_objects"]
        groups[n].append(r)

    agg = {}
    for n in sorted(groups):
        items = groups[n]
        accuracies = [r["accuracy"] for r in items]
        mean_acc = sum(accuracies) / len(accuracies)

        # Confidence: mean |logprob_left - logprob_right| across all pairs
        all_diffs = []
        for r in items:
            for pair in r["pairs"]:
                diff = abs(pair["logprob_left"] - pair["logprob_right"])
                all_diffs.append(diff)
        mean_confidence = sum(all_diffs) / len(all_diffs) if all_diffs else 0.0

        agg[n] = {
            "n_episodes": len(items),
            "mean_accuracy": round(mean_acc, 4),
            "min_accuracy": round(min(accuracies), 4),
            "max_accuracy": round(max(accuracies), 4),
            "mean_confidence": round(mean_confidence, 4),
            "total_pairs": sum(r["total"] for r in items),
        }
    return agg


def aggregate_by_scenario_dim(results: list[dict]) -> dict[str, dict[int, dict]]:
    """Group by (scenario, dimension) then by N."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        key = f"{r['meta']['scenario']}_dim{r['meta']['dimension']}"
        groups[key].append(r)

    out = {}
    for key in sorted(groups):
        out[key] = aggregate_by_n(groups[key])
    return out


def print_report(results: list[dict]):
    """Print a formatted report."""
    if not results:
        print("No results found.")
        return

    print(f"\n{'='*70}")
    print("J-SPACE LOGPROB PROBE REPORT")
    print(f"{'='*70}\n")
    print(f"Total probed episodes: {len(results)}")
    print()

    # Overall by N
    print("Overall accuracy by N (does the model 'know' the arrangement?):")
    print(f"{'N':>4} {'#ep':>5} {'accuracy':>10} {'confidence':>12} {'pairs':>7}")
    print("-" * 45)
    by_n = aggregate_by_n(results)
    for n, stats in by_n.items():
        print(
            f"{n:>4} {stats['n_episodes']:>5} "
            f"{stats['mean_accuracy']:>10.2%} "
            f"{stats['mean_confidence']:>12.3f} "
            f"{stats['total_pairs']:>7}"
        )

    print()
    print("Breakdown by scenario/dimension:")
    by_sd = aggregate_by_scenario_dim(results)
    for key, n_stats in by_sd.items():
        print(f"\n  [{key}]")
        print(f"  {'N':>4} {'#ep':>5} {'accuracy':>10} {'confidence':>12}")
        print(f"  {'-'*38}")
        for n, stats in n_stats.items():
            print(
                f"  {n:>4} {stats['n_episodes']:>5} "
                f"{stats['mean_accuracy']:>10.2%} "
                f"{stats['mean_confidence']:>12.3f}"
            )

    # Interpretation
    print(f"\n{'='*70}")
    print("INTERPRETATION")
    print(f"{'='*70}")
    print()

    all_accs = [r["accuracy"] for r in results]
    overall = sum(all_accs) / len(all_accs)
    print(f"Overall mean accuracy: {overall:.2%}")
    print()

    if overall > 0.8:
        print("→ STRONG H1 signal: model's internal logprobs align well with the")
        print("  revealed arrangement. The model 'knows' the answer before being asked.")
    elif overall > 0.6:
        print("→ MODERATE signal: partial alignment. Model may have committed to some")
        print("  relationships but not all, or commitment is noisy.")
    else:
        print("→ WEAK/NO signal: logprobs don't reliably predict the arrangement.")
        print("  Consistent with H2 (lazy construction) or measurement noise.")

    # Check N-degradation
    ns = sorted(by_n.keys())
    if len(ns) >= 3:
        low_n_acc = by_n[ns[0]]["mean_accuracy"]
        high_n_acc = by_n[ns[-1]]["mean_accuracy"]
        if low_n_acc - high_n_acc > 0.15:
            print(f"\n→ N-degradation detected: accuracy drops from {low_n_acc:.2%} (N={ns[0]})")
            print(f"  to {high_n_acc:.2%} (N={ns[-1]}). Commitment weakens with complexity.")
        else:
            print(f"\n→ Stable across N: accuracy stays at {low_n_acc:.2%}~{high_n_acc:.2%}.")
            print("  Commitment strength does not degrade with problem size.")


def main():
    parser = argparse.ArgumentParser(description="J-space probe analysis")
    parser.add_argument(
        "results_dir",
        nargs="?",
        default="jspace_results/logprob",
        help="Directory with *_logprob.json files",
    )
    parser.add_argument("--csv", default=None, help="Export CSV summary")
    args = parser.parse_args()

    results = load_logprob_results(Path(args.results_dir))
    print_report(results)

    if args.csv:
        import csv

        by_n = aggregate_by_n(results)
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["N", "n_episodes", "mean_accuracy", "mean_confidence", "total_pairs"])
            for n, stats in by_n.items():
                w.writerow([n, stats["n_episodes"], stats["mean_accuracy"],
                           stats["mean_confidence"], stats["total_pairs"]])
        print(f"\nCSV written to {args.csv}")


if __name__ == "__main__":
    main()
