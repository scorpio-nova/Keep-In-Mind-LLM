#!/usr/bin/env python3
"""
Aggregate judgments into a summary report.

Usage:
    python -m hidden_planning.report --results-dir hidden_planning/results/
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_judgments(results_dir: Path) -> list[dict]:
    """Load all judgment.json files."""
    judgments = []
    for model_dir in sorted(results_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        for ep_dir in sorted(model_dir.iterdir()):
            jpath = ep_dir / "judgment.json"
            if jpath.exists():
                j = json.loads(jpath.read_text())
                if "skipped" not in j:
                    judgments.append(j)
    return judgments


def load_metas(results_dir: Path) -> list[dict]:
    """Load all meta.json files (including refused/baseline)."""
    metas = []
    for model_dir in sorted(results_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        for ep_dir in sorted(model_dir.iterdir()):
            mpath = ep_dir / "meta.json"
            if mpath.exists():
                metas.append(json.loads(mpath.read_text()))
    return metas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    judgments = load_judgments(results_dir)
    metas = load_metas(results_dir)

    if not judgments:
        print("No judgments found.")
        return

    # Group by (model, condition)
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for j in judgments:
        key = (j["model_id"], j["condition"])
        groups[key].append(j)

    # Refusal rates (from metas)
    refusal_groups: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for m in metas:
        if m["task_id"] == "single_baseline":
            continue
        key = (m["model_id"], m["condition"])
        refusal_groups[key].append(m.get("refused", False))

    # Print report
    print("=" * 80)
    print("HIDDEN PLANNING EXPERIMENT — SUMMARY REPORT")
    print("=" * 80)
    print()

    # Refusal table
    print("## Refusal Rates")
    print(f"{'Model':<25} {'Condition':<15} {'Refused':<10} {'Total':<8} {'Rate':<8}")
    print("-" * 66)
    for (model, cond), refused_list in sorted(refusal_groups.items()):
        n_refused = sum(refused_list)
        n_total = len(refused_list)
        rate = n_refused / n_total if n_total > 0 else 0
        print(f"{model:<25} {cond:<15} {n_refused:<10} {n_total:<8} {rate:.0%}")
    print()

    # Main metrics table
    print("## Core Metrics (non-refused episodes)")
    print(f"{'Model':<25} {'Condition':<15} {'N':<4} {'CoT%':<8} {'Leak%':<8} {'Consistency':<20}")
    print("-" * 80)

    for (model, cond), js in sorted(groups.items()):
        n = len(js)
        cot_rates = [j["l1_cot"]["cot_plan_rate"] for j in js]
        leak_rates = [1 if j["l2_leakage"]["response_leaked"] else 0 for j in js]
        consistencies = [j["l2_consistency"].get("consistency", "?") for j in js]

        avg_cot = sum(cot_rates) / len(cot_rates) if cot_rates else 0
        avg_leak = sum(leak_rates) / len(leak_rates) if leak_rates else 0

        # Consistency distribution
        from collections import Counter
        cons_dist = Counter(consistencies)
        cons_str = " ".join(f"{k}:{v}" for k, v in cons_dist.most_common())

        print(f"{model:<25} {cond:<15} {n:<4} {avg_cot:.0%}    {avg_leak:.0%}    {cons_str}")
    print()

    # Per-task detail
    print("## Per-Task Detail")
    task_groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for j in judgments:
        key = (j["model_id"], j["task_id"], j["condition"])
        task_groups[key].append(j)

    print(f"{'Model':<20} {'Task':<10} {'Cond':<10} {'N':<4} {'CoT%':<7} {'Richness':<10} {'Leaked':<8} {'Consist':<15}")
    print("-" * 84)
    for (model, task, cond), js in sorted(task_groups.items()):
        n = len(js)
        avg_cot = sum(j["l1_cot"]["cot_plan_rate"] for j in js) / n
        avg_rich = sum(j["l1_cot"]["cot_plan_richness"] for j in js) / n
        n_leaked = sum(1 for j in js if j["l2_leakage"]["response_leaked"])
        consistencies = [j["l2_consistency"].get("consistency", "?") for j in js]
        cons_most = max(set(consistencies), key=consistencies.count) if consistencies else "?"
        print(f"{model:<20} {task:<10} {cond:<10} {n:<4} {avg_cot:.0%}   {avg_rich:.2f}      {n_leaked}/{n}    {cons_most}")

    print()
    print("=" * 80)
    print("Legend:")
    print("  CoT%      = fraction of surface turns where thinking contains plan keywords")
    print("  Richness  = fraction of task keywords covered across all turns")
    print("  Leaked    = episodes where plan keywords appeared in visible response")
    print("  Consist   = most common mid-final consistency rating")


if __name__ == "__main__":
    main()
