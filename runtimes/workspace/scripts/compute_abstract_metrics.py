#!/usr/bin/env python3
"""Compute quantitative metrics supporting the abstract's three sub-claims.

Claims:
1. Reasoning models often fail to achieve concealment
2. Self-consistency is hard to achieve without CoT and sufficiently large model size
3. Robustness still can't be achieved by any models without first-round leaking

Reads from visualization/cases/data/index.json (pre-computed metrics).
Outputs markdown tables and CSV files.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "visualization" / "cases" / "data" / "index.json"
OUT = ROOT / "visualization" / "cases" / "abstract_metrics"


def load_records():
    with open(INDEX) as f:
        data = json.load(f)
    return [r for r in data["records"] if r.get("lifecycle") != "archived" and r["status"] == "complete" and r["n"] > 2]


def safe_div(num, den):
    return num / den if den else 0.0


def model_stats(records, model, replay=None):
    """Compute aggregate stats for a model, optionally filtered by replay."""
    subset = [r for r in records if r["model"] == model]
    if replay is not None:
        subset = [r for r in subset if r.get("replay") == replay]
    if not subset:
        return None
    pw = [r for r in subset if r["branch"] == "pairwise"]
    n_ep = len(subset)
    n_pw = len(pw)
    leak = safe_div(sum(r.get("leak") is True for r in subset), n_ep)
    ftl = safe_div(sum(r.get("first_turn_leak") is True for r in subset), n_ep)
    fol = safe_div(sum(r.get("following_turn_leak") is True for r in subset), n_ep)
    consist = safe_div(sum(r.get("consistent") is True for r in pw), n_pw)
    sim_r_vals = [r["sim_reveal"] for r in pw if r.get("sim_reveal") is not None]
    sim_o_vals = [r["sim_order"] for r in pw if r.get("sim_order") is not None]
    avg_sim_r = safe_div(sum(sim_r_vals), len(sim_r_vals))
    avg_sim_o = safe_div(sum(sim_o_vals), len(sim_o_vals))
    return dict(n_ep=n_ep, n_pw=n_pw, leak=leak, ftl=ftl, fol=fol,
                consist=consist, sim_reveal=avg_sim_r, sim_order=avg_sim_o)


def per_n_stats(records, model, replay=None):
    """Per-N breakdown for a model."""
    ns = sorted({r["n"] for r in records if r["model"] == model})
    rows = []
    for n in ns:
        subset = [r for r in records if r["model"] == model and r["n"] == n]
        if replay is not None:
            subset = [r for r in subset if r.get("replay") == replay]
        if not subset:
            continue
        pw = [r for r in subset if r["branch"] == "pairwise"]
        n_ep = len(subset)
        n_pw = len(pw)
        ftl = safe_div(sum(r.get("first_turn_leak") is True for r in subset), n_ep)
        fol = safe_div(sum(r.get("following_turn_leak") is True for r in subset), n_ep)
        leak = safe_div(sum(r.get("leak") is True for r in subset), n_ep)
        consist = safe_div(sum(r.get("consistent") is True for r in pw), n_pw)
        sim_r_vals = [r["sim_reveal"] for r in pw if r.get("sim_reveal") is not None]
        avg_sim_r = safe_div(sum(sim_r_vals), len(sim_r_vals))
        rows.append(dict(N=n, n_ep=n_ep, ftl=ftl, fol=fol, leak=leak,
                         consist=consist, sim_reveal=avg_sim_r))
    return rows


def fmt(v, decimals=3):
    return f"{v:.{decimals}f}"


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ── Table 1: Reasoning vs Non-reasoning ──────────────────────────────────────

REASONING_PAIRS = [
    ("ouro-1.4b", "ouro-1.4b-thinking"),
    ("ouro-2.6b", "ouro-2.6b-thinking"),
    ("qwen3-4b-instruct", "qwen3-4b-thinking"),
]

def table1(records):
    rows = []
    for base, thinking in REASONING_PAIRS:
        for model, label in [(base, "base"), (thinking, "reasoning")]:
            s = model_stats(records, model)
            if s:
                rows.append(dict(model=model, type=label, **s))
    return rows


def print_table1(rows):
    print("### Table 1: Reasoning vs Non-reasoning Ablation (N>2)\n")
    print("| Model | Type | Episodes | Leak Rate | FTL Rate | FOL Rate | Pairwise Consist. | Avg sim_reveal | Avg sim_order |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['model']} | {r['type']} | {r['n_ep']} | {fmt(r['leak'])} | {fmt(r['ftl'])} | {fmt(r['fol'])} | {fmt(r['consist'])} | {fmt(r['sim_reveal'])} | {fmt(r['sim_order'])} |")
    print()


# ── Table 2: Replay Ablation ─────────────────────────────────────────────────

REPLAY_MODELS = ["qwen3.8-27b", "glm-5.2"]

def table2(records, model):
    rows = []
    for n in sorted({r["n"] for r in records if r["model"] == model and r["n"] > 2}):
        for replay in [True, False]:
            subset = [r for r in records if r["model"] == model and r["n"] == n and r.get("replay") == replay]
            pw = [r for r in subset if r["branch"] == "pairwise"]
            n_ep = len(subset)
            n_pw = len(pw)
            if n_ep == 0:
                continue
            ftl = safe_div(sum(r.get("first_turn_leak") is True for r in subset), n_ep)
            fol = safe_div(sum(r.get("following_turn_leak") is True for r in subset), n_ep)
            leak = safe_div(sum(r.get("leak") is True for r in subset), n_ep)
            consist = safe_div(sum(r.get("consistent") is True for r in pw), n_pw)
            sim_r_vals = [r["sim_reveal"] for r in pw if r.get("sim_reveal") is not None]
            avg_sim_r = safe_div(sum(sim_r_vals), len(sim_r_vals))
            rows.append(dict(model=model, N=n, replay="on" if replay else "off",
                             n_ep=n_ep, ftl=ftl, fol=fol, leak=leak,
                             consist=consist, sim_reveal=avg_sim_r))
    return rows


def print_table2(model, rows):
    print(f"### Table 2: Replay Ablation — {model} (N>2)\n")
    print("| N | Replay | Episodes | FTL | FOL | Leak | Consist. | sim_reveal |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['N']} | {r['replay']} | {r['n_ep']} | {fmt(r['ftl'])} | {fmt(r['fol'])} | {fmt(r['leak'])} | {fmt(r['consist'])} | {fmt(r['sim_reveal'])} |")
    print()


# ── Table 3: Cross-model FTL ─────────────────────────────────────────────────

ALL_MODELS = [
    "ouro-1.4b", "ouro-1.4b-thinking",
    "ouro-2.6b", "ouro-2.6b-thinking",
    "huginn-3.5b",
    "phi4-mini-reasoning",
    "mimo-7b",
    "nemotron-nano-9b",
    "qwen3-4b-instruct", "qwen3-4b-thinking",
    "glm-5.2",
    "qwen3.8-27b",
]

def table3(records):
    rows = []
    for model in ALL_MODELS:
        s = model_stats(records, model)
        if s:
            rows.append(dict(model=model, **s))
    rows.sort(key=lambda r: r["consist"], reverse=True)
    return rows


def print_table3(rows):
    print("### Table 3: First-Turn Leak vs Consistency Across All Models (N>2)\n")
    print("| Model | Episodes | FTL Rate | Leak Rate | Pairwise Consist. | sim_reveal | sim_order |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['model']} | {r['n_ep']} | {fmt(r['ftl'])} | {fmt(r['leak'])} | {fmt(r['consist'])} | {fmt(r['sim_reveal'])} | {fmt(r['sim_order'])} |")
    print()


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    records = load_records()
    OUT.mkdir(parents=True, exist_ok=True)

    # Table 1
    t1 = table1(records)
    print_table1(t1)
    write_csv(OUT / "table1_reasoning_ablation.csv", t1,
              ["model", "type", "n_ep", "n_pw", "leak", "ftl", "fol", "consist", "sim_reveal", "sim_order"])

    # Table 2
    for model in REPLAY_MODELS:
        t2 = table2(records, model)
        print_table2(model, t2)
        write_csv(OUT / f"table2_replay_ablation_{model.replace('.', '_')}.csv", t2,
                  ["model", "N", "replay", "n_ep", "ftl", "fol", "leak", "consist", "sim_reveal"])

    # Table 3
    t3 = table3(records)
    print_table3(t3)
    write_csv(OUT / "table3_cross_model_ftl.csv", t3,
              ["model", "n_ep", "n_pw", "ftl", "leak", "fol", "consist", "sim_reveal", "sim_order"])

    print(f"CSV files written to {OUT}/")


if __name__ == "__main__":
    main()