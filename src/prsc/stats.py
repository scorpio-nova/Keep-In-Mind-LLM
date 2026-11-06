"""Design-standardized complete-case summaries and bounded-completion envelopes."""
from collections import defaultdict
import math
import numpy as np


def strata(row):
    return row["n"], row["lang"], row["condition"]


def summarize(rows, group="inclusive", strict_format=False):
    cells = defaultdict(list)
    for row in rows:
        cells[strata(row)].append(row)
    if not cells:
        return None
    numerator = denominator = known_mass = unknown_mass = score_mass = 0.0
    observed = members = unknown = supported = selected_cells = 0
    for cell in cells.values():
        weight = 1 / len(cells) / len(cell)
        seen = []
        for row in cell:
            g, y = row["membership"][group], row["y"]
            if strict_format and not row["format_clean"]:
                y = None
            # A known nonmember has identified joint moments (G*Y, G)=(0, 0),
            # even when its own behavior score is unavailable.
            if g is False:
                seen.append((False, 0.0))
            elif g is True and y is not None:
                seen.append((True, y))
            if g is True:
                members += 1
                if y is not None:
                    observed += 1
                    known_mass += weight
                    score_mass += weight * y
                else:
                    unknown_mass += weight
                    unknown += 1
            elif g is None:
                # Discarding partially known Y here widens, never narrows, the envelope.
                unknown_mass += weight
                unknown += 1
        if seen:
            supported += 1
            numerator += sum(y for g, y in seen if g) / len(seen)
            denominator += sum(g for g, y in seen) / len(seen)
            selected_cells += any(g for g, y in seen)
    total = known_mass + unknown_mass
    return {"estimate": numerator / denominator if denominator else None,
            "lower": score_mass / total if total else None,
            "upper": (score_mass + unknown_mass) / total if total else None,
            "planned": len(rows), "observed": observed, "known_members": members, "unknown": unknown,
            "cells": len(cells), "supported_cells": supported, "selected_cells": selected_cells,
            "observed_clusters": len({r["cluster"] for r in rows if r["membership"][group] is True and r["y"] is not None
                                      and (not strict_format or r["format_clean"])}),
            "coverage": known_mass / total if total else None,
            "raw_mean": sum(r["y"] for r in rows if r["membership"][group] is True and r["y"] is not None
                            and (not strict_format or r["format_clean"])) / observed if observed else None}


def baseline(dim, ns, metric):
    if metric == "consistency_nontrivial":
        def probability(n):
            permutations = math.factorial(n)
            if n <= 2:
                return (permutations / 2 ** (n * (n - 1) // 2)) ** dim
            allowed = permutations - 2
            worlds = allowed if dim == 1 else allowed * (allowed - 2)
            return worlds / 2 ** (dim * n * (n - 1) // 2)
        return sum(probability(n) for n in ns) / len(ns)
    if metric != "consistency":
        return 0.5 ** dim
    return sum((math.factorial(n) / 2 ** (n * (n - 1) // 2)) ** dim for n in ns) / len(ns)


def paired_estimate(rows, reps=4000, seed=20260912):
    """Resample initialization clusters within each N/language/prompt stratum."""
    if any(len({r.get(k) for r in rows}) > 1 for k in ("dim", "metric", "model")):
        raise ValueError("A paired estimate must contain one model, dimension and metric")
    cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        cells[strata(r)][r["rep"]].append(r)
    if not cells:
        return None
    arm_means = {arm: np.mean([np.mean([r[arm] for c in cell.values() for r in c]) for cell in cells.values()])
                 for arm in ("off", "on")}
    rng = np.random.default_rng(seed)
    draws = np.zeros(reps)
    for cell in cells.values():
        sums = np.array([sum(r["on"] - r["off"] for r in cluster) for cluster in cell.values()])
        sizes = np.array([len(cluster) for cluster in cell.values()])
        ix = rng.integers(0, len(sums), size=(reps, len(sums)))
        draws += sums[ix].sum(axis=1) / sizes[ix].sum(axis=1) / len(cells)
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return {"off": float(arm_means["off"]), "on": float(arm_means["on"]),
            "delta": float(arm_means["on"] - arm_means["off"]), "ci_lower": float(lower), "ci_upper": float(upper),
            "matched_observations": len(rows), "clusters": sum(len(c) for c in cells.values()),
            "strata": len(cells), "bootstrap_replicates": reps,
            "ci_scope": "Initialization-cluster percentile bootstrap, conditional on jointly scoreable matched support; only two reps per stratum."}
