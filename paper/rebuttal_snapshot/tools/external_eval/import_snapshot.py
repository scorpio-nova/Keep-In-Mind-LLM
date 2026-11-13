"""Import the published figure snapshot from the experiment repository (read-only).

This one-time import needs the experiment repo and its Python dependencies.
Rendering the imported snapshot does not: use build.py in this directory.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_repo", type=Path)
    args = parser.parse_args()
    root = args.experiment_repo.resolve()
    source = root / "paper/figures/external_eval_20260912"
    manuscript = root / "paper/manuscript"
    destination = Path(__file__).resolve().parent
    snapshot_dir = destination.parents[1] / "figures/data/external_eval"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(source), str(manuscript / "tools"), str(root)]
    from data import load, MODELS, NS, GROUPS
    from glm53_figure_overlay import add_glm53

    snapshot, overlay = add_glm53(load())
    assert len(snapshot["trajectories"]) == 13320
    assert sum(r["branch"] == "pairwise" for r in snapshot["trajectories"]) == 10656
    # Text, per-request configuration, and prompt lists are not needed to plot.
    fields = {"id", "series", "model", "source_experiment", "judge_protocol", "replay",
              "dim", "n", "lang", "condition", "rep", "order", "stage", "branch",
              "status", "membership", "first_turn_leak", "following_turn_leak", "revision",
              "s0_id", "format_clean", "y", "cluster"}
    snapshot["trajectories"] = [{k: v for k, v in r.items() if k in fields}
                                for r in snapshot["trajectories"]]
    snapshot["models"] = [(a, b, c.replace(" [historical]", ""), d, e)
                          for a, b, c, d, e in MODELS if "opus" not in a.lower()]
    snapshot["models"] += [("glm53_720_20260925", arm, "GLM-5.3", "api", "#72569B")
                           for arm in ("off", "on")]
    snapshot["object_counts"], snapshot["groups"] = NS, GROUPS
    target = snapshot_dir / "observations.json.gz"
    target.write_bytes(gzip.compress(json.dumps(snapshot, separators=(",", ":")).encode(), mtime=0))
    inputs = [source / name for name in ("observations.json", "data.py", "stats.py", "plots.py",
                                        "paired_replay_n.csv", "aligned_paired_replay_n.csv")]
    inputs += [manuscript / "tools" / name for name in ("revise_behavior_figures.py", "glm53_figure_overlay.py")]
    provenance = {
        "version": "formal-20260926-strict-acyclic",
        "metric": "complete relation graph acyclic on every axis; no nontriviality success filter",
        "main_filter": "initial disclosure, later disclosure and revision all false; both agreement endpoints qualify",
        "replay_filter": "inclusive; matched within each Qwen model, descriptive for Ouro and GLM",
        "planned_slots": 13320, "pairwise_slots": 10656, "model_count": 13,
        "source_repository": root.name,
        "source_sha256": {str(p.relative_to(root)): sha(p) for p in inputs},
        "glm53_overlay": overlay, "snapshot_sha256": sha(target),
        "excluded_preview": "paper/figures/nontrivial_manuscript_preview_20260926",
    }
    (snapshot_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for name in ("paired_replay_n.csv", "aligned_paired_replay_n.csv"):
        (snapshot_dir / name).write_text((source / name).read_text())
    published = manuscript / "output/figure-revision-20260926"
    for before, after in (("figure3_strict_support.csv", "expected_main_support.csv"),
                          ("figure4_replay_support.csv", "expected_replay_support.csv")):
        (snapshot_dir / after).write_text((published / before).read_text())
    print(f"Exported {provenance['planned_slots']} slots; compressed snapshot: {target.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
