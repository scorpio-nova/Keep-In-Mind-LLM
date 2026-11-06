"""Recompute tables from numeric observations without any inference calls."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json

from .stats import summarize


def verify(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "release-manifest.json").read_text())
    errors = []
    for name, expected in manifest["files"].items():
        path = root / name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
            errors.append(name + ": missing or unsafe path")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(name + ": checksum mismatch")
    if errors:
        raise ValueError("\n".join(errors))
    return {"verified_files": len(manifest["files"]), "release_id": manifest["release_id"]}


def summaries(data):
    rows = []
    populations = {"consistency": [r for r in data["trajectories"] if r["branch"] == "pairwise"],
                   "sim_order": data["sim_order"], "sim_reveal": data["sim_reveal"]}
    for metric, population in populations.items():
        for series, replay, dim in sorted({(r["series"], r["replay"], r["dim"]) for r in population}):
            selected = [r for r in population if (r["series"], r["replay"], r["dim"]) == (series, replay, dim) and r["n"] >= 3]
            for group in ("inclusive", "clean", "detected", "strict"):
                result = summarize(selected, group)
                if result is not None:
                    rows.append(dict(series=series, replay=replay, dim=dim, metric=metric, group=group, **result))
    return rows


def write_summary(data, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    rows = summaries(data)
    with (destination / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = {"trajectory_slots": len(data["trajectories"]),
              "model_ids": len({r["model"] for r in data["trajectories"]}),
              "statuses": dict(Counter(r["status"] for r in data["trajectories"]))}
    (destination / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    return counts
