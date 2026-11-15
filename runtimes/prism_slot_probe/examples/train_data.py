"""Fit one fixed shared-slot configuration using the bundled real datasets."""
import argparse
import json
from pathlib import Path

import numpy as np

from prism_slot_probe import evaluate, fit_probe, load_dataset, load_pretrained, validate_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True,
                        choices=["original/1d", "original/2d",
                                 "positive_control/1d", "positive_control/2d"])
    parser.add_argument("--output", type=Path, required=True, help="New model NPZ path")
    parser.add_argument("--features", type=Path, required=True,
                        help="Dataset directory produced by prepare_features.py")
    parser.add_argument("--basis", type=Path, help="Optional U.npy; default: matching bundled original U")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output already exists; choose a new path")
    root = Path(__file__).resolve().parents[1] / "data"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["datasets"][args.dataset]
    prepared = json.loads((args.features / "features.json").read_text(encoding="utf-8"))
    expected = {"dataset": args.dataset, "layer": 35, "window_size": 4, "hidden_size": 5120}
    if any(prepared.get(key) != value for key, value in expected.items()):
        parser.error("--features metadata does not match the requested dataset/L35/W4")
    batches = {}
    for split in ("train", "validation", "test"):
        folder = args.features / split
        if (folder / "queries.json").read_bytes() != (root / args.dataset / split / "queries.json").read_bytes():
            parser.error(f"{split}/queries.json differs from the bundled query order/labels")
        batches[split] = load_dataset(folder / "means.npy", folder / "queries.json")
    validate_splits(**batches)
    basis = (load_pretrained(config["scene_dimension"]).basis if args.basis is None
             else np.load(args.basis, allow_pickle=False))
    probe = fit_probe(batches["train"], basis,
                      dimension=config["probe_dimension"],
                      regularization=config["regularization"], n_slots=12)
    probe.save(args.output)
    report = {"dataset": args.dataset, "scene_dimension": config["scene_dimension"],
              "probe_dimension": config["probe_dimension"],
              "label_reference": config["label_reference"]}
    for split in ("validation", "test"):
        report[split] = evaluate(batches[split], probe.predict(batches[split]))
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
