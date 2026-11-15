"""Check bundled weights or evaluate prepared features with frozen probes."""
import argparse
import json
from pathlib import Path

import numpy as np

from .data import QueryBatch, load_dataset
from .pretrained import DATASETS, load_pretrained, probe_for_dataset
from .probe import SlotProbe
from .statistics import evaluate


def check_models():
    """Exercise both actual checkpoints on synthetic inputs, without fitting."""
    models = {}
    for dimension in (1, 2):
        probe = load_pretrained(dimension)
        batch = QueryBatch(np.random.default_rng(2026).normal(size=(2, 5120)),
                           [0, 1], [1, 0], ["smoke"] * 2, ["smoke-t0"] * 2)
        result = probe.predict(batch)
        models[f"{dimension}d"] = dict(status="ok", model_id=probe.fit_info["model_id"],
                                       basis_shape=list(probe.basis.shape),
                                       weights_shape=list(probe.weights.shape),
                                       synthetic_predictions=result.labels.tolist())
    return dict(check="bundled_weights_and_synthetic_inference", models=models,
                note="Synthetic inputs check loading and inference, not real-data accuracy.")


def evaluate_features(features, *, split="test", weights=None):
    """Read prepared means and report accuracy; fitting is never invoked."""
    folder = Path(features)
    metadata = json.loads((folder / "features.json").read_text(encoding="utf-8"))
    dataset = metadata.get("dataset")
    if dataset not in DATASETS:
        raise ValueError(f"features.json dataset must be one of {DATASETS}")
    if any(type(metadata.get(key)) is not int or metadata[key] != value
           for key, value in {"layer": 35, "window_size": 4, "hidden_size": 5120}.items()):
        raise ValueError("Expected L35 / W4 / hidden_size=5120 prepared features")
    probe = probe_for_dataset(dataset) if weights is None else SlotProbe.load(weights)
    expected_dimension = 2 if dataset == "original/2d" else 1
    if (probe.dimension, probe.hidden_size, probe.layer, probe.window_size) != (expected_dimension, 5120, 35, 4):
        raise ValueError("Model axes, hidden size, layer, or window size do not match the dataset")
    means_path, queries_path = folder / split / "means.npy", folder / split / "queries.json"
    batch = load_dataset(means_path, queries_path)
    prediction = probe.predict(batch)
    rows = json.loads(queries_path.read_text(encoding="utf-8"))
    predictions = []
    for i, row in enumerate(rows):
        item = {key: row[key] for key in ("sample_id", "call_id", "query_id", "trajectory_id",
                                         "a_slot", "b_slot", "label") if key in row}
        item.update(prediction=str(prediction.labels[i]), scores=prediction.scores[i].tolist())
        predictions.append(item)
    report = dict(dataset=dataset, split=split,
                  weights="bundled_original" if weights is None else str(weights),
                  model_id=probe.fit_info.get("model_id", "custom"),
                  label_reference="explicit_layout" if dataset.startswith("positive_control/") else "model_answer",
                  evaluation_axes=["x", "y"][:probe.dimension], metrics=evaluate(batch, prediction))
    if dataset.startswith("positive_control/") and weights is None:
        report["evaluation_mode"] = "frozen_original_probe_transfer"
    return report, predictions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("check", help="Verify both bundled weights and run synthetic inference")
    evaluate_parser = commands.add_parser("evaluate", help="Evaluate prepared data using bundled weights")
    evaluate_parser.add_argument("--features", type=Path, required=True,
                                 help="Output directory from examples/prepare_features.py")
    evaluate_parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    evaluate_parser.add_argument("--weights", type=Path, help="Optional custom NPZ; default: bundled original probe")
    evaluate_parser.add_argument("--output", type=Path, help="Optional new JSON file with metrics and predictions")
    args = parser.parse_args(argv)
    try:
        if args.command in (None, "check"):
            report = check_models()
        else:
            if args.output is not None and args.output.exists():
                raise FileExistsError(f"Output already exists: {args.output}")
            report, predictions = evaluate_features(args.features, split=args.split, weights=args.weights)
            if args.output is not None:
                with args.output.open("x", encoding="utf-8") as stream:
                    json.dump(dict(**report, predictions=predictions), stream,
                              ensure_ascii=False, indent=2, allow_nan=False)
                    stream.write("\n")
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
