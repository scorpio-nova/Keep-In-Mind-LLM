"""CPU-only command line interface for portable PRISM readouts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from .artifacts import export_bundle, load_bundle, load_pretrained


def _reject_constant(value: str):
    raise ValueError(f"Non-finite JSON value is not allowed: {value}")


def _queries(path: Path, input_kind: str) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        rows = json.load(stream, parse_constant=_reject_constant)
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("queries must be a JSON list of objects")
    required = ("a_slot", "b_slot", "answer_position") if input_kind == "sequence" else ("a_slot", "b_slot")
    for index, row in enumerate(rows):
        for field in required:
            if field not in row or isinstance(row[field], bool) or not isinstance(row[field], int):
                raise ValueError(f"Query {index}: {field} must be an integer")
    return rows


def _predict(args) -> None:
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite prediction file: {args.output}")
    if args.bundle is not None and args.root is not None:
        raise ValueError("--root is only used with --dimension, not --bundle")
    if args.input_kind != "sequence" and args.hidden_offset != 0:
        raise ValueError("--hidden-offset is only valid for sequence input")
    reader = load_bundle(args.bundle) if args.bundle is not None else load_pretrained(args.dimension, args.root)
    rows = _queries(args.queries, args.input_kind)
    hidden = np.load(args.hidden, allow_pickle=False, mmap_mode="r")
    if not isinstance(hidden, np.ndarray):
        if hasattr(hidden, "close"):
            hidden.close()
        raise ValueError("--hidden must be one NPY array, not an NPZ archive")
    a_slots = np.asarray([row["a_slot"] for row in rows], dtype=np.int64)
    b_slots = np.asarray([row["b_slot"] for row in rows], dtype=np.int64)
    if args.input_kind == "sequence":
        answer_positions = np.asarray([row["answer_position"] for row in rows], dtype=np.int64)
        result = reader.read_hidden(hidden, answer_positions, a_slots, b_slots, hidden_offset=args.hidden_offset)
    elif args.input_kind == "windows":
        result = reader.read_windows(hidden, a_slots, b_slots)
    else:
        result = reader.read_means(hidden, a_slots, b_slots)
    predictions = []
    for index, row in enumerate(rows):
        output = {
            "a_slot": row["a_slot"], "b_slot": row["b_slot"],
            "score_x": float(result.scores[index, 0]),
            "prediction": str(result.labels[index]),
        }
        if reader.dimension == 2:
            output["score_y"] = float(result.scores[index, 1])
        if "query_id" in row:
            output["query_id"] = row["query_id"]
        if args.input_kind == "sequence":
            output["answer_position"] = row["answer_position"]
        predictions.append(output)
    # Serialize before opening the output: invalid values cannot leave a
    # truncated file behind, and exclusive creation protects against races.
    text = json.dumps(predictions, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export or apply frozen PRISM 1D/2D relation readouts (NumPy only).")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Export archived basis and weights to a new portable bundle")
    export.add_argument("--dimension", type=int, choices=(1, 2), required=True)
    export.add_argument("--root", type=Path, help="PRISM checkout containing the archived outputs")
    export.add_argument("--output", type=Path, required=True, help="New bundle directory; existing directories are refused")
    predict = commands.add_parser("predict", help="Read saved hidden arrays without loading the language model")
    source = predict.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle", type=Path)
    source.add_argument("--dimension", type=int, choices=(1, 2))
    predict.add_argument("--root", type=Path, help="PRISM checkout, when using --dimension")
    predict.add_argument("--hidden", type=Path, required=True, help="NPY float hidden states or uint16 BF16 bits")
    predict.add_argument("--queries", type=Path, required=True, help="JSON list with a_slot/b_slot and sequence answer_position")
    predict.add_argument("--input-kind", choices=("sequence", "windows", "means"), default="sequence")
    predict.add_argument("--hidden-offset", type=int, default=0, help="Global token index of the first sequence row")
    predict.add_argument("--output", type=Path, required=True, help="New predictions JSON file")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            reader = load_pretrained(args.dimension, args.root)
            export_bundle(reader, args.output)
        else:
            _predict(args)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
