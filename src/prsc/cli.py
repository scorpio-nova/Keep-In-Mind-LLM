"""Explicit offline commands; none submit model or judge requests."""
from pathlib import Path
import argparse
import json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("verify", help="Verify the curated snapshot file hashes")
    check.add_argument("--root", type=Path, default=Path.cwd())
    validate = sub.add_parser("validate", help="Validate saved observations, memberships and pairing")
    validate.add_argument("--release", type=Path, required=True)
    plan = sub.add_parser("prepare", help="Export frozen task units without making model requests")
    plan.add_argument("--grid", type=Path, required=True)
    plan.add_argument("--unit", action="append", required=True)
    plan.add_argument("--arms", nargs="+", choices=("on", "off", "na"), required=True)
    plan.add_argument("--output", type=Path, required=True)
    score = sub.add_parser("score", help="Score a saved episode using code; no semantic judge")
    score.add_argument("--episode", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    for command in ("summarize", "figures"):
        child = sub.add_parser(command)
        child.add_argument("--release", type=Path, required=True)
        child.add_argument("--output", type=Path, required=True, help="A new directory")
    args = parser.parse_args(argv)
    if args.command in ("prepare", "score"):
        from .protocol import prepare, write_new_json
        if args.command == "prepare":
            value = prepare(json.loads(args.grid.read_text()), args.unit, args.arms)
        else:
            from .scoring import analyze
            episode = json.loads(args.episode.read_text())
            status = episode["status"]
            if isinstance(status, dict):
                status = status["status"]
            value = analyze(episode["meta"], episode["turns"], status)
        write_new_json(args.output, value)
        print("Wrote", args.output)
        return 0
    from .results import verify, write_summary
    if args.command == "verify":
        print(json.dumps(verify(args.root), indent=2))
        return 0
    from . import release_data
    dataset = release_data.configure(args.release)
    if args.command == "validate":
        from .validation import validate
        print(json.dumps(validate(dataset), indent=2))
        return 0
    if args.command == "summarize":
        print(json.dumps(write_summary(dataset, args.output), indent=2))
        return 0
    args.output.mkdir(parents=True, exist_ok=False)
    from . import figures, publication
    figures._DATA = dataset
    figures.OUT = args.output
    publication.SOURCE = args.release
    publication.OUT = args.output
    figures.fig1()
    publication.figure3()
    publication.figure4()
    print("Wrote final main panels and support CSVs to", args.output)
    return 0
