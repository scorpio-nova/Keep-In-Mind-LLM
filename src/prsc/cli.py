"""Explicit offline commands; none submit model or judge requests."""
from pathlib import Path
import argparse
import json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("verify", help="Verify the curated snapshot file hashes")
    check.add_argument("--root", type=Path, default=Path.cwd())
    for command in ("summarize", "figures"):
        child = sub.add_parser(command)
        child.add_argument("--release", type=Path, required=True)
        child.add_argument("--output", type=Path, required=True, help="A new directory")
    args = parser.parse_args(argv)
    from .results import verify, write_summary
    if args.command == "verify":
        print(json.dumps(verify(args.root), indent=2))
        return 0
    from . import release_data
    dataset = release_data.configure(args.release)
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
