"""Verify and restore the anonymous evidence shards, without network or APIs."""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def iter_payloads(raw):
    """Read legacy Base64 or length-framed binary chunks from a gzip shard.

    V2 has a JSON header line, exactly chunk_bytes raw bytes, then one newline.
    The payload may contain arbitrary binary, JSON, newlines or UTF-8 splits.
    Per-chunk bounds keep malformed headers from requesting unbounded reads.
    """
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        while True:
            line = stream.readline(2 * 1024 * 1024 + 1)
            if not line:
                return
            if len(line) > 2 * 1024 * 1024 or not line.endswith(b"\n"):
                raise ValueError("Invalid evidence chunk header")
            record = json.loads(line)
            if "base64" in record:
                chunk = base64.b64decode(record["base64"], validate=True)
            else:
                length = record.get("chunk_bytes")
                if type(length) is not int or not 0 <= length <= 1024 * 1024:
                    raise ValueError("Invalid evidence chunk length")
                chunk = stream.read(length)
                if len(chunk) != length or stream.read(1) != b"\n":
                    raise ValueError("Truncated evidence chunk payload")
            yield record, chunk


def safe_path(root, name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError("Unsafe evidence path")
    target = root.joinpath(*path.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("Evidence path escapes destination")
    return target


def restore(root, destination=None, groups=None):
    registry = json.loads((root / "registry.json").read_text())
    inventory = {}
    for part in registry["inventory"].get("parts", [registry["inventory"]]):
        raw = safe_path(root, part["path"]).read_bytes()
        if sha(raw) != part["sha256"]:
            raise ValueError("Inventory integrity mismatch")
        for line in gzip.decompress(raw).splitlines():
            row = json.loads(line)
            if row["path"] in inventory:
                raise ValueError("Duplicate inventory path")
            inventory[row["path"]] = row
    if destination is not None:
        destination.mkdir(parents=True, exist_ok=False)
    counts = {"files": 0, "bytes": 0, "shards": 0}
    seen = set()
    for group in registry["groups"]:
        if groups and group["id"] not in groups:
            continue
        current = None
        group_start = counts["files"]
        digest = None
        size = 0
        next_part = 0
        stream = None
        def finish():
            nonlocal stream
            if current is None:
                return
            if stream:
                stream.close()
                stream = None
            if size != current["bytes"] or digest.hexdigest() != current["sha256"]:
                raise ValueError("Restored file integrity mismatch: " + current["path"])
            counts["files"] += 1
            counts["bytes"] += size
        for shard in group["shards"]:
            p = safe_path(root, shard["path"])
            raw = p.read_bytes()
            if len(raw) != shard["bytes"] or sha(raw) != shard["sha256"]:
                raise ValueError("Shard integrity mismatch: " + shard["path"])
            counts["shards"] += 1
            for record, chunk in iter_payloads(raw):
                key = record["path"]
                if current is None or key != current["path"]:
                    finish()
                    if key in seen:
                        raise ValueError("Duplicate evidence path: " + key)
                    seen.add(key)
                    entry = inventory.get(key)
                    if entry is None or entry["group"] != group["id"] or entry["sha256"] != record["sha256"] or entry["bytes"] != record["bytes"]:
                        raise ValueError("Evidence disagrees with inventory")
                    current = record
                    digest = hashlib.sha256()
                    size = next_part = 0
                    target = safe_path(destination or Path("."), key)
                    if destination is not None:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        stream = target.open("xb")
                if record["part"] != next_part:
                    raise ValueError("Missing or unordered evidence chunk")
                if (record["sha256"], record["bytes"]) != (current["sha256"], current["bytes"]):
                    raise ValueError("Inconsistent file metadata")
                digest.update(chunk)
                size += len(chunk)
                next_part += 1
                if stream:
                    stream.write(chunk)
        finish()
        if counts["files"] - group_start != group["files"]:
            raise ValueError("Evidence group count mismatch")
    if not groups and counts["files"] != registry["files"]:
        raise ValueError("Evidence file count mismatch")
    if not groups and seen != set(inventory):
        raise ValueError("Inventory contains unaccounted evidence")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify", "extract", "list"])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "data/evidence")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--group", action="append")
    args = parser.parse_args()
    registry = json.loads((args.root / "registry.json").read_text())
    if args.group and set(args.group) - {g["id"] for g in registry["groups"]}:
        parser.error("Unknown evidence group")
    if args.command == "list":
        for g in registry["groups"]:
            print(f'{g["id"]}: {g["files"]} files, {len(g["shards"])} shards')
    else:
        if args.command == "extract" and args.output is None:
            parser.error("extract requires --output (a NEW directory)")
        print(json.dumps(restore(args.root, args.output if args.command == "extract" else None, args.group)))


if __name__ == "__main__":
    main()
