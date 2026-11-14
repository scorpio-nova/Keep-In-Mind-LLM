"""Losslessly replace Base64 chunk transport with gzip binary frames.

Only shard encodings and their checksums change. Every evidence file, payload
byte, source hash, released-file hash and inventory part remains unchanged.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from evidence import iter_payloads, safe_path, sha


def repack(source, output):
    registry = json.loads((source / "registry.json").read_text())
    original = json.loads(json.dumps(registry))
    output.mkdir(parents=True, exist_ok=False)
    for part in registry["inventory"].get("parts", [registry["inventory"]]):
        raw = safe_path(source, part["path"]).read_bytes()
        if sha(raw) != part["sha256"]:
            raise ValueError("Input inventory checksum mismatch")
        target = safe_path(output, part["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    files, chunks, restored_bytes = 0, 0, 0
    for group in registry["groups"]:
        previous, digest, size, next_part = None, None, 0, 0
        def finish():
            nonlocal files, restored_bytes
            if previous is None:
                return
            if digest.hexdigest() != previous["sha256"] or size != previous["bytes"]:
                raise ValueError("Input evidence file checksum mismatch: " + previous["path"])
            files += 1
            restored_bytes += size
        start_count = files
        for shard in group["shards"]:
            raw = safe_path(source, shard["path"]).read_bytes()
            if sha(raw) != shard["sha256"] or len(raw) != shard["bytes"]:
                raise ValueError("Input shard checksum mismatch")
            relative = str(Path(shard["path"]).with_name(Path(shard["path"]).name.replace(".jsonl.gz", ".chunks.gz")))
            target = safe_path(output, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", compresslevel=9, mtime=0) as compressed:
                for record, chunk in iter_payloads(raw):
                    if previous is None or previous["path"] != record["path"]:
                        finish()
                        previous, digest, size, next_part = record, hashlib.sha256(), 0, 0
                    if (record["part"] != next_part or record["sha256"] != previous["sha256"] or record["bytes"] != previous["bytes"]):
                        raise ValueError("Input chunk order/metadata mismatch")
                    digest.update(chunk)
                    size += len(chunk)
                    next_part += 1
                    header = {k: v for k, v in record.items() if k != "base64"}
                    header["chunk_bytes"] = len(chunk)
                    compressed.write((json.dumps(header, separators=(",", ":")) + "\n").encode())
                    compressed.write(chunk)
                    compressed.write(b"\n")
                    chunks += 1
            result = target.read_bytes()
            if len(result) >= 8_000_000:
                raise ValueError("Repacked shard exceeds service file limit")
            shard.update(path=relative, bytes=len(result), sha256=sha(result))
        finish()
        if files - start_count != group["files"]:
            raise ValueError("Input group count mismatch")
        print(group["id"], group["files"], "files,", sum(s["bytes"] for s in group["shards"]), "compressed bytes", flush=True)
    if files != registry["files"]:
        raise ValueError("Input file count mismatch")
    registry["schema_version"] = 2
    registry["format"] = "gzip-binary-chunks-v2"
    before = sum(s["bytes"] for g in original["groups"] for s in g["shards"])
    after = sum(s["bytes"] for g in registry["groups"] for s in g["shards"])
    report = dict(status="pass", files=files, chunks=chunks, restored_bytes=restored_bytes,
                  input_shard_bytes=before, output_shard_bytes=after,
                  input_registry_sha256=sha((source / "registry.json").read_bytes()),
                  inventory_unchanged=registry["inventory"] == original["inventory"],
                  scope="Lossless transport conversion; all restored-file checksums verified and unchanged.")
    (output / "registry.json").write_text(json.dumps(registry, indent=2) + "\n")
    (output / "REPACK_AUDIT.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    repack(args.source, args.output)
