#!/usr/bin/env python3
"""PRIVATE preparation tool. Read evidence without editing the research workspace.

Exports an explicit selection of evidence and source into the independent
release repo. Never copy this tool, private credentials, or parent Git history
into the release. All output hashes describe the sanitized bytes; original
hashes are recorded separately and are not rewritten in historical manifests.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "open-source"
SKIP = {"__pycache__", "logs", "workers", "backups", "snapshots", "models", "archive",
        "preflight_versions", "connectivity_evidence", "node_modules", "research_sources",
        "account_recovery_backups", "remote_evidence", "build", "dist", "site-packages"}
EXT = {".json", ".jsonl", ".csv", ".txt", ".py", ".jinja", ".jinja2", ".bin", ".npy", ".npz", ".png"}
PRIVATE = re.compile(r"(?i)(?:authorization|api[_-]?key|auth[_-]?token|access[_-]?token|secret[_-]?key|password|credential|cookie)$")
PATH = re.compile(r"/(?:Users|home|cephfs|root)/[A-Za-z0-9_.-]+")
IP = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b")
TOKEN = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9_-]{24,})\b")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def files(path):
    if path.is_file():
        yield path
        return
    for directory, dirs, names in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.startswith("."))
        for name in sorted(names):
            p = Path(directory) / name
            if not name.startswith(".") and p.suffix in EXT and not p.is_symlink():
                yield p


class Exporter:
    def __init__(self):
        self.secrets = set()
        # Values are used only as redaction patterns, never logged or exported.
        env = ROOT / ".env"
        if env.exists():
            for line in env.read_text().splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    key, value = line.split("=", 1)
                    if re.search(r"KEY|TOKEN|PASSWORD|SECRET", key, re.I):
                        value = value.strip().strip("\"'")
                        if len(value) >= 8:
                            self.secrets.add(value)
        p = ROOT / ".deepseek_key"
        if p.exists() and len(p.read_text().strip()) >= 8:
            self.secrets.add(p.read_text().strip())
        self.registry = {"schema_version": 1, "snapshot_date": "2026-11-13",
                         "format": "gzip-jsonl-base64-chunks-v1", "files": 0, "groups": []}
        self.inventory = []
        self.paths = set()

    def scrub_text(self, text, changes):
        for secret in sorted(self.secrets, key=len, reverse=True):
            if secret in text:
                changes["credential_value"] += text.count(secret)
                text = text.replace(secret, "REDACTED_CREDENTIAL")
        for rule, pattern, replacement in [("credential_pattern", TOKEN, "REDACTED_CREDENTIAL"),
                                            ("filesystem_identity", PATH, "/workspace"),
                                            ("private_ip", IP, "127.0.0.1")]:
            text, n = pattern.subn(replacement, text)
            changes[rule] += n
        for identity in ["anonymous", "anonymous", "anonymous", "anonymous"]:
            n = text.count(identity)
            if n:
                changes["author_identity"] += n
                text = text.replace(identity, "anonymous")
        return text

    def sanitize(self, raw, suffix):
        changes = Counter()
        if suffix in {".png", ".npy", ".npz"}:
            return raw, changes
        text = raw.decode("utf-8")
        if suffix == ".json":
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                obj = None
            if obj is not None:
                def walk(value):
                    if isinstance(value, dict):
                        out = {}
                        for k, v in value.items():
                            if PRIVATE.fullmatch(k) and v and isinstance(v, str):
                                out[k] = "REDACTED_CREDENTIAL"
                                changes["credential_field"] += 1
                            else:
                                out[k] = walk(v)
                        return out
                    if isinstance(value, list):
                        return [walk(x) for x in value]
                    if isinstance(value, str):
                        return self.scrub_text(value, changes)
                    return value
                cleaned = walk(obj)
                if any(changes.values()):
                    return (json.dumps(cleaned, ensure_ascii=False, separators=(",", ":")) + "\n").encode(), +changes
                return raw, +changes
        text = self.scrub_text(text, changes)
        return text.encode(), +changes

    def group(self, group_id, items):
        folder = TARGET / "data/evidence" / group_id
        folder.mkdir(parents=True, exist_ok=False)
        group = {"id": group_id, "files": 0, "bytes": 0, "redactions": Counter(), "shards": []}
        buffer = bytearray()
        def flush():
            if not buffer:
                return
            dest = folder / f"part-{len(group['shards']):05d}.jsonl.gz"
            dest.write_bytes(buffer)
            group["shards"].append({"path": str(dest.relative_to(TARGET / "data/evidence")),
                                     "bytes": len(buffer), "sha256": sha(buffer)})
            buffer.clear()
        for name, raw in items:
            if name in self.paths:
                continue
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe export path")
            content, changes = self.sanitize(raw, path.suffix)
            self.paths.add(name)
            entry = {"path": name, "bytes": len(content), "sha256": sha(content),
                     "source_sha256": sha(raw), "redactions": dict(changes), "group": group_id}
            self.inventory.append(entry)
            for part, start in enumerate(range(0, max(1, len(content)), 1024 * 1024)):
                record = {"path": name, "bytes": len(content), "sha256": entry["sha256"], "part": part,
                          "base64": base64.b64encode(content[start:start+1024*1024]).decode()}
                compressed = gzip.compress((json.dumps(record, separators=(",", ":")) + "\n").encode(), mtime=0)
                if len(buffer) + len(compressed) > 6_500_000:
                    flush()
                buffer.extend(compressed)
            group["files"] += 1
            group["bytes"] += len(content)
            group["redactions"].update(changes)
        flush()
        group["redactions"] = dict(group["redactions"])
        self.registry["groups"].append(group)
        self.registry["files"] += group["files"]
        print(json.dumps({k: group[k] for k in ["id", "files", "bytes", "redactions"]}), flush=True)

    def disk(self, paths):
        for name in paths:
            for p in files(ROOT / name):
                yield str(p.relative_to(ROOT)), p.read_bytes()

    def archive(self, path, prefix):
        with tarfile.open(ROOT / path, "r:gz") as archive:
            for m in archive:
                p = PurePosixPath(m.name)
                if not m.isfile() or p.is_absolute() or ".." in p.parts:
                    continue
                if any(x in SKIP or x.startswith(".") for x in p.parts) or p.suffix not in EXT:
                    continue
                if not set(p.parts) & {"greedy", "model_default", "shared_s0", "calls", "requests", "frozen", "src", "results", "attempts", "initializations"}:
                    continue
                yield str(PurePosixPath(prefix) / p), archive.extractfile(m).read()


def main():
    out = TARGET / "data/evidence"
    if out.exists():
        raise SystemExit("Refusing to overwrite evidence; use a new snapshot or remove only a reviewed failed export")
    e = Exporter()
    # Runnable historical namespaces are isolated from the installable package.
    runtime = TARGET / "runtimes/workspace"
    runtime.mkdir(parents=True, exist_ok=False)
    sources = []
    code_paths = ["src", "hidden_planning", "run_experiment.py", "validate_replay.py", "scripts", "experiments", "rebuttal"]
    for p in files(ROOT / "src"):
        pass
    for name in code_paths:
        for p in files(ROOT / name):
            rel = p.relative_to(ROOT)
            if p.suffix != ".py" or any(x in rel.parts for x in ["ops", "operations", "remote", "reports", "methods_sources", "sources", "preflight", "sealed_generation", "frozen", "executed_sources", "pilot_serial", "diagnostics", "before", "review_after", "review_before", "clean_build"]):
                continue
            if any(word in p.stem.lower() for word in ["deploy", "launch", "monitor", "supervis", "backup", "collect", "health", "download", "pull", "notify", "watch", "bootstrap", "sync", "remote", "storage", "tracker"]):
                continue
            raw = p.read_bytes()
            clean, changes = e.sanitize(raw, ".py")
            target = runtime / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(clean)
            sources.append({"path": str(rel), "source_sha256": sha(raw), "sha256": sha(clean), "redactions": changes})
    # The grid runner imports this historical implementation by its exact path.
    p = ROOT / "experiments/recurrent720_20260908/operations/topup_20260911/topup_runner.py"
    clean, changes = e.sanitize(p.read_bytes(), ".py")
    target = runtime / p.relative_to(ROOT)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(clean)
    sources.append({"path": str(p.relative_to(ROOT)), "source_sha256": sha(p.read_bytes()), "sha256": sha(clean), "redactions": changes})
    for p in ROOT.glob("requirements*.txt"):
        (runtime / p.name).write_bytes(p.read_bytes())
    (runtime / "SOURCE_MAP.json").write_text(json.dumps(sources, indent=2) + "\n")
    e.group("behavioral-cases", e.disk(["visualization/cases/data/index.json", "visualization/cases/data/cases"]))
    historical = ["experiments/recurrent720_20260908/api_reference_20260911/transcripts",
                  "experiments/recurrent720_20260908/topup_20260911/results",
                  "experiments/recurrent720_20260908/topup_20260911/initializations",
                  "experiments/local_alignment_20260926/sealed_generation/results",
                  "experiments/local_alignment_20260926/sealed_generation/initializations",
                  "experiments/local_alignment_20260926/sealed_generation/attempts",
                  "experiments/local_alignment_20260926/templates",
                  "experiments/glm52_720_preserved_20260911",
                  "experiments/glm53_720_20260925/results",
                  "experiments/glm53_720_20260925/initializations",
                  "experiments/glm53_720_20260925/recovery_after_recharge/results",
                  "experiments/glm53_720_20260925/recovery_after_recharge/initializations",
                  "experiments/qwen3_4b_completion_20260912"]
    e.group("behavioral-generation", e.disk(historical))
    judges = ["experiments/judge_v37_20260911", "experiments/judge_topup_v37_20260912",
              "experiments/judge_qwen_v37_20260916", "experiments/local_alignment_20260926/evaluation",
              "experiments/local_alignment_20260926/evaluation_partial",
              "experiments/glm53_720_20260925/evaluation", "experiments/glm53_720_20260925/evaluation_recovered"]
    e.group("behavioral-judges-v37", e.disk(judges))
    e.group("randomized-generation", e.archive(
        "rebuttal/random_pairwise_v3_20261108/generation_completed_backups/20261108_231510/remote_raw.tar.gz",
        "recovered/random_pairwise_v3_20261108"))
    e.group("strong-generation", e.archive(
        "experiments/strong_randomized_v3_20261109/analysis/final/strong_randomized_v3_20261109_FINAL_RAW_20261110.tar.gz",
        "recovered/strong_randomized_v3_20261109"))
    additional = ["experiments/random_pairwise_v3_20261108", "experiments/random_pairwise_v3_glm53_20261108",
                  "experiments/anti_shortcut_20261107", "experiments/anti_shortcut_v2_20261107",
                  "experiments/strong_randomized_v3_20261109/evaluation",
                  "experiments/strong_randomized_v3_20261109/manifest.json",
                  "experiments/strong_randomized_v3_20261109/analysis",
                  "experiments/reveal_probe_positive_control_20261110",
                  "experiments/qwen35_122b_nonthinking_v3_20261111",
                  "rebuttal/random_pairwise_v3_20261108/judge_v38_1_mimo_v26pro",
                  "rebuttal/random_pairwise_v3_20261108/greedy_stage/source_api",
                  "rebuttal/random_pairwise_v3_glm53_20261108/greedy",
                  "rebuttal/random_pairwise_v3_glm53_20261108/shared_s0",
                  "rebuttal/random_pairwise_v3_glm53_20261108/judge_v38_1_mimo_v26pro",
                  "rebuttal/random_pairwise_v3_gpt_anthropic_20261108/inputs",
                  "rebuttal/random_pairwise_v3_gpt_anthropic_20261108/gpt",
                  "rebuttal/random_pairwise_v3_gpt_anthropic_20261108/anthropic",
                  "rebuttal/random_pairwise_v3_gpt_anthropic_20261108/gpt_supplement_20261109_round2",
                  "rebuttal/random_pairwise_v3_multijudge_20261108/inputs",
                  "rebuttal/random_pairwise_v3_multijudge_20261108/deepseek",
                  "rebuttal/random_pairwise_v3_multijudge_20261108/deepseek_wakemeup",
                  "rebuttal/random_pairwise_v3_multijudge_20261108/glm",
                  "rebuttal/random_pairwise_selective_cyclic_20261110",
                  "rebuttal/glm52_nonthinking_20261111"]
    e.group("randomized-judges-and-controls", e.disk(additional))
    visual = ["rebuttal/hidden_full_20261109", "rebuttal/hidden_ready_full_20261110",
              "rebuttal/hidden_describe_full_20261110", "rebuttal/vlm_hybrid_extension_20261111",
              "rebuttal/vlm_default_length_20261112/remote/results",
              "rebuttal/vlm_default_length_20261112/protocol.json",
              "rebuttal/vlm_default_length_20261112/MODEL_REVISIONS.json",
              "rebuttal/vlm_default_length_20261112/MERGED_PRIMARY_RESULTS.json",
              "rebuttal/vlm_relation_metric_clarification_20261113",
              "rebuttal/vlm_reconstruction_update_20261113",
              "rebuttal/ir3d_n40_20261108", "rebuttal/ir3d_pilot", "rebuttal/whatsup_pilot"]
    e.group("visual-generation-and-scoring", e.disk(visual))
    e.group("redaction-controls", e.disk(["rebuttal/cot_redaction_20261111/full"]))
    index = b"".join((json.dumps(row, separators=(",", ":")) + "\n").encode() for row in e.inventory)
    (out / "files.jsonl.gz").write_bytes(gzip.compress(index, mtime=0))
    e.registry["inventory"] = {"path": "files.jsonl.gz", "sha256": sha((out / "files.jsonl.gz").read_bytes())}
    (out / "registry.json").write_text(json.dumps(e.registry, indent=2) + "\n")
    print("Export complete:", e.registry["files"], "evidence files;", len(sources), "runtime source files", flush=True)


if __name__ == "__main__":
    main()
