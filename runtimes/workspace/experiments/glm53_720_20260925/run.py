#!/usr/bin/env python3
"""Paired GLM-5.3 API experiment using the frozen main-batch task grid."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import fcntl
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import run_experiment  # Load existing local credentials without copying them.
from src.config import MODELS
from scripts.run_inventory_grid import atomic_json, digest, run_unit, unit_done

BASELINE = ROOT / "experiments/recurrent720_20260908/snapshots/completed_20260911/manifest.json"
SPEC = next(m for m in MODELS if m.id == "glm-5.3")


def prepare(root=HERE):
    baseline = json.loads(BASELINE.read_text())
    units = baseline["units"]
    assert len(units) == 144 and sum(len(u["branches"]) for u in units) == 720
    assert digest(units) == baseline["grid_sha256"]
    sources = [ROOT / p for p in ("src/config.py", "src/runner.py", "src/trajectory_store.py",
                                  "scripts/run_inventory_grid.py", "experiments/glm53_720_20260925/run.py")]
    manifest = dict(
        schema_version=1, model=asdict(SPEC), units=units,
        master_seed=2026, inference_seed=None,
        inference_seed_support="Not documented by the official API; no seed sent or claimed",
        temperature=0, do_sample=False, max_tokens=8192, reasoning_effort="max",
        replay_arms=[False, True], sequences_per_arm=720, total_sequences=1440,
        shared_initializations=144, grid_sha256=digest(units),
        baseline_manifest=str(BASELINE.relative_to(ROOT)),
        baseline_manifest_sha256=hashlib.sha256(BASELINE.read_bytes()).hexdigest(),
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        replay_policy="Same realized S0 for both arms; on forwards all prior reasoning_content with clear_thinking=false; off omits it with clear_thinking=true. Current-turn thinking enabled in both.",
        budget_policy="8192 total output tokens per call, as in GLM-5.2; local models have model-specific caps (Qwen3.8: 32768). No adaptive budget increase.",
        limitations=["API server revision, hardware and numerical determinism are not pinned", "Inference seed is not supported by the documented API"],
        documentation="https://docs.z.ai/api-reference/llm/chat-completion",
    )
    manifest["configuration_sha256"] = digest(manifest)
    path = root / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("Frozen manifest differs; use a separate output directory")
    else:
        atomic_json(path, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--accept-unseeded-api", action="store_true",
                        help="Explicitly acknowledge that inference seed cannot match local models")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit-units", type=int)
    args = parser.parse_args()
    if args.concurrency < 1 or (args.limit_units is not None and args.limit_units < 1):
        parser.error("concurrency and limit-units must be positive")
    manifest = prepare(args.run)
    print(json.dumps({k: manifest[k] for k in ("total_sequences", "shared_initializations", "grid_sha256", "inference_seed_support")}), flush=True)
    if not args.execute:
        return
    if not args.accept_unseeded_api:
        parser.error("Confirm the API seed limitation before executing; use --accept-unseeded-api")
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        units = [u for u in manifest["units"] if not unit_done(args.run, SPEC, u)]
        if args.limit_units:
            units = units[:args.limit_units]
        def work(unit):
            run_unit(args.run, manifest, SPEC, unit, f"glm53-{unit['index']}")
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(work, units))


if __name__ == "__main__":
    main()
