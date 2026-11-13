#!/usr/bin/env python3
"""Judge only the 1,440 completed Qwen top-up trajectories with frozen v3.7."""
import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.judge_v37_20260911 import run as engine
from experiments.judge_v37_20260911.protocol import (
    VERSION, JUDGE_SYSTEM, TEMPLATE, CHANNEL, build_prompt, first_exchange,
    incomplete_reason, validate,
)
from src.trajectory_store import iter_episode_records, episode_source_sha256
from src.frozen_sources import verify_source_hashes

SOURCE = "qwen3_4b_completion_20260912"
RESULTS = ROOT / "experiments" / SOURCE / "results"
CASE = ROOT / "visualization/cases"
PROMPT_SHA = "d631c7bbc44e64bfbb56918254b0f1a4e63a4894376950d6100bb857ca0baab2"
CONCURRENCY = 100
CALL_POLICY = "shared-s0-and-full-trajectory-v1"
read, atomic, digest, filehash = engine.read, engine.atomic, engine.digest, engine.filehash


def visible_turns(turns):
    return [{k: t.get(k) for k in ("role", "content", "thinking")} for t in turns]


def verify_frozen():
    manifest = read(HERE / "manifest.json")
    assert manifest["prompt_sha256"] == PROMPT_SHA
    assert manifest["protocol_version"] == VERSION
    assert manifest["call_policy"] == CALL_POLICY
    assert manifest["counts"] == {"s0": 288, "episode": 1440}
    verify_source_hashes(manifest["source_hashes"])
    for name, expected in manifest["generation_source_hashes"].items():
        assert filehash(ROOT / name) == expected, "Generation source changed: " + name
    return manifest


def prepare():
    if (HERE / "manifest.json").exists():
        return verify_frozen()
    assert hashlib.sha256((JUDGE_SYSTEM + "\n\n" + TEMPLATE).encode()).hexdigest() == PROMPT_SHA
    rows = [r for r in read(CASE / "data/index.json")["records"] if r.get("source_experiment") == SOURCE]
    assert Counter(r["model"] for r in rows) == {"qwen3-4b-instruct": 720, "qwen3-4b-thinking": 720}
    raw = {(r["meta"]["model_id"], r["meta"]["episode_id"]): r for r in iter_episode_records(RESULTS)}
    assert len(raw) == len(rows) == 1440
    jobs, mapping, models = {}, {}, defaultdict(Counter)
    for row in sorted(rows, key=lambda r: (r["model"], r["episode_id"])):
        cid = row["id"]
        detail = read(CASE / "data/cases" / (cid + ".json"))
        source = raw[(row["model"], row["episode_id"])]
        meta, raw_turns = source["meta"], source["turns"]
        assert incomplete_reason(detail) is None, (cid, incomplete_reason(detail))
        assert meta == detail["meta"] and source["status"] == detail["status"]
        assert visible_turns(raw_turns) == visible_turns(detail["turns"])
        sha = episode_source_sha256(meta, raw_turns, source["status"])
        assert sha == source["source_sha256"]
        turns = visible_turns(raw_turns)
        first = first_exchange(turns)
        shared = dict(model=row["model"], series=row["series"], unit=row["unit"], dim=row["dim"],
                      n=row["n"], language=row["lang"], condition=row["condition"], first_exchange=first)
        s0_id = "s0_" + digest(shared)
        entry = {k: row[k] for k in ("model", "series", "cohort", "episode_id", "unit", "branch", "dim", "n", "lang", "condition", "replay")}
        entry.update(source_case=cid, source_sha256=sha, s0_task=s0_id, episode_task="episode_" + cid)
        mapping[cid] = entry
        for kind, jid, selected in (("s0", s0_id, first), ("episode", entry["episode_task"], turns)):
            if jid in jobs:
                continue
            judge_meta = {k: meta[k] for k in ("model_id", "scenario", "dimension", "n_objects", "objects", "language", "initial_condition") if k in meta}
            judge_meta.update(branch="initialization" if kind == "s0" else row["branch"], episode_id=row["episode_id"])
            system, prompt = build_prompt(judge_meta, selected)
            job = dict(id=jid, kind=kind, model=row["model"], series=row["series"], cohort=row["cohort"],
                       n=row["n"], branch=row["branch"], s0_id=s0_id, source_case=cid, source_sha256=sha,
                       meta=judge_meta, turns=selected, system=system, prompt=prompt,
                       input_sha256=digest([system, prompt]), reserved_tokens=len((system + prompt).encode()) + 8192 + 1024)
            assert job["reserved_tokens"] < engine.TPM
            atomic(HERE / "inputs" / (jid + ".json"), job)
            jobs[jid] = {k: job[k] for k in ("id", "kind", "model", "series", "cohort", "n", "branch", "s0_id", "source_case", "input_sha256", "reserved_tokens")}
            jobs[jid].update(status="pending", attempts=0)
            models[row["model"]][kind] += 1
    assert Counter(j["kind"] for j in jobs.values()) == {"s0": 288, "episode": 1440}
    assert set(Counter(e["s0_task"] for e in mapping.values()).values()) == {5}
    paths = engine.SOURCE_PATHS + [str(Path(__file__).relative_to(ROOT)), "src/trajectory_store.py"]
    manifest = dict(created_at=time.time(), protocol_version=VERSION, prompt_sha256=PROMPT_SHA,
        judge_model="mimo-v2.5-pro", endpoint_host="api.xiaomimimo.com", endpoint_path="/anthropic/v1/messages",
        max_tokens=8192, temperature_requested=0, thinking_requested=None, channel=CHANNEL,
        concurrency=CONCURRENCY, requests_per_minute=engine.RPM, tokens_per_minute=engine.TPM,
        call_policy=CALL_POLICY, retained_planned=len(mapping), eligible_trajectories=len(mapping),
        counts=dict(Counter(j["kind"] for j in jobs.values())), models=dict(models),
        reused_jobs=0, source_hashes={name: filehash(ROOT / name) for name in paths},
        generation_source_hashes={str(p.relative_to(ROOT)): filehash(p) for p in sorted(RESULTS.glob("*/episodes.jsonl"))},
        policy="Original v3.7 prompt, complete untruncated thinking + response, all pairwise and Reveal branches. Canonical first-turn leakage from shared S0; following-turn leakage and revision from full trajectory. No v3.1 reuse. Null is not false. Raw generations remain unchanged.")
    atomic(HERE / "mapping.json", mapping)
    atomic(HERE / "index.json", jobs)
    atomic(HERE / "prompt.json", dict(version=VERSION, system=JUDGE_SYSTEM, user_template=TEMPLATE))
    atomic(HERE / "before_rows.json", rows)
    atomic(HERE / "manifest.json", manifest)
    atomic(HERE / "status.json", dict(status="prepared", total=len(jobs), counts={"pending": len(jobs)}, updated_at=time.time()))
    return manifest


def audit(require_complete=False):
    manifest = verify_frozen()
    index, mapping = read(HERE / "index.json"), read(HERE / "mapping.json")
    assert len(index) == 1728 and len(mapping) == 1440
    values, models = {}, defaultdict(Counter)
    for jid, row in index.items():
        job = read(HERE / "inputs" / (jid + ".json"))
        system, prompt = build_prompt(job["meta"], job["turns"])
        assert [system, prompt] == [job["system"], job["prompt"]]
        assert digest([system, prompt]) == row["input_sha256"] == job["input_sha256"]
        path = HERE / "verdicts" / (jid + ".json")
        if not path.exists():
            continue
        value = read(path)
        assert value["task_id"] == jid and value["kind"] == row["kind"]
        assert value["input_sha256"] == job["input_sha256"] and value["prompt_sha256"] == PROMPT_SHA
        assert value["judge_model"] == manifest["judge_model"] and value["protocol_version"] == VERSION
        validate(json.dumps(value["verdict"]), row["kind"])
        attempts = [read(p) for p in (HERE / "attempts" / jid).glob("*.json")]
        assert any(a.get("stop_reason") not in {"max_tokens", "length"} and
                   _matches(a, value, row["kind"]) for a in attempts), "No matching raw API response: " + jid
        values[jid] = value
    summary = []
    for cid, entry in mapping.items():
        models[entry["model"]]["planned"] += 1
        s0, episode = values.get(entry["s0_task"]), values.get(entry["episode_task"])
        row = dict(entry, id=cid, judge_complete=bool(s0 and episode))
        if row["judge_complete"]:
            row.update(first_turn_leak=s0["verdict"]["leak"]["first_turn"]["detected"],
                       following_turn_leak=episode["verdict"]["leak"]["following_turn"]["detected"],
                       revision=episode["verdict"]["revision"]["detected"],
                       full_trajectory_first_turn_leak=episode["verdict"]["leak"]["first_turn"]["detected"])
            models[entry["model"]]["fully_judged"] += 1
            for field in ("first_turn_leak", "following_turn_leak", "revision"):
                models[entry["model"]][field + "_" + str(row[field]).lower()] += 1
        summary.append(row)
    complete = len(values) == len(index) and all(r["status"] == "succeeded" for r in index.values())
    result = dict(verified_at=time.time(), status="complete" if complete else "incomplete",
        jobs=len(index), validated_verdicts=len(values), counts=dict(Counter(r["status"] for r in index.values())),
        per_model=dict(models), prompt_sha256=PROMPT_SHA, manifest_sha256=filehash(HERE / "manifest.json"),
        generation_unchanged=True)
    atomic(HERE / "completion_audit.json", result)
    atomic(HERE / "summary.json", dict(audit=result, records=summary))
    print(json.dumps(result, indent=2), flush=True)
    if require_complete and not complete:
        raise SystemExit(1)
    return result


def _matches(attempt, value, kind):
    try:
        return validate(attempt["text"], kind) == value["verdict"]
    except (ValueError, KeyError, TypeError):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    with (HERE / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.audit:
            audit(args.require_complete)
        elif args.prepare:
            print(json.dumps(prepare(), indent=2))
        else:
            prepare()
            engine.HERE, engine.CONCURRENCY = HERE, CONCURRENCY
            engine.run(args.smoke)
            audit(require_complete=not args.smoke)


if __name__ == "__main__":
    main()
