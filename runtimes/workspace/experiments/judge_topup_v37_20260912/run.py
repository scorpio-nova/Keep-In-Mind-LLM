#!/usr/bin/env python3
"""Align top-up judging with the existing shared-S0 plus full-trajectory protocol."""
import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.judge_v37_20260911 import run as engine
from experiments.judge_v37_20260911.protocol import (
    VERSION, JUDGE_SYSTEM, TEMPLATE, CHANNEL, build_prompt, first_exchange, validate,
)
from experiments.recurrent720_20260908.operations.topup_20260911.generation_inventory import inventory

RUN = ROOT / "experiments/recurrent720_20260908"
TOPUP = RUN / "topup_20260911"
OLD = ROOT / "experiments/judge_v37_20260911"
PROMPT_SHA = "d631c7bbc44e64bfbb56918254b0f1a4e63a4894376950d6100bb857ca0baab2"
CONCURRENCY = 100
CALL_POLICY = "shared-s0-and-full-trajectory-v1"
read, atomic, digest, filehash = engine.read, engine.atomic, engine.digest, engine.filehash


def visible_turns(turns):
    return [{k: t.get(k) for k in ("role", "content", "thinking")} for t in turns]


def trajectory_job(cid, entry, meta, raw_turns):
    turns = visible_turns(raw_turns)
    judge_meta = {k: meta[k] for k in ("model_id", "scenario", "dimension", "n_objects", "objects", "language", "initial_condition") if k in meta}
    judge_meta.update(branch=meta["branch"], episode_id=entry["episode_id"])
    system, prompt = build_prompt(judge_meta, turns)
    return dict(id="episode_" + cid, kind="episode", model=entry["model"], series=entry["series"],
                cohort=entry["cohort"], n=meta["n_objects"], branch=meta["branch"], source_case=cid,
                source_dir=entry["source_dir"], source_sha256=entry["source_sha256"], meta=judge_meta,
                turns=turns, system=system, prompt=prompt, input_sha256=digest([system, prompt]),
                reserved_tokens=len((system + prompt).encode()) + 8192 + 1024)


def episode_fields(value):
    return dict(first_turn_leak=value["verdict"]["leak"]["first_turn"]["detected"],
                following_turn_leak=value["verdict"]["leak"]["following_turn"]["detected"],
                revision=value["verdict"]["revision"]["detected"])


def episode_jobs(cid, entry, meta, raw_turns):
    episode = trajectory_job(cid, entry, meta, raw_turns)
    first = first_exchange(episode["turns"])
    shared = dict(model=entry["model"], series=entry["series"], unit=meta["unit_id"],
                  dim=meta["dimension"], n=meta["n_objects"], language=meta["language"],
                  condition=meta["initial_condition"], first_exchange=first)
    s0_id = "s0_" + digest(shared)
    episode["s0_id"] = s0_id
    s0_meta = dict(episode["meta"], branch="initialization")
    system, prompt = build_prompt(s0_meta, first)
    yield dict(episode, id=s0_id, kind="s0", meta=s0_meta, turns=first, system=system, prompt=prompt,
               input_sha256=digest([system, prompt]), reserved_tokens=len((system + prompt).encode()) + 8192 + 1024)
    yield episode


def aggregate_fields(s0, episode):
    return dict(episode_fields(episode), first_turn_leak=s0["verdict"]["leak"]["first_turn"]["detected"])


def reusable_verdict(job, candidates, old=OLD):
    """Reuse exact requests only; conflicting historical answers require a new call."""
    matches = []
    for row in candidates:
        path = old / "verdicts" / (row["id"] + ".json")
        if row["status"] != "succeeded" or not path.exists():
            continue
        value = read(path)
        if (value.get("input_sha256") != job["input_sha256"]
                or value.get("prompt_sha256") != PROMPT_SHA
                or value.get("judge_model") != "mimo-v2.5-pro"
                or value.get("protocol_version") != VERSION
                or value.get("kind") != job["kind"]):
            continue
        prior = read(old / "inputs" / (row["id"] + ".json"))
        if (prior["model"] != job["model"] or prior["kind"] != job["kind"]
                or prior["system"] != job["system"] or prior["prompt"] != job["prompt"]):
            continue
        validate(json.dumps(value["verdict"]), job["kind"])
        matches.append((row, value, path))
    if not matches or len({digest(value["verdict"]) for _, value, _ in matches}) != 1:
        return None
    return next((match for match in matches if match[0]["id"] == job["id"]), matches[0])


def verify_frozen():
    manifest = read(HERE / "manifest.json")
    assert manifest["prompt_sha256"] == PROMPT_SHA
    assert manifest.get("call_policy") == CALL_POLICY, "Active call policy differs from frozen manifest"
    assert manifest["counts"]["episode"] == manifest["eligible_trajectories"]
    assert manifest["counts"]["s0"] > 0 and set(manifest["counts"]) == {"s0", "episode"}
    engine.verify_source_hashes(manifest["source_hashes"])
    return manifest


def prepare():
    if (HERE / "manifest.json").exists():
        return verify_frozen()
    assert hashlib.sha256((JUDGE_SYSTEM + "\n\n" + TEMPLATE).encode()).hexdigest() == PROMPT_SHA
    prior_manifest = read(OLD / "manifest.json")
    assert prior_manifest["prompt_sha256"] == PROMPT_SHA
    engine.verify_source_hashes(prior_manifest["source_hashes"])
    report = inventory(RUN)
    assert not report["issues"] and not report["artifact_issue_count"] and not report["unresolved_count"]
    audited = {r["episode_id"]: r for r in report["rows"]}
    previous = defaultdict(list)
    for row in read(OLD / "index.json").values():
        previous[(row["model"], row["kind"], row["input_sha256"])].append(row)
    jobs, mapping, skipped, models = {}, {}, Counter(), defaultdict(Counter)
    source_files = {"plan.json": filehash(TOPUP / "plan.json")}
    for task in read(TOPUP / "plan.json")["tasks"]:
        model, episode = task["model"], task["episode_id"]
        folder = TOPUP / "results" / model / episode
        status = read(folder / "status.json")
        entry = dict(model=model, series=model, cohort="reference" if task["kind"] == "reference" else "new",
                     episode_id=episode, unit=task["unit_id"], replay=task.get("replay"),
                     source_dir=str(folder.relative_to(ROOT)), generation_status=status["status"])
        cid = digest(["topup_20260911", model, episode])[:24]
        mapping[cid] = entry
        models[model]["planned"] += 1
        if status["status"] != "complete" or audited[episode]["diagnostic_only"]:
            reason = "diagnostic_only" if audited[episode]["diagnostic_only"] else status["status"]
            entry["skip_reason"] = reason
            skipped[reason] += 1
            models[model]["excluded"] += 1
            continue
        meta, raw_turns = read(folder / "meta.json"), read(folder / "turns.json")
        entry.update(branch=meta["branch"], dim=meta["dimension"], n=meta["n_objects"],
                     lang=meta["language"], condition=meta["initial_condition"])
        entry["source_sha256"] = {name: filehash(folder / name) for name in ("meta.json", "status.json", "turns.json")}
        source_files.update({str((folder / name).relative_to(TOPUP)): sha for name, sha in entry["source_sha256"].items()})
        models[model]["eligible_trajectories"] += 1
        for job in episode_jobs(cid, entry, meta, raw_turns):
            jid, kind = job["id"], job["kind"]
            entry[kind + "_task"] = jid
            if jid in jobs:
                continue
            assert job["reserved_tokens"] < engine.TPM
            atomic(HERE / "inputs" / (jid + ".json"), job)
            row = {k: job[k] for k in ("id", "kind", "model", "series", "cohort", "n", "branch", "s0_id", "source_case", "input_sha256", "reserved_tokens")}
            row.update(status="pending", attempts=0)
            match = reusable_verdict(job, previous[(model, kind, job["input_sha256"])])
            if match:
                old_row, value, path = match
                reuse = dict(batch=str(OLD.relative_to(ROOT)), task_id=old_row["id"],
                             verdict_sha256=filehash(path), input_sha256=job["input_sha256"])
                archive = HERE / "reused" / old_row["id"]
                archive.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, archive / "verdict.json")
                for source in (OLD / "attempts" / old_row["id"]).glob("*.json"):
                    shutil.copyfile(source, archive / ("attempt_" + source.name))
                atomic(HERE / "verdicts" / (jid + ".json"), dict(value, task_id=jid, reuse=reuse, api_called_this_batch=False))
                row.update(status="succeeded", reused=True, completed_at=value["timestamp"], token_usage=value.get("token_usage", {}))
            jobs[jid] = row
            models[model][kind] += 1
            models[model]["reused" if match else "pending_api"] += 1
    paths = engine.SOURCE_PATHS + [str(Path(__file__).relative_to(ROOT)),
        "experiments/recurrent720_20260908/operations/topup_20260911/generation_inventory.py"]
    manifest = dict(created_at=time.time(), protocol_version=VERSION, prompt_sha256=PROMPT_SHA,
                    judge_model="mimo-v2.5-pro", endpoint_host="api.xiaomimimo.com", endpoint_path="/v1/messages",
                    max_tokens=8192, temperature_requested=0, thinking_requested=None, channel=CHANNEL,
                    concurrency=CONCURRENCY, requests_per_minute=engine.RPM, tokens_per_minute=engine.TPM, call_policy=CALL_POLICY,
                    retained_planned=len(mapping), eligible_trajectories=sum("episode_task" in x for x in mapping.values()),
                    counts=dict(Counter(row["kind"] for row in jobs.values())), skipped=dict(skipped), models=dict(models),
                    reused_jobs=sum(bool(row.get("reused")) for row in jobs.values()),
                    pending_api_jobs=sum(row["status"] == "pending" for row in jobs.values()),
                    source_hashes={name: filehash(ROOT / name) for name in paths},
                    generation_source_hashes=source_files, prior_manifest_sha256=filehash(OLD / "manifest.json"),
                    policy="User explicitly requested alignment with the preceding batch: shared S0-only plus full-trajectory jobs, same v3.7 prompt. Canonical first-turn leak comes from S0-only; following-turn leak and revision come from full-trajectory verdicts. The full-trajectory first-turn result is preserved separately for comparison. Complete generation only; no transcript truncation or score/format filtering. Exclude failures and diagnostic-only stubs; null is never false. Exact prior requests may reuse validated same-model, same-kind v3.7 results. Original batch remains unchanged.",
                    pacing_note="100 worker cap, with existing 100 RPM and 9,000,000 TPM pacing including retries; workers waiting for pacing are not simultaneous HTTP requests.")
    atomic(HERE / "mapping.json", mapping)
    atomic(HERE / "index.json", jobs)
    atomic(HERE / "prompt.json", dict(version=VERSION, system=JUDGE_SYSTEM, user_template=TEMPLATE))
    atomic(HERE / "generation_inventory.json", report)
    atomic(HERE / "manifest.json", manifest)
    atomic(HERE / "status.json", dict(status="prepared", updated_at=time.time(), total=len(jobs), concurrency=CONCURRENCY,
                                     counts=dict(Counter(row["status"] for row in jobs.values()))))
    return manifest


def audit(require_complete=False):
    manifest = verify_frozen()
    index, mapping = read(HERE / "index.json"), read(HERE / "mapping.json")
    values, models, issues = {}, defaultdict(Counter), []
    for jid, row in index.items():
        assert row["kind"] in {"s0", "episode"}
        job = read(HERE / "inputs" / (jid + ".json"))
        assert digest([job["system"], job["prompt"]]) == row["input_sha256"]
        path = HERE / "verdicts" / (jid + ".json")
        if not path.exists():
            continue
        value = read(path)
        assert value["task_id"] == jid and value["kind"] == row["kind"]
        assert value["input_sha256"] == row["input_sha256"] and value["prompt_sha256"] == PROMPT_SHA
        assert value["judge_model"] == manifest["judge_model"] and value["protocol_version"] == VERSION
        validate(json.dumps(value["verdict"]), row["kind"])
        if value.get("reuse"):
            archived = HERE / "reused" / value["reuse"]["task_id"] / "verdict.json"
            assert filehash(archived) == value["reuse"]["verdict_sha256"]
            assert list(archived.parent.glob("attempt_*.json"))
        else:
            assert list((HERE / "attempts" / jid).glob("*.json")), jid
        values[jid] = value
    summary_rows = []
    for cid, entry in mapping.items():
        model = entry["model"]
        models[model]["planned"] += 1
        if entry.get("skip_reason"):
            models[model]["excluded"] += 1
            continue
        models[model]["eligible"] += 1
        s0, episode = values.get(entry["s0_task"]), values.get(entry["episode_task"])
        complete = bool(s0 and episode)
        models[model]["fully_judged" if complete else "not_fully_judged"] += 1
        row = dict(entry, id=cid, judge_complete=complete)
        if complete:
            row.update(aggregate_fields(s0, episode))
            row["full_trajectory_first_turn_leak"] = episode_fields(episode)["first_turn_leak"]
            for field in ("first_turn_leak", "following_turn_leak", "revision"):
                models[model][field + "_" + str(row[field]).lower()] += 1
        summary_rows.append(row)
    if len(values) != len(index):
        issues.append("Missing judge verdicts")
    if any(row["status"] != "succeeded" for row in index.values()):
        issues.append("Non-succeeded index jobs")
    result = dict(verified_at=time.time(), status="complete" if not issues else "incomplete", issues=issues,
                  prompt_sha256=PROMPT_SHA, call_policy=CALL_POLICY, jobs=len(index), validated_verdicts=len(values),
                  reused_jobs=manifest["reused_jobs"], new_verdicts=sum(not value.get("reuse") for value in values.values()),
                  counts=dict(Counter(row["status"] for row in index.values())), per_model=dict(models))
    atomic(HERE / "completion_audit.json", result)
    atomic(HERE / "summary.json", dict(audit=result, records=summary_rows))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if require_complete and issues:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    HERE.mkdir(exist_ok=True)
    with (HERE / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.audit:
            audit(args.require_complete)
        elif args.prepare:
            manifest = prepare()
            print(json.dumps({k: manifest[k] for k in ("eligible_trajectories", "counts", "reused_jobs", "pending_api_jobs", "skipped", "models")}, indent=2))
        else:
            prepare()
            # Configure a separate batch directory without editing the frozen runner.
            engine.HERE, engine.CONCURRENCY = HERE, CONCURRENCY
            engine.run(args.smoke)
            audit(require_complete=not args.smoke)


if __name__ == "__main__":
    main()
