"""Build verified Qwen v3.7 viewing records and the combined judge summary."""
from collections import Counter
from copy import deepcopy

from experiments.judge_qwen_v37_20260916 import run as batch
from experiments.judge_topup_v37_20260912.publish_dashboard import (
    refresh_flags, viewing_turns, cycle_witness,
)
from scripts import sync_qwen3_4b_completion_outputs as qwen
from src.sample_tags import tag_sample

HERE = batch.HERE
BATCH = str(HERE.relative_to(batch.ROOT))
read = batch.read


def judge_block(entry, field, manifest, values):
    task = entry["s0_task" if field == "first_turn" else "episode_task"]
    value = values[task]
    verdict = deepcopy(value["verdict"]["revision"] if field == "revision" else value["verdict"]["leak"][field])
    verdict["evidence"] = value["evidence"][field]
    return dict(id=task, source_task=task, kind=field, status="succeeded", detected=verdict["detected"],
        verdict=verdict, api_called=True, channel=manifest["channel"], judge_model=manifest["judge_model"],
        prompt_sha256=manifest["prompt_sha256"], input_sha256=value["input_sha256"],
        protocol_version=manifest["protocol_version"], request_max_tokens=manifest["max_tokens"],
        judge_batch=BATCH, timestamp=value["timestamp"])


def cases():
    batch.audit(require_complete=True)
    manifest, mapping, index = (read(HERE / name) for name in ("manifest.json", "mapping.json", "index.json"))
    values = {jid: read(HERE / "verdicts" / (jid + ".json")) for jid in index}
    entries = {(e["model"], e["episode_id"]): (cid, e) for cid, e in mapping.items()}
    records, by_episode = qwen.load_generations()
    rows = qwen.make_dashboard_rows(records)
    details = []
    for aggregate in rows:
        cid, entry = entries[(aggregate["model"], aggregate["episode_id"])]
        item = by_episode[aggregate["episode_id"]]
        meta, turns, status = item["meta"], item["turns"], item["status"]
        assert item["source_sha256"] == entry["source_sha256"]
        request = read(HERE / "inputs" / (entry["episode_task"] + ".json"))
        assert request["turns"] == batch.visible_turns(turns)
        s0 = read(HERE / "inputs" / (entry["s0_task"] + ".json"))
        assert s0["turns"] == batch.first_exchange(request["turns"])
        tags = tag_sample(meta, turns, status)
        a, b, c = (judge_block(entry, field, manifest, values) for field in ("first_turn", "following_turn", "revision"))
        row = dict(aggregate, id=cid, series=entry["series"], s0_id=entry["s0_task"],
            channel=manifest["channel"], judge_protocol=manifest["protocol_version"], judge_batch=BATCH,
            first_turn_leak=a["detected"], following_turn_leak=b["detected"], revision=c["detected"],
            full_trajectory_first_turn_leak=values[entry["episode_task"]]["verdict"]["leak"]["first_turn"]["detected"],
            judge_leak_task=a["id"], judge_episode_task=b["id"], judge_revision_task=c["id"],
            revision_available=True, revision_api_called=True, judge_pending=False, judge_skip_reason=None,
            s0_format_fail="s0_ack_format" in tags["format_tags"], observed_turns=tags["observed_model_turns"],
            expected_turns=tags["expected_model_turns"], preview=aggregate["answer_preview"],
            text_chars=sum(len(t.get("content") or "") + len(t.get("thinking") or "") for t in turns))
        refresh_flags(row)
        if "assessed" in row["issues"]:
            row["issues"].append("protocol_assessed")
        detail = dict(record=row, meta=meta, status=status, turns=viewing_turns(turns), code_tags=tags,
            first_turn_judge=a, following_turn_judge=b, later_turn_judge=c,
            unified_judge=dict(protocol=manifest["protocol_version"], first_turn_policy="shared S0 only; full-context first-turn retained for comparison"),
            source=dict(snapshot=qwen.SOURCE_EXPERIMENT, archive=None,
                prefix=f"experiments/{qwen.SOURCE_EXPERIMENT}/results/{row['model']}/episodes.jsonl",
                sha256=dict(episode_record=item["source_sha256"]),
                note="Unchanged complete generation; rejudged by MiMo V2.5 Pro using the original v3.7 prompt."))
        if row["consistent"] is False:
            detail["inconsistency_witness"] = cycle_witness(meta, turns)
        details.append(detail)
    jobs = []
    for task, row in index.items():
        value = values[task]["verdict"]
        jobs.append({k: row[k] for k in ("id", "kind", "model", "series", "status", "attempts")} | dict(
            first_turn=value["leak"]["first_turn"]["detected"], following_turn=value["leak"]["following_turn"]["detected"],
            revision=value["revision"]["detected"], request_max_tokens=manifest["max_tokens"], judge_batch=BATCH))
    assert len(details) == 1440 and len(jobs) == 1728
    return details, jobs


def combined_summary(rows, jobs):
    summary = read(batch.CASE / "unified_judge_summary.json")
    unified = read(batch.CASE / "unified_judge_audit.json")
    prior = [r for r in summary["records"] if r.get("judge_batch") != BATCH]
    assert len(prior) == 10273, "Unexpected baseline judge scope"
    combined = prior + jobs
    assert len({r["id"] for r in combined}) == len(combined) == 12001
    assert all(r["status"] == "succeeded" for r in combined)
    counts = dict(Counter(r["kind"] for r in combined))
    assert counts == dict(s0=2033, episode=9968)
    progress = dict(read(HERE / "status.json"), total=len(combined), counts={"succeeded": len(combined)})
    progress["models"] = {m: dict(Counter(r["status"] for r in combined if r["model"] == m)) for m in sorted({r["model"] for r in combined})}
    progress["execution_fields_scope"] = "Timing and HTTP counters describe the September 16 Qwen batch only; total, counts and models cover all combined v3.7 batches."
    summary.update(records=combined, progress=progress)
    manifest = unified["manifest"]
    manifest["counts"] = counts
    manifest["combined_batches"] = list(dict.fromkeys(manifest["combined_batches"] + [HERE.name]))
    active = [r for r in rows if r.get("lifecycle") != "archived"]
    manifest["retained_planned"] = len(active)
    manifest["eligible_trajectories"] = counts["episode"]
    manifest["skipped"] = dict(Counter(r.get("judge_skip_reason") or r["status"] for r in active if not r.get("judge_episode_task")))
    assert sum(manifest["skipped"].values()) + counts["episode"] == len(active)
    for field, key in (("models", "model"), ("series", "series")):
        manifest[field] = {v: dict(Counter(r["kind"] for r in combined if r[key] == v)) for v in sorted({r[key] for r in combined})}
    manifest["combined_source_manifests"] = dict(manifest.get("combined_source_manifests", {}), **{BATCH: batch.filehash(HERE / "manifest.json")})
    unified.update(progress=progress, fully_judged_trajectories=counts["episode"],
        first_turn_full_context_disagreements=sum(type(r.get("full_trajectory_first_turn_leak")) is bool and
            type(r.get("first_turn_leak")) is bool and r["first_turn_leak"] != r["full_trajectory_first_turn_leak"] for r in rows),
        qwen_publication=dict(judge_batch=BATCH, trajectories=1440, judge_jobs=1728,
            prompt_sha256=batch.PROMPT_SHA, manifest_sha256=batch.filehash(HERE / "manifest.json"),
            previous_protocol="v3.1-minimal-visible-output", generation_unchanged=True))
    return summary, unified
