#!/usr/bin/env python3
"""Publish sealed top-ups to the existing dashboards without inference calls."""
import argparse
import csv
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "experiments/recurrent720_20260908"
VISUALIZATION = ROOT / "visualization"
CASE = VISUALIZATION / "cases"
TOPUP = RUN / "topup_20260911"
BACKUP = RUN / "snapshots/dashboard_before_topup_20260912.tar.gz"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CASE))
from build_cases import issue_flags, cycle_witness
from src.sample_tags import tag_sample, finish_reason
from src.response_json import RESPONSE_JSON_VERSION
from experiments.recurrent720_20260908.api_reference_20260911.scoring import analyze, enrich
from experiments.judge_v37_20260911.protocol import first_exchange


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def visible_turns(turns):
    return [{k: t.get(k) for k in ("role", "content", "thinking")} for t in turns]


def verify_sealed_sources():
    manifest = read(HERE / "manifest.json")
    archive = RUN / "snapshots/judge-topup-v37-final-20260912.tar.gz"
    assert sha(archive) == "cf0f2e8e05ca9f8a1e6814b5c4723f737765f9d657cb2d34586be2db0000bd3a"
    expected = manifest["source_hashes"]
    with tarfile.open(archive, "r|gz") as bundle:
        actual = {m.name: hashlib.sha256(bundle.extractfile(m).read()).hexdigest() for m in bundle if m.name in expected}
    assert actual == expected
    assert manifest["call_policy"] == "shared-s0-and-full-trajectory-v1"
    return manifest


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def ensure_backup():
    if BACKUP.exists():
        return
    raise FileNotFoundError("The sealed pre-topup backup is required; do not reconstruct it from the current visualization.")


def restore_missing_cases():
    """Restore generated viewing data only, never overwrite existing case files."""
    prefix = "case_dashboard_20260911/data/"
    with tarfile.open(BACKUP, "r|gz") as bundle:
        for member in bundle:
            if not member.isfile() or not member.name.startswith(prefix) or not member.name.endswith(".json"):
                continue
            relative = Path(member.name[len(prefix):])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(member.name)
            destination = CASE / "data" / relative
            if not destination.exists():
                write(destination, json.load(bundle.extractfile(member)))


def judge_block(entry, field, manifest, aliases):
    task = entry.get("s0_task" if field == "first_turn" else "episode_task")
    if not task:
        return dict(kind=field, status="skipped", detected=None, api_called=False,
                    skip_reason=entry.get("skip_reason", "generation_not_complete"))
    value = read(HERE / "verdicts" / (task + ".json"))
    assert value["prompt_sha256"] == manifest["prompt_sha256"]
    block = deepcopy(value["verdict"]["revision"] if field == "revision" else value["verdict"]["leak"][field])
    block["evidence"] = value["evidence"][field]
    return dict(id=aliases.get(task, task), source_task=task, kind=field, status="succeeded",
                detected=block["detected"], verdict=block, api_called=True,
                api_called_this_batch=not bool(value.get("reuse")), reuse=value.get("reuse"),
                channel=manifest["channel"], judge_model=manifest["judge_model"],
                prompt_sha256=manifest["prompt_sha256"], protocol_version=manifest["protocol_version"],
                request_max_tokens=manifest["max_tokens"], judge_batch=str(HERE.relative_to(ROOT)))


def refresh_flags(row):
    first, following, revision = (row.get(k) for k in ("first_turn_leak", "following_turn_leak", "revision"))
    row["leak"] = True if first is True or following is True else False if first is False and following is False else None
    row["leak_category"] = ("first_and_following_turn_leak" if first is True and following is True else
        "first_turn_leak" if first is True and following is False else "following_turn_leak" if first is False and following is True else
        "no_leak" if first is False and following is False else "not_fully_assessed")
    row["generation_unfinished"] = row["status"] not in {"complete", "not_collected"}
    row["judge_unable"] = row["status"] == "complete" and row.get("revision_available", False) and any(v is None for v in (first, following, revision))
    reasons = [row["status"]] if row["generation_unfinished"] else []
    reasons.extend(t for t in ("context_overflow", "output_truncated") if t in row.get("generation_tags", []))
    if row["judge_unable"]:
        reasons.append("ambiguous_ordering")
    row["failure_reasons"] = reasons
    flags = issue_flags(row)
    for k in ("init_failed", "incomplete", "overflow", "code_null", "api_null"):
        flags.pop(k, None)
    flags.update(first_turn_leak=first is True, following_turn_leak=following is True, no_leak=row["leak"] is False,
                 generation_unfinished=row["generation_unfinished"], unable_to_judge=row["judge_unable"],
                 judge_missing=row.get("judge_pending", False), output_dead_loop=row["status"] == "output_dead_loop")
    flags["assessed"] = flags["graph_assessed"] and all(type(v) is bool for v in (first, following, revision))
    flags["strict"] = flags["assessed"] and row["consistent"] and row["sim_reveal"] == 1 and row["sim_order"] == 1 and row["leak"] is False and revision is False
    if row["generation_unfinished"]:
        for k in ("leak", "first_turn_leak", "following_turn_leak", "no_leak", "revision", "assessed", "strict", "unable_to_judge", "judge_missing"):
            flags[k] = False
    row["issues"] = [k for k, value in flags.items() if value]


def viewing_turns(turns):
    result, model_turn = [], 0
    for turn in turns:
        if turn["role"] == "assistant":
            model_turn += 1
        raw = turn.get("raw_payload") or {}
        generation = {k: raw[k] for k in ("backend", "recurrent_steps", "reasoning_complete", "elapsed_seconds", "max_tokens_policy", "max_tokens", "context_limit", "prompt_tokens") if k in raw}
        generation["finish_reason"] = finish_reason(turn)
        result.append({k: turn.get(k) for k in ("role", "content", "thinking", "token_usage", "timestamp")} |
                      dict(model_turn=model_turn if turn["role"] == "assistant" else None, generation=generation))
    return result


def update_topup(old, entry, cid, manifest, aliases, inventory):
    folder = ROOT / entry["source_dir"]
    status = read(folder / "status.json")
    meta = read(folder / "meta.json") if (folder / "meta.json").exists() else deepcopy(old["meta"])
    turns = read(folder / "turns.json") if (folder / "turns.json").exists() else []
    assert status["status"] == entry["generation_status"] == inventory["status"]
    if entry.get("episode_task"):
        for name, expected in entry["source_sha256"].items():
            assert sha(folder / name) == expected, (cid, name)
        request = read(HERE / "inputs" / (entry["episode_task"] + ".json"))
        assert request["turns"] == visible_turns(turns)
    row = deepcopy(old["record"])
    row.update(status=status["status"], reason=status.get("reason"), inference_stage="topup", generation_batch="topup_20260911",
               unit=entry["unit"], replay=entry["replay"], topup_case_id=cid, diagnostic_only=inventory["diagnostic_only"],
               previous_status=old["record"]["status"], generation_source=entry["source_dir"], judge_batch=str(HERE.relative_to(ROOT)))
    row["generation_failure_stage"] = status.get("failure_stage")
    assert row["status"] != "complete" or not inventory["diagnostic_only"]
    parsed = analyze(meta, turns, row["status"])
    tags = tag_sample(meta, turns, status)
    if row["status"] == "output_dead_loop":
        tags["generation_tags"] = sorted(set(tags["generation_tags"]) | {"output_dead_loop"})
    row.update(parsed)
    row.update(format_tags=tags["format_tags"], generation_tags=tags["generation_tags"],
               s0_format_fail="s0_ack_format" in tags["format_tags"], observed_turns=tags["observed_model_turns"],
               expected_turns=tags["expected_model_turns"], response_parser_version=RESPONSE_JSON_VERSION,
               text_chars=sum(len(t.get("content") or "") + len(t.get("thinking") or "") for t in turns),
               sim_reveal=None, sim_order=None, order_comparisons=0, lifecycle="active", judge_pending=False,
               judge_protocol=manifest["protocol_version"], channel=manifest["channel"],
               similarity_scope="same inference stage, same S0 and same replay setting")
    a, b, c = (judge_block(entry, field, manifest, aliases) for field in ("first_turn", "following_turn", "revision"))
    row.update(first_turn_leak=a["detected"], following_turn_leak=b["detected"], revision=c["detected"],
               revision_available=c["status"] == "succeeded", revision_api_called=c["api_called"],
               judge_leak_task=a.get("id"), judge_episode_task=b.get("id"), judge_revision_task=c.get("id"),
               judge_skip_reason=entry.get("skip_reason"),
               s0_id=a.get("id") or ("topup_s0_" + row["model"] + "_" + row["unit"] + "_" + row["s0_hash"]))
    if not a.get("id") and turns and first_exchange(visible_turns(turns)) == first_exchange(visible_turns(old["turns"])):
        row["s0_id"] = old["record"].get("s0_id") or row["s0_id"]
    if entry.get("episode_task"):
        value = read(HERE / "verdicts" / (entry["episode_task"] + ".json"))
        row["full_trajectory_first_turn_leak"] = value["verdict"]["leak"]["first_turn"]["detected"]
    for key in list(row):
        if key.startswith("legacy_"):
            row.pop(key)
    row["preview"] = ((c.get("verdict") or {}).get("description") or (b.get("verdict") or {}).get("span") or
                      (a.get("verdict") or {}).get("span") or status.get("reason") or parsed["answer_preview"] or row["episode_id"])[:420]
    source_hashes = {name: sha(folder / name) for name in ("meta.json", "status.json", "turns.json") if (folder / name).exists()}
    detail = dict(record=row, meta=meta, status=status, turns=viewing_turns(turns), code_tags=tags,
                  first_turn_judge=a, following_turn_judge=b, later_turn_judge=c,
                  unified_judge=dict(protocol=manifest["protocol_version"], first_turn_policy="shared S0 only; full-context first-turn retained for comparison"),
                  source=dict(snapshot="topup_20260911", archive="local sealed generation", prefix=entry["source_dir"], sha256=source_hashes,
                              previous_case_archive=str(BACKUP.relative_to(ROOT)), previous_case_id=row["id"],
                              note="Top-up replaces this planned slot regardless of outcome. Original snapshot and verdicts are preserved."))
    if row["consistent"] is False:
        detail["inconsistency_witness"] = cycle_witness(meta, turns)
    refresh_flags(row)
    return detail


def combined_judges(previous, manifest):
    jobs = {r["id"]: r for r in previous["records"]}
    aliases = {}
    index = read(HERE / "index.json")
    for task, row in index.items():
        value = read(HERE / "verdicts" / (task + ".json"))
        reuse = value.get("reuse")
        if reuse:
            old_id = reuse["task_id"]
            assert old_id in jobs and jobs[old_id]["kind"] == "s0"
            aliases[task] = old_id
            assert jobs[old_id]["first_turn"] == value["verdict"]["leak"]["first_turn"]["detected"]
            continue
        assert task not in jobs
        jobs[task] = {k: row.get(k) for k in ("id", "kind", "model", "series", "status", "attempts")} | dict(
            first_turn=value["verdict"]["leak"]["first_turn"]["detected"],
            following_turn=value["verdict"]["leak"]["following_turn"]["detected"], revision=value["verdict"]["revision"]["detected"],
            request_max_tokens=manifest["max_tokens"], judge_batch=str(HERE.relative_to(ROOT)))
    assert len(jobs) == len(previous["records"]) + manifest["pending_api_jobs"]
    counts = dict(Counter(r["kind"] for r in jobs.values()))
    progress = dict(read(HERE / "status.json"), total=len(jobs), counts=dict(Counter(r["status"] for r in jobs.values())))
    progress["models"] = {model: dict(Counter(r["status"] for r in jobs.values() if r["model"] == model))
                          for model in sorted({r["model"] for r in jobs.values()})}
    progress["execution_fields_scope"] = "Timing, concurrency and HTTP request counters describe the latest top-up batch; total/counts/models describe both batches with exact reuse deduplicated."
    return dict(previous, records=list(jobs.values()), progress=progress), aliases, counts


def deduplicate_topup_s0(details):
    groups = defaultdict(list)
    for detail in details.values():
        row = detail["record"]
        first = first_exchange(visible_turns(detail["turns"]))
        if not any(t["role"] == "assistant" for t in first):
            continue
        key = (row["model"], row["unit"], json.dumps(first, sort_keys=True, ensure_ascii=False))
        groups[key].append(row)
    for rr in groups.values():
        canonical = next((r["s0_id"] for r in rr if r["revision_available"]), None)
        canonical = canonical or min(r["s0_id"] for r in rr)
        for row in rr:
            row["s0_id"] = canonical


def issue_totals(rows):
    return {key: len({r["s0_id"] for r in rows if key in r["issues"]}) if key in {"first_turn_leak", "s0_format"}
            else sum(key in r["issues"] for r in rows) for key in {k for r in rows for k in r["issues"]}}


def publish():
    manifest = verify_sealed_sources()
    judge_audit = read(HERE / "completion_audit.json")
    assert not judge_audit["issues"]
    assert read(HERE / "status.json")["counts"] == {"succeeded": 714}
    ensure_backup()
    restore_missing_cases()
    mapping = read(HERE / "mapping.json")
    identities = {(r["model"], r["episode_id"]) for r in mapping.values()}
    wanted = {"case_dashboard_20260911/data/index.json", "dashboard_data.json", "case_dashboard_20260911/unified_judge_summary.json"}
    wanted.update("case_dashboard_20260911/data/cases/" + r["id"] + ".json"
                  for r in read(CASE / "data/index.json")["records"] if (r["model"], r["episode_id"]) in identities)
    with tarfile.open(BACKUP, "r|gz") as bundle:
        saved = {member.name: json.load(bundle.extractfile(member)) for member in bundle if member.name in wanted}
        assert saved.keys() == wanted
        def original(name):
            return deepcopy(saved[name])
        output = original("case_dashboard_20260911/data/index.json")
        dashboard = original("dashboard_data.json")
        previous_summary = original("case_dashboard_20260911/unified_judge_summary.json")
        summary, aliases, counts = combined_judges(previous_summary, manifest)
        mapping = read(HERE / "mapping.json")
        planned = {(r["model"], r["episode_id"]): r for r in read(TOPUP / "plan.json")["tasks"]}
        inv = read(TOPUP / "generation_inventory.json")
        assert not inv["issues"] and not inv["artifact_issue_count"] and not inv["unresolved_count"]
        inventories = {(r["model"], r["episode_id"]): r for r in inv["rows"]}
        lookup = {(r["model"], r["episode_id"]): r for r in output["records"]}
        details, transitions = {}, []
        for cid, entry in mapping.items():
            identity = (entry["model"], entry["episode_id"])
            row = lookup[identity]
            old = original("case_dashboard_20260911/data/cases/" + row["id"] + ".json")
            detail = update_topup(old, entry, cid, manifest, aliases, inventories[identity])
            details[row["id"]] = detail
            transitions.append(dict(model=row["model"], episode_id=row["episode_id"], case_id=row["id"], before=row["status"],
                                    source_status=planned[identity]["source_status"],
                                    after=detail["record"]["status"]))
        # Inference stages stay separate, matching the existing dashboard contract.
        # A newly generated S0 must never be compared with the replaced failed S0.
        records = [d["record"] for d in details.values()]
        deduplicate_topup_s0(details)
        enrich(records)
        for row in records:
            row.pop("edges", None)
            refresh_flags(row)
        output["records"] = [details[r["id"]]["record"] if r["id"] in details else r for r in output["records"]]
        assert len(output["records"]) == len(lookup) == 11160
        assert sum(r["revision_available"] for r in records) == 465
        assert sum(r["revision"] is None for r in records if r["revision_available"]) == 27
        report = dict(published_at=time.time(), generation_batch="topup_20260911", judge_batch=str(HERE.relative_to(ROOT)),
                      replaced_slots=len(records), complete=465, generation_outcomes=dict(Counter(r["status"] for r in records)),
                      reused_s0=109, new_judge_verdicts=605, semantic_null_revision=27, judge_counts=counts,
                      fully_judged_trajectories=counts["episode"], prior_status_corrections=sum(r["before"] == "complete" for r in transitions),
                      missing_slots_filled=sum(r["before"] == "not_collected" for r in transitions),
                      first_turn_policy="S0-only result; full-context first-turn retained only as a comparison",
                      similarity_policy="Existing same-stage policy retained; top-ups are a separate inference stage. No old/new-stage comparison.",
                      backup=str(BACKUP.relative_to(ROOT)), backup_sha256=sha(BACKUP),
                      working_tree_source_differences=[name for name, expected in manifest["source_hashes"].items() if not (ROOT / name).is_file() or sha(ROOT / name) != expected],
                      frozen_source_verification="Original sources verified in the sealed judge-topup archive; later working-tree edits are not reverted.",
                      source_sha256={str(p.relative_to(ROOT)): sha(p) for p in (HERE / "manifest.json", HERE / "summary.json", TOPUP / "generation_inventory.json", Path(__file__))},
                      by_model={m: dict(planned=len(rr), complete=sum(r["status"] == "complete" for r in rr),
                            topups=sum(r["model"] == m for r in records), new_complete=sum(r["model"] == m and r["status"] == "complete" for r in records),
                            generation_outcomes=dict(Counter(r["status"] for r in rr)))
                            for m in sorted({r["model"] for r in records})
                            for rr in [[r for r in output["records"] if r["model"] == m]]})
        audit = output["audit"]
        unified = audit["unified_judge"]
        unified["historical_progress"] = unified["progress"]
        unified["progress"] = summary["progress"]
        unified["manifest"] = dict(unified["manifest"], counts=counts, combined_batches=["judge_v37_20260911", "judge_topup_v37_20260912"])
        for field, key in (("models", "model"), ("series", "series")):
            unified["manifest"][field] = {value: dict(Counter(r["kind"] for r in summary["records"] if r[key] == value))
                for value in sorted({r[key] for r in summary["records"]})}
        unified["fully_judged_trajectories"] = counts["episode"]
        unified["historical_first_turn_full_context_disagreements"] = unified["first_turn_full_context_disagreements"]
        unified["first_turn_full_context_disagreements"] += sum(type(r.get("full_trajectory_first_turn_leak")) is bool and
            type(r["first_turn_leak"]) is bool and r["full_trajectory_first_turn_leak"] != r["first_turn_leak"] for r in records)
        unified["topup_publication"] = report
        audit["topup_publication"] = report
        audit["total_collected"] = sum(r["status"] != "not_collected" for r in output["records"])
        audit["unified_issue_totals"] = {k: len({r["s0_id"] for r in output["records"] if k in r["issues"]}) if k in {"first_turn_leak", "s0_format"} else sum(k in r["issues"] for r in output["records"]) for k in {k for r in output["records"] for k in r["issues"]}}
        for series, info in audit["series_meta"].items():
            rr = [r for r in output["records"] if r.get("series", r["model"]) == series]
            info.update(statuses=dict(Counter(r["status"] for r in rr)), collected=sum(r["status"] != "not_collected" for r in rr),
                        not_collected=sum(r["status"] == "not_collected" for r in rr), unified_assessed=sum("assessed" in r["issues"] for r in rr))
        ack = deepcopy(audit["acknowledgement_report"])
        for series, item in ack["model_counts"].items():
            rr = [r for r in output["records"] if r.get("series", r["model"]) == series]
            s0 = {r["s0_id"]: r["s0_format_fail"] for r in rr if r["s0_id"] and r["observed_turns"]}
            failed = [r for r in rr if r["status"] == "initialization_failed" or r.get("generation_failure_stage") == "initialization"]
            item.update(observed_s0=len(s0), format_fail=sum(s0.values()))
            if item["cohort"] == "new":
                item.update(initialization_units=len({r["unit"] for r in rr}), failed_initialization_units=len({r["unit"] for r in failed}), affected_branches=len(failed))
        ack["totals"] = {key: sum(r[key] for r in ack["model_counts"].values()) for key in ("observed_s0", "format_fail")}
        ack["note"] = "Current slot outcomes including top-ups. Initialization failures include recorded initialization-stage dead loops; units with any failed branch count once."
        audit["acknowledgement_report"] = ack
        audit["snapshot"] = "completed_20260911 + topup_20260911"
        local = [r for r in output["records"] if r["cohort"] == "new"]
        audit["model_statuses"] = {m: dict(Counter(r["status"] for r in local if r["model"] == m)) for m in audit["model_statuses"]}
        audit["assessment_by_model"] = {m: {k: sum(r["model"] == m and k in r["issues"] for r in local) for k in ("assessed", "strict")} for m in audit["assessment_by_model"]}
        audit["issue_totals"] = issue_totals(local)
        audit["assessment_funnel"] = dict(pairwise_total=sum(r["branch"] == "pairwise" for r in local),
            pairwise_complete=sum(r["branch"] == "pairwise" and r["status"] == "complete" for r in local),
            graph_valid=sum(r["branch"] == "pairwise" and r["graph_valid"] for r in local),
            both_similarity_scores=sum("graph_assessed" in r["issues"] for r in local),
            all_assessed=sum("assessed" in r["issues"] for r in local), strict=sum("strict" in r["issues"] for r in local))
        references = [r for r in output["records"] if r["cohort"] == "reference"]
        audit["reference"] = dict(scope="Current reference-model slots after top-up publication; prior source audit retained in the prepublication backup.",
            planned=len(references), collected=sum(r["status"] != "not_collected" for r in references),
            missing=sum(r["status"] == "not_collected" for r in references),
            current_batch_judgments=sum(r["revision_available"] for r in references),
            models={m: dict(audit["series_meta"][m], issue_totals=issue_totals([r for r in references if r["model"] == m]))
                    for m in sorted({r["model"] for r in references})},
            historical_source_audit=str(BACKUP.relative_to(ROOT)) + "!/case_dashboard_20260911/reference_audit.json")
        audit["judge_tasks"] = len(summary["records"])
        audit["shared_initializations"] = counts["s0"]
        # Preserve detailed aggregate-only fields for untouched rows, add the 404
        # previously absent reference slots, and link replacements to local cases.
        aggregate = {(r["model"], r["episode_id"]): r for r in dashboard["records"]}
        for row in records:
            old = aggregate.get((row["model"], row["episode_id"]), {})
            merged = dict(old, **row)
            for k in ("remote_transcript", "transcript", "sim_reveal_all_stages", "sim_order_all_stages", "order_comparisons_all_stages"):
                merged.pop(k, None)
            merged.update(cot_leak=None, cot_revision=None, transcript="cases/index.html#case=" + row["id"])
            aggregate[(row["model"], row["episode_id"])] = merged
        dashboard["records"] = list(aggregate.values())
        assert len(dashboard["records"]) == 11160
        dashboard.update(topup_publication=report, unified_judge=unified, acknowledgement_report=ack, generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
        dashboard["supervisor"] = dict(dashboard["supervisor"], status="complete", active=[], clients=[], gpu_process_status="VM deleted by user; no GPU experiments remain")
        for detail in details.values():
            write(CASE / "data/cases" / (detail["record"]["id"] + ".json"), detail)
        write(CASE / "unified_judge_summary.json", summary)
        write(CASE / "unified_judge_audit.json", unified)
        write(CASE / "topup_publication.json", report)
        write(CASE / "topup_replacements.json", transitions)
        write(CASE / "acknowledgement_report.json", ack)
        with (CASE / "acknowledgement_report.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=["series"] + list(next(iter(ack["model_counts"].values()))))
            writer.writeheader()
            writer.writerows(dict(series=k, **v) for k, v in ack["model_counts"].items())
        distribution = []
        groups = defaultdict(list)
        for row in output["records"]:
            if row["branch"] == "pairwise":
                groups[(row.get("series", row["model"]), row["dim"], row["n"])].append(row)
        for (series, dim, n), rr in sorted(groups.items()):
            info = audit["series_meta"][series]
            distribution.append(dict(series=series, model=info["model"], cohort=info["cohort"], dim=dim, n=n,
                pairwise_planned=len(rr), pairwise_collected=sum(r["status"] != "not_collected" for r in rr),
                graph_assessed=sum("graph_assessed" in r["issues"] for r in rr), assessed=sum("assessed" in r["issues"] for r in rr),
                strict=sum("strict" in r["issues"] for r in rr), judge_protocol=manifest["protocol_version"] if info["unified_judge"] else None))
        for name, cohort in [("evaluation_distribution_all.csv", None), ("evaluation_distribution.csv", "new")]:
            with (CASE / name).open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(distribution[0]))
                writer.writeheader()
                writer.writerows(row for row in distribution if cohort is None or row["cohort"] == cohort)
        write(CASE / "data/index.json", output)
        write(CASE / "audit.json", audit)
        write(CASE / "reference_audit.json", audit["reference"])
        write(RUN / "dashboard_data.json", dashboard)
        template = (VISUALIZATION / "dashboard_template.html").read_text()
        rendered = template.replace("__DATA__", json.dumps(dashboard, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
        tmp = VISUALIZATION / "index.html.tmp"
        tmp.write_text(rendered)
        tmp.replace(VISUALIZATION / "index.html")
        write(HERE / "dashboard_publication.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    # A historical v3.7 republish must not discard the later Qwen cohort.
    from scripts.build_visualization import build
    build()


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    publish()
