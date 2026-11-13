#!/usr/bin/env python3
"""Publish the unified local dashboard without generation or judge API calls."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import sync_qwen3_4b_completion_outputs as qwen
from visualization.cases.build_orderings import build as build_orderings
from experiments.judge_qwen_v37_20260916 import publish as qwen_publish
from experiments.judge_v37_20260911.protocol import VERSION as PROTOCOL
from src.experiment_policy import apply_exclusions

VIS = ROOT / "visualization"
CASE = VIS / "cases"
SOURCE = qwen.SOURCE_EXPERIMENT
SCORING_AUDIT = qwen.RUN_ROOT / "scoring_revision_20260915.json"
METRIC_FIELDS = ("graph_valid", "relation_coverage", "consistent", "nontrivial", "exact_json",
                 "sim_reveal", "sim_order", "order_comparisons")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    qwen.atomic_json(path, value)


def identity(row):
    return row["model"], row["episode_id"]


def scoring_revision(before, after):
    """Keep the pre-unification scores once, while refreshing current comparisons."""
    prior = read(SCORING_AUDIT) if SCORING_AUDIT.exists() else {}
    original = prior.get("original_records") or [
        {k: r.get(k) for k in ("model", "episode_id", *METRIC_FIELDS)}
        for r in before if r.get("source_experiment") == SOURCE]
    assert len(original) == 1440, "Original Qwen metrics are required for the revision audit"
    lookup = {identity(r): r for r in after if r.get("source_experiment") == SOURCE}
    changes = []
    for old in original:
        new = lookup[identity(old)]
        for field in METRIC_FIELDS:
            a, b = old[field], new.get(field)
            equal = abs(a - b) <= 1e-12 if type(a) in (int, float) and type(b) in (int, float) else a == b
            if not equal:
                changes.append(dict(model=old["model"], episode_id=old["episode_id"], field=field, before=a, after=b))
    sources = [ROOT / "experiments/recurrent720_20260908/api_reference_20260911/scoring.py",
               ROOT / "src/response_json.py", ROOT / "src/analysis.py"]
    audit = dict(source_experiment=SOURCE, authorization="2026-09-15: use the current shared scoring code",
        old_policy="report._sim_any -> src.analysis.sim; intersection-only edge agreement; permissive parser",
        new_policy="scoring.analyze + enrich; complete unique legal query answers, matching S0 and edge sets",
        original_records=original, changes=changes, changed_fields=dict(Counter(c["field"] for c in changes)),
        changed_cases=len({c["episode_id"] for c in changes}),
        changed_similarity_cases=len({c["episode_id"] for c in changes if c["field"] in {"sim_reveal", "sim_order"}}),
        scorer_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        raw_data_and_judge_verdicts="unchanged")
    write(SCORING_AUDIT, audit)
    with SCORING_AUDIT.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", "episode_id", "field", "before", "after"])
        writer.writeheader()
        writer.writerows(changes)
    return {k: audit[k] for k in ("changed_cases", "changed_similarity_cases", "changed_fields")}


def update_audit(audit, rows):
    audit.update(scope="All retained experiment cohorts; archived models excluded by default",
                 trajectories=len(rows), active_trajectories=sum(r.get("lifecycle") != "archived" for r in rows))
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.get("series", row["model"])].append(row)
    for key, rr in grouped.items():
        info = audit.setdefault("series_meta", {}).setdefault(key, {})
        if rr[0].get("source_experiment") == SOURCE:
            info.update(label=rr[0]["model"] + " / Sep 12", model=rr[0]["model"], cohort="new",
                        group=rr[0]["group"], target=len(rr), temperature=0, replay=rr[0]["replay"],
                        repetitions=2, archived=False, unified_judge=True, judge_protocol=PROTOCOL)
        info.update(statuses=dict(Counter(r["status"] for r in rr)),
                    collected=sum(r["status"] != "not_collected" for r in rr),
                    not_collected=sum(r["status"] == "not_collected" for r in rr),
                    unified_assessed=sum("assessed" in r["issues"] for r in rr))
    audit["models"] = list(grouped)
    audit["protocols"] = {}
    for protocol in sorted({r["judge_protocol"] for r in rows}):
        rr = [r for r in rows if r["judge_protocol"] == protocol and r.get("lifecycle") != "archived"]
        audit["protocols"][protocol] = dict(trajectories=len(rr), models=sorted({r["model"] for r in rr}),
            judge_tasks=audit["unified_judge"]["progress"]["total"],
            following_turn_leak_assessed=protocol.startswith("v3.7"))
    local = [r for r in rows if r["cohort"] == "new"]
    audit["model_statuses"] = {m: dict(Counter(r["status"] for r in local if r["model"] == m)) for m in sorted({r["model"] for r in local})}
    audit["assessment_by_model"] = {m: {k: sum(k in r["issues"] for r in local if r["model"] == m) for k in ("assessed", "strict")} for m in audit["model_statuses"]}
    audit["assessment_funnel"] = dict(pairwise_total=sum(r["branch"] == "pairwise" for r in local),
        pairwise_complete=sum(r["branch"] == "pairwise" and r["status"] == "complete" for r in local),
        graph_valid=sum(r["branch"] == "pairwise" and r["graph_valid"] for r in local),
        both_similarity_scores=sum("graph_assessed" in r["issues"] for r in local),
        all_assessed=sum("assessed" in r["issues"] for r in local), strict=sum("strict" in r["issues"] for r in local))
    for field, selected in (("issue_totals", local), ("unified_issue_totals", rows)):
        audit[field] = {key: len({r["s0_id"] for r in selected if key in r["issues"]})
            if key in {"s0_format", "first_turn_leak"} else sum(key in r["issues"] for r in selected)
            for key in sorted({k for r in selected for k in r["issues"]})}


def write_distribution(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["branch"] == "pairwise":
            groups[(row.get("series", row["model"]), row["dim"], row["n"], row["judge_protocol"])].append(row)
    distribution = [dict(series=series, model=rr[0]["model"], cohort=rr[0]["cohort"], dim=dim, n=n,
        pairwise_planned=len(rr), pairwise_collected=sum(r["status"] != "not_collected" for r in rr),
        graph_assessed=sum("graph_assessed" in r["issues"] for r in rr),
        assessed=sum("assessed" in r["issues"] for r in rr), strict=sum("strict" in r["issues"] for r in rr),
        judge_protocol=protocol) for (series, dim, n, protocol), rr in sorted(groups.items())]
    for name, cohort in (("evaluation_distribution_all.csv", None), ("evaluation_distribution.csv", "new")):
        with (CASE / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(distribution[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(r for r in distribution if cohort is None or r["cohort"] == cohort)


def build():
    index_path = CASE / "data/index.json"
    if not index_path.exists():
        raise FileNotFoundError("Restore the sealed baseline first: python3 experiments/judge_topup_v37_20260912/publish_dashboard.py")
    output = read(index_path)
    baseline = [r for r in output["records"] if r.get("source_experiment") != SOURCE]
    assert len(baseline) == 11160, "Unexpected baseline scope; confirm the new cohort before publication"
    details, jobs = qwen_publish.cases()
    rows = baseline + [d["record"] for d in details]
    apply_exclusions(rows, output["audit"])
    lookup = {identity(r): r for r in rows}
    assert len(lookup) == len({r["id"] for r in rows}) == len(rows)
    assert set(read(CASE / "case_numbers.json")["cases"].values()) <= {r["id"] for r in rows}
    main = read(qwen.MAIN_DASHBOARD)
    revision = scoring_revision(main["records"], rows)
    aggregate = {identity(r): r for r in main["records"] if r.get("source_experiment") != SOURCE}
    assert aggregate.keys() <= lookup.keys(), "Unpublished aggregate cases would be lost"
    main["records"] = [dict(aggregate.get(identity(r), {}), **r, transcript="cases/index.html#case=" + r["id"]) for r in rows]
    for row in main["records"]:
        row.pop("remote_transcript", None)
        row.update(cot_leak=None, cot_revision=None)
    for model, info in qwen.MODEL_META.items():
        if not any(m.get("id") == model and m.get("source_batch") == SOURCE for m in main["models"]):
            main["models"].append(dict(id=model, **info, source_batch=SOURCE))
    summary, unified_audit = qwen_publish.combined_summary(rows, jobs)
    output["audit"]["unified_judge"] = unified_audit
    update_audit(output["audit"], rows)
    main["visualization"] = dict(entry="visualization/index.html", case_count=len(rows),
        protocols=output["audit"]["protocols"], judge_updated_at=unified_audit["progress"]["updated_at"])
    main["model_disposition"] = output["audit"].get("model_disposition", {})
    main["expected_new"] = sum(r["cohort"] == "new" for r in rows)
    output["records"] = rows
    # Input, identity and S0 checks finish before publishing viewing files.
    for detail in details:
        write(CASE / "data/cases" / (detail["record"]["id"] + ".json"), detail)
    for row in baseline:
        if row.get("exclusion_reason"):
            path = CASE / "data/cases" / (row["id"] + ".json")
            detail = read(path)
            detail["record"] = row
            write(path, detail)
    write(index_path, output)
    write(CASE / "audit.json", output["audit"])
    write(CASE / "unified_judge_summary.json", summary)
    write(CASE / "unified_judge_audit.json", unified_audit)
    write_distribution(rows)
    orderings = build_orderings(CASE)
    mismatches = orderings["audit"]["score_mismatches"]
    main["visualization"]["metric_audit"] = dict(mismatched_cases=len({r["id"] for r in mismatches}),
        mismatch_items=len(mismatches), policy="shared_scoring_recomputed", revision=revision)
    write(qwen.MAIN_DASHBOARD, main)
    template = (VIS / "dashboard_template.html").read_text()
    assert template.count("__DATA__") == 1
    rendered = template.replace("__DATA__", json.dumps(main, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
    tmp = VIS / "index.html.tmp"
    tmp.write_text(rendered)
    tmp.replace(VIS / "index.html")
    from scripts.build_dashboard_view import build as build_view, build_offline
    build_view(VIS)
    build_offline(VIS)
    print(json.dumps(main["visualization"], ensure_ascii=False))


def exclusions_only():
    """Update inclusion on published evidence without loading a new judge protocol."""
    index_path = CASE / "data/index.json"
    output = read(index_path)
    rows, audit = output["records"], output["audit"]
    apply_exclusions(rows, audit)
    audit["active_trajectories"] = sum(r.get("lifecycle") != "archived" for r in rows)
    audit["scope"] = "Retained evidence; archived models excluded from active comparisons"
    for protocol, info in audit.get("protocols", {}).items():
        active = [r for r in rows if r.get("lifecycle") != "archived" and r.get("judge_protocol") == protocol]
        info.update(trajectories=len(active), models=sorted({r["model"] for r in active}))
    main = read(qwen.MAIN_DASHBOARD)
    apply_exclusions(main["records"], main)
    main.setdefault("visualization", {})["active_case_count"] = audit["active_trajectories"]
    main["visualization"]["protocols"] = audit.get("protocols", {})
    for row in rows:
        if row.get("exclusion_reason"):
            path = CASE / "data/cases" / (row["id"] + ".json")
            detail = read(path)
            detail["record"] = row
            write(path, detail)
    write(index_path, output)
    write(CASE / "audit.json", audit)
    write(qwen.MAIN_DASHBOARD, main)
    template = (VIS / "dashboard_template.html").read_text()
    assert template.count("__DATA__") == 1
    (VIS / "index.html").write_text(template.replace("__DATA__", json.dumps(main, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")))
    build_orderings(CASE)
    from scripts.build_dashboard_view import build as build_view, build_offline
    build_view(VIS)
    build_offline(VIS)
    print(json.dumps({"retained": len(rows), "active": audit["active_trajectories"]}))


if __name__ == "__main__":
    if "--exclusions-only" in sys.argv:
        exclusions_only()
    else:
        build()
