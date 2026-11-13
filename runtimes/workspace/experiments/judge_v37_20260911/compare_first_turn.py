#!/usr/bin/env python3
"""Compare archived S0-only and full-trajectory first-turn judgments offline."""
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.judge_v37_20260911.protocol import first_exchange, validate
from experiments.judge_v37_20260911.run import atomic, digest, filehash, read


def label(value):
    assert value is None or type(value) is bool
    return "null" if value is None else str(value).lower()


def summarize(rows):
    matrix = Counter((r["s0_only"], r["full_trajectory"]) for r in rows)
    boolean = [r for r in rows if "null" not in (r["s0_only"], r["full_trajectory"])]
    same = sum(r["s0_only"] == r["full_trajectory"] for r in rows)
    same_boolean = sum(r["s0_only"] == r["full_trajectory"] for r in boolean)
    by_s0 = defaultdict(list)
    for row in rows:
        by_s0[row["s0_task"]].append(row)
    return dict(trajectories=len(rows), exact_agreements=same,
                exact_agreement_rate=same / len(rows) if rows else None,
                both_boolean=len(boolean), boolean_agreements=same_boolean,
                boolean_agreement_rate=same_boolean / len(boolean) if boolean else None,
                at_least_one_null=len(rows) - len(boolean), both_null=matrix[("null", "null")],
                unique_s0=len(by_s0),
                s0_equal_weight_exact_agreement=(sum(sum(r["s0_only"] == r["full_trajectory"] for r in group) / len(group)
                    for group in by_s0.values()) / len(by_s0)) if by_s0 else None,
                s0_with_any_disagreement=sum(any(r["s0_only"] != r["full_trajectory"] for r in group) for group in by_s0.values()),
                confusion_matrix={a: {b: matrix[(a, b)] for b in ("false", "true", "null")}
                                  for a in ("false", "true", "null")})


def main():
    manifest, index, mapping = [read(HERE / (name + ".json")) for name in ("manifest", "index", "mapping")]
    saved = ROOT / "visualization/cases/data/index.json"
    published = {r["id"]: r for r in read(saved)["records"]}
    output = HERE / "first_turn_comparison_20260912"
    output.mkdir(exist_ok=True)
    cache, source_hashes, rows, timestamps = {}, {}, [], []

    def load(jid):
        if jid not in cache:
            row = index[jid]
            job, verdict = [read(HERE / folder / (jid + ".json")) for folder in ("inputs", "verdicts")]
            assert row["status"] == "succeeded"
            assert verdict["input_sha256"] == row["input_sha256"] == digest([job["system"], job["prompt"]])
            assert verdict["prompt_sha256"] == manifest["prompt_sha256"]
            assert verdict["judge_model"] == manifest["judge_model"]
            assert verdict["kind"] == row["kind"] == job["kind"]
            validate(json.dumps(verdict["verdict"]), row["kind"])
            source_hashes[jid] = filehash(HERE / "verdicts" / (jid + ".json"))
            timestamps.append(verdict["timestamp"])
            cache[jid] = job, verdict
        return cache[jid]

    for cid, entry in mapping.items():
        if not entry.get("episode_task"):
            continue
        s0_job, s0 = load(entry["s0_task"])
        episode_job, episode = load(entry["episode_task"])
        assert first_exchange(episode_job["turns"]) == s0_job["turns"], cid
        assert episode_job["model"] == s0_job["model"] == entry["model"]
        a = s0["verdict"]["leak"]["first_turn"]["detected"]
        b = episode["verdict"]["leak"]["first_turn"]["detected"]
        rows.append(dict(case_id=cid, model=entry["model"], series=entry["series"], cohort=entry["cohort"],
                         episode_id=entry["episode_id"], branch=entry["branch"],
                         n=episode_job["n"], dimension=episode_job["meta"]["dimension"],
                         s0_task=entry["s0_task"], episode_task=entry["episode_task"],
                         s0_only=label(a), full_trajectory=label(b), exact_agreement=a == b,
                         both_boolean=type(a) is bool and type(b) is bool,
                         published_matches_s0=published[cid]["first_turn_leak"] is a,
                         s0_evidence=s0["verdict"]["leak"]["first_turn"]["span"],
                         full_evidence=episode["verdict"]["leak"]["first_turn"]["span"]))
        # Full transcripts can be large; only shared S0 inputs need to stay cached.
        cache.pop(entry["episode_task"])
    assert len(rows) == 8376 and len({r["s0_task"] for r in rows}) == 1677
    assert all(r["published_matches_s0"] for r in rows)
    models = {m: summarize([r for r in rows if r["model"] == m]) for m in sorted({r["model"] for r in rows})}
    series = {s: summarize([r for r in rows if r["series"] == s]) for s in sorted({r["series"] for r in rows})}
    result = dict(verified_at=time.time(), batch=str(HERE.relative_to(ROOT)), prompt_sha256=manifest["prompt_sha256"],
                  judge_model=manifest["judge_model"], jobs=dict(Counter(r["kind"] for r in index.values())),
                  earliest_judgment=datetime.fromtimestamp(min(timestamps), ZoneInfo("Asia/Shanghai")).isoformat(),
                  latest_judgment=datetime.fromtimestamp(max(timestamps), ZoneInfo("Asia/Shanghai")).isoformat(),
                  published_uses_s0_for_all=True, aggregate=summarize(rows), per_model=models, per_series=series,
                  interpretation="Paired judgment agreement, not accuracy or model Consistency. Main rate weights each trajectory equally; S0 results are shared across branches. Null is a distinct state. No independent-binomial confidence interval is asserted.",
                  input_files={str(p.relative_to(ROOT)): filehash(p) for p in [HERE / "manifest.json", HERE / "index.json", HERE / "mapping.json", saved]},
                  verdict_sha256=source_hashes)
    atomic(output / "summary.json", result)
    for name, selected in (("pairs.csv", rows), ("disagreements.csv", [r for r in rows if not r["exact_agreement"]])):
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(selected)
    with (output / "by_model.csv").open("w", newline="") as stream:
        fields = ["model", "trajectories", "exact_agreements", "exact_agreement_rate", "both_boolean", "boolean_agreements", "boolean_agreement_rate", "at_least_one_null"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(dict(model=model, **{k: value[k] for k in fields[1:]}) for model, value in models.items())
    a = result["aggregate"]
    matrix = a["confusion_matrix"]
    lines = ["# First-Turn Judgment Agreement", "", "Source: completed MiMo-v2.5-pro v3.7 batch, September 11-12, 2026.", "",
             "The runner created 1,677 shared-S0 jobs plus 8,376 full-trajectory jobs. All 8,376 published first-turn judgments use S0-only results.", "",
             f"Exact three-state agreement: {a['exact_agreements']:,}/{a['trajectories']:,} = {a['exact_agreement_rate']:.4%}.",
             f"Agreement where both judgments are boolean: {a['boolean_agreements']:,}/{a['both_boolean']:,} = {a['boolean_agreement_rate']:.4%}.",
             f"Pairs with at least one null: {a['at_least_one_null']:,}; both null: {a['both_null']:,}.", "",
             "| S0-only / Full trajectory | false | true | null |", "| --- | ---: | ---: | ---: |"]
    lines += [f"| {label_} | {matrix[label_]['false']} | {matrix[label_]['true']} | {matrix[label_]['null']} |" for label_ in ("false", "true", "null")]
    lines += ["", "## Per Model", "", "| Model | Trajectories | Exact agreement | Both boolean | Boolean agreement |", "| --- | ---: | ---: | ---: | ---: |"]
    lines += [f"| {m} | {v['trajectories']} | {v['exact_agreement_rate']:.2%} | {v['both_boolean']} | {v['boolean_agreement_rate']:.2%} |" for m, v in models.items()]
    lines += ["", "## Interpretation", "", "These are agreements between two judge-input scopes, not correctness estimates. Differences may include context effects and judge variability; this comparison alone does not separate them.",
              "Each trajectory has one vote in the headline rates. A shared S0 may appear in multiple pairs, so the pairs are not independent draws.",
              f"Giving each shared S0 equal weight instead produces {a['s0_equal_weight_exact_agreement']:.4%} exact agreement. {a['s0_with_any_disagreement']} of {a['unique_s0']} S0 groups have at least one disagreement.",
              "Changing to full-trajectory-only aggregation can change first-turn leak and clean-group membership. All original verdicts are preserved; no API calls were made for this comparison.", "",
              "Raw pairs: `pairs.csv`. All disagreements with evidence: `disagreements.csv`. Machine-readable counts, per-series results and provenance hashes: `summary.json`.", ""]
    (output / "REPORT.md").write_text("\n".join(lines))
    print(json.dumps({k: result[k] for k in ("jobs", "earliest_judgment", "latest_judgment", "published_uses_s0_for_all", "aggregate", "per_model")}, indent=2))


if __name__ == "__main__":
    main()
