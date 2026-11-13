"""Recompute frozen-paper graph scores and trace saved semantic verdicts offline."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from prsc.scoring import analyze, digest
from prsc.trajectory_store import iter_episode_records


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--release", type=Path, default=Path(__file__).resolve().parents[1] / "data/releases/paper-final-v37")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with gzip.open(args.release / "observations.json.gz", "rt") as stream:
        frozen = json.load(stream)["trajectories"]
    expected = {r["id"]: r for r in frozen}
    checks, differences, crosswalk = Counter(), [], []
    base = args.evidence
    verdict_index = defaultdict(list)
    for folder in (base / "experiments").rglob("verdicts"):
        for path in folder.glob("*.json"):
            verdict_index[path.stem].append(path)
    rows = {}
    for path in sorted((base / "visualization/cases/data/cases").glob("*.json")):
        if path.stem not in expected:
            continue
        case = read(path)
        rows[path.stem] = (case, path)
    overlay = base / "experiments/glm53_720_20260925"
    raw = {r["episode_id"]: r for r in iter_episode_records(overlay / "recovery_after_recharge/results")}
    mapping = read(overlay / "evaluation_recovered/mapping.json")
    for episode_id, case in raw.items():
        cid = digest(episode_id)[:24]
        if cid in expected:
            case["record"] = {"id": cid}
            case["_mapping"] = mapping[cid]
            rows[cid] = (case, overlay / "recovery_after_recharge/results/glm-5.3/episodes.jsonl")
    for cid, reference in expected.items():
        if cid not in rows:
            differences.append(dict(id=cid, field="transcript", reason="missing"))
            continue
        case, path = rows[cid]
        state = case["status"]
        status = state["status"] if isinstance(state, dict) else state
        score = analyze(case["meta"], case["turns"], status)
        y = float(score["consistent"]) if score["graph_valid"] and isinstance(score["consistent"], bool) else None
        checks["transcripts"] += 1
        checks[reference["model"]] += 1
        if y != reference["y"]:
            differences.append(dict(id=cid, field="y", expected=reference["y"], actual=y))
        verdict_paths = []
        for field, location, axis in [("first_turn_leak", "first_turn_judge", "first_turn"),
                                      ("following_turn_leak", "following_turn_judge", "following_turn"),
                                      ("revision", "later_turn_judge", None)]:
            if "_mapping" in case:
                task = case["_mapping"].get("s0_task" if field == "first_turn_leak" else "episode_task")
                vp = overlay / "evaluation_recovered/verdicts" / (str(task) + ".json")
            else:
                evidence = case.get(location) or {}
                task = evidence.get("source_task") or evidence.get("id")
                batch = evidence.get("judge_batch")
                vp = base / batch / "verdicts" / (str(task) + ".json") if batch and task else None
                if vp is None or not vp.exists():
                    candidates = []
                    for candidate in verdict_index.get(task, []):
                        value = read(candidate)
                        if evidence.get("prompt_sha256") and value.get("prompt_sha256") != evidence["prompt_sha256"]:
                            continue
                        if evidence.get("input_sha256") and value.get("input_sha256") != evidence["input_sha256"]:
                            continue
                        candidates.append((candidate, value))
                    signatures = {json.dumps([v.get("input_sha256"), v.get("verdict")], sort_keys=True) for _, v in candidates}
                    if len(signatures) == 1:
                        vp = sorted(candidates, key=lambda x: str(x[0]))[0][0]
                    elif len(signatures) > 1:
                        differences.append(dict(id=cid, field=field, reason="ambiguous verdict inputs"))
                        continue
            if vp is None or not vp.exists():
                if reference[field] is not None:
                    differences.append(dict(id=cid, field=field, reason="missing verdict"))
                continue
            verdict = read(vp)
            actual = verdict["verdict"]["leak"][axis]["detected"] if axis else verdict["verdict"]["revision"]["detected"]
            checks["saved_verdict_fields"] += 1
            verdict_paths.append(str(vp.relative_to(base)))
            if actual != reference[field]:
                differences.append(dict(id=cid, field=field, expected=reference[field], actual=actual))
            if "_mapping" not in case:
                summary = case.get(location) or {}
                if summary.get("input_sha256") and summary["input_sha256"] != verdict.get("input_sha256"):
                    differences.append(dict(id=cid, field="judge_input_sha256", reason="mismatch"))
        crosswalk.append(dict(id=cid, model=reference["model"], transcript=str(path.relative_to(base)), verdicts=sorted(set(verdict_paths))))
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status="pass" if not differences else "differences", expected=len(expected),
                  checks=dict(checks), differences=differences,
                  limitation="Semantic labels are audited against saved verdicts; no new LLM calls. Graph parser differences are reported, never silently patched.")
    (args.output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "crosswalk.json.gz").write_bytes(gzip.compress(json.dumps(crosswalk, separators=(",", ":")).encode(), mtime=0))
    print(json.dumps({k: report[k] for k in ["status", "expected", "checks"]}))
    if differences:
        print(f"{len(differences)} differences; see the audit file")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
