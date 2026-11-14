"""Trace the revised Figure 3 outcomes to retained generation source hashes."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from prsc.scoring import analyze
from prsc.trajectory_store import iter_episode_records


def canonical(edges):
    inverse = dict(LEFT="RIGHT", RIGHT="LEFT", NW="SE", SE="NW", NE="SW", SW="NE")
    return {tuple(sorted((a, b))): label if a < b else inverse[label] for a, b, label in edges}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, default=Path(__file__).resolve().parents[1] / "paper/rebuttal_snapshot")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.snapshot / "figures/data/randomized_behavior/outcomes.json.gz", "rt") as stream:
        outcomes = json.load(stream)
    wanted = {r["source_sha256"]: r for r in outcomes}
    if len(wanted) != len(outcomes):
        raise ValueError("Nonunique generation identities in figure snapshot")
    registry_root = Path(__file__).resolve().parents[1] / "data/evidence"
    registry = json.loads((registry_root / "registry.json").read_text())
    original_hashes = {}
    for part in registry["inventory"].get("parts", [registry["inventory"]]):
        with gzip.open(registry_root / part["path"], "rt") as stream:
            for line in stream:
                row = json.loads(line)
                original_hashes[row["path"]] = row["source_sha256"]
    checked, differences, crosswalk = set(), [], []
    counts = Counter()
    manifests = {}

    def scoring_metadata(record, path):
        meta = dict(record["meta"])
        if "branch" in meta and "queries" in meta:
            return meta
        relative = path.relative_to(args.evidence).as_posix()
        if "strong_randomized_v3_20261109" in relative:
            name = "experiments/strong_randomized_v3_20261109/manifest.json"
        elif "glm52_nonthinking_20261111" in relative:
            name = "rebuttal/glm52_nonthinking_20261111/manifest.json"
        elif "random_pairwise_selective_cyclic_20261110/sources" in relative:
            name = "frozen-revised-question-units"
        else:
            raise ValueError("Missing scoring metadata for " + relative)
        if name not in manifests:
            if name == "frozen-revised-question-units":
                with gzip.open(args.snapshot / "figures/data/randomized_behavior/question_units.json.gz", "rt") as stream:
                    manifests[name] = {"units": json.load(stream)}
            else:
                manifests[name] = json.loads((args.evidence / name).read_text())
        unit = next(u for u in manifests[name]["units"] if u["id"] == record["unit_id"])
        branch = next(b for b in unit["branches"] if b["name"] == record["branch"])
        # Recover fields from the saved manifest, and require the actual
        # continuation prompts to match it before scoring the response.
        prompts = [t.get("content", "") for t in record["turns"] if t.get("role") == "user"][1:]
        if prompts != branch["prompts"][:len(prompts)]:
            raise ValueError("Transcript prompts disagree with saved task manifest")
        if "queries" in record and record["queries"] != branch["queries"]:
            raise ValueError("Saved queries disagree with task manifest")
        for field in ["dimension", "n_objects", "objects", "language", "initial_condition", "scenario"]:
            if field in meta and meta[field] != unit[field]:
                raise ValueError("Transcript metadata disagrees with saved task manifest")
            meta[field] = unit[field]
        meta.update(branch=branch["branch"], queries=branch["queries"], query_order=branch["query_order"])
        return meta

    def check(record, path, hashes):
        if not isinstance(record, dict):
            return
        if "record" in record and isinstance(record["record"], dict):
            hashes.append(record.get("source_hash"))
            record = record["record"]
        hashes += [record.get("source_sha256"), record.get("source_file_sha256")]
        matches = set(hashes) & wanted.keys()
        for key in matches - checked:
            if not isinstance(record.get("meta"), dict) or not isinstance(record.get("turns"), list):
                continue
            reference = wanted[key]
            status = record.get("status", {})
            status = status.get("status") if isinstance(status, dict) else status
            score = analyze(scoring_metadata(record, path), record["turns"], status)
            # This is the historical graph scorer. Any stricter parsing
            # differences remain visible in the audit rather than being fixed.
            for field in ["graph_valid", "consistent"]:
                if score[field] != reference[field]:
                    differences.append(dict(source_sha256=key, model=reference["model"], field=field, expected=reference[field], actual=score[field]))
            if score["graph_valid"] and canonical(score["edges"]) != {tuple(pair): label for pair, label in (reference["canonical"] or [])}:
                differences.append(dict(source_sha256=key, model=reference["model"], field="canonical_graph"))
            checked.add(key)
            counts[reference["model"]] += 1
            crosswalk.append(dict(source_sha256=key, model=reference["model"], episode_id=reference["episode_id"], transcript=str(path.relative_to(args.evidence))))

    roots = ["recovered/random_pairwise_v3_20261108/greedy/results",
             "recovered/strong_randomized_v3_20261109/greedy/results",
             "rebuttal/random_pairwise_selective_cyclic_20261110/sources",
             "rebuttal/glm52_nonthinking_20261111/results",
             "experiments/strong_randomized_v3_20261109/evaluation/mimo_v26pro_v381/sources"]
    for name in roots:
        root = args.evidence / name
        for record in iter_episode_records(root):
            check(record, root, [])
        for path in sorted(root.rglob("*.json")):
            rel = str(path.relative_to(args.evidence))
            raw = path.read_bytes()
            check(json.loads(raw), path, [original_hashes.get(rel), hashlib.sha256(raw).hexdigest()])
    missing = [dict(model=wanted[k]["model"], episode_id=wanted[k]["episode_id"], source_sha256=k) for k in wanted.keys() - checked]
    report = dict(status="pass" if not missing and not differences else "differences", expected=len(outcomes), transcripts=len(checked), models=dict(counts), missing=missing, differences=differences,
                  scope="Generation-source identity and graph rescoring; semantic screens remain the saved MiMo judgments, audited separately in the evidence.")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "crosswalk.json.gz").write_bytes(gzip.compress(json.dumps(crosswalk, separators=(",", ":")).encode(), mtime=0))
    print(json.dumps({k: report[k] for k in ["status", "expected", "transcripts", "models"]}))
    if missing or differences:
        print(f"{len(missing)} missing sources; {len(differences)} scoring differences")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
