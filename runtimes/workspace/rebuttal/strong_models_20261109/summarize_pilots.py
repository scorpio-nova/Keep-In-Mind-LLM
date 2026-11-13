"""Summarize saved pilot outputs; no model calls or semantic judger calls."""
import argparse
import collections
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    results = {}
    for directory in sorted(args.results.iterdir()) if args.results.exists() else []:
        if not directory.is_dir():
            continue
        manifest = json.loads((directory/"manifest.json").read_text()) if (directory/"manifest.json").exists() else {}
        cases = json.loads((directory/"summary.json").read_text()) if (directory/"summary.json").exists() else []
        controls = json.loads((directory/"given_world_controls.json").read_text()) if (directory/"given_world_controls.json").exists() else []
        calls = [json.loads(p.read_text()) for p in sorted((directory/"calls").glob("*.json"))]
        branches = [b for c in cases for b in c.get("branches", {}).values()]
        pairwise = [t for b in branches for t in b["calls"]]
        valid = [b for b in branches if b["complete_valid"] and b.get("consistent") is not None]
        results[directory.name] = {
            "status": manifest.get("status"), "calls": len(calls), "case_attempts": len(cases),
            "ack_exact": sum(c["s0_ack_exact"] for c in cases),
            "given_world_controls": controls,
            "finish_reasons": dict(collections.Counter(c["finish_reason"] for c in calls)),
            "tail_repetition_flags": sum(c["tail_repetition_flag"] for c in calls),
            "pairwise_json": {"valid": sum(t["json_valid"] for t in pairwise), "attempted": len(pairwise)},
            "pairwise_schema_and_order": {"valid": sum(t["schema_and_order_valid"] for t in pairwise), "attempted": len(pairwise)},
            "complete_branches": len(valid), "attempted_branches": len(branches),
            "consistent_complete_branches": sum(b["consistent"] for b in valid),
            "semantic_leakage": "no canonical paid judge; see *_MANUAL_AUDIT.json for limited manual inspection",
            "output_tokens": sum(c["output_tokens"] for c in calls),
            "generation_seconds": sum(c["seconds"] for c in calls),
            "gpu_peak_allocated_gib": manifest.get("gpu_peak_allocated_gib"),
            "cases": [{"case": c["case_id"], "ack_exact": c["s0_ack_exact"], "status": c["status"],
                       "reveal": c.get("reveal"), "cross_order_agreement": c.get("cross_order_agreement"),
                       "branches": {k: {x: b.get(x) for x in ["complete_valid", "consistent", "reveal_agreement"]}
                                    for k,b in c.get("branches",{}).items()}} for c in cases],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    for model, result in results.items():
        print(model, {k:v for k,v in result.items() if k not in {"cases", "given_world_controls"}})


if __name__ == "__main__":
    main()
