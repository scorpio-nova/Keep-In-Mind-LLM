"""Audit saved multi-model requests and retain empty/skipped outcomes explicitly."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "ir3d_pilot"
ARMS = ["G2_note", "G3_image", "G4_image_note"]


def main():
    reports = []
    for file in sorted((ROOT / "runs").glob("*/results.json")):
        run = file.parent
        result = json.loads(file.read_text())
        if result["completed"] != result["expected"]:
            continue
        requests = [json.loads(p.read_text()) for p in (run / "requests").glob("*.json")]
        audit = {"model": result["model"], "run_id": result.get("run_id", result["model"]),
                 "run_directory": run.name, "n_cases": len(result["results"]),
                 "requests": len(requests), "http_failures": sum(r.get("http_status") != 200 for r in requests),
                 "empty_contents": sum(not r.get("content") for r in requests),
                 "truncations": sum(any(c.get("finish_reason") == "length" for c in r.get("response", {}).get("choices", [])) for r in requests),
                 "retries": sum(len(r["attempts"]) > 1 for r in requests),
                 "returned_models": dict(Counter(r.get("response", {}).get("model", "unknown") for r in requests)),
                 "total_prompt_tokens": sum(r.get("response", {}).get("usage", {}).get("prompt_tokens", 0) for r in requests),
                 "total_completion_tokens": sum(r.get("response", {}).get("usage", {}).get("completion_tokens", 0) for r in requests),
                 "arms": {a: {"valid_json": 0, "correct_count": 0, "renders": 0, "skipped": 0} for a in ARMS}}
        for c in result["results"]:
            assert hashlib.sha256((ROOT / c["image"]).read_bytes()).hexdigest() == c["image_sha256"]
            for arm, summary in c["arms"].items():
                stats = audit["arms"][arm]
                if summary.get("reason") == "missing_note":
                    stats["skipped"] += 1
                    assert not c["note"]
                    assert not (run / "requests" / (c["case_id"] + "_" + arm + ".json")).exists()
                    continue
                rec = json.loads((run / "requests" / (c["case_id"] + "_" + arm + ".json")).read_text())
                assert rec["image_present"] == (arm != "G2_note")
                assert [m["role"] for m in rec["messages"]] == ["system", "user"]
                assert c["source_image"] not in rec["messages"][1]["content"]
                if arm in {"G2_note", "G4_image_note"}:
                    assert rec["messages"][1]["content"].count(c["note"]) == 1
                stats["valid_json"] += rec.get("valid_scene", False)
                stats["correct_count"] += rec.get("valid_scene", False) and len(rec.get("scene", {}).get("objects", [])) == c["n_objects"]
                stats["renders"] += (run / "renders" / (c["case_id"] + "_" + arm + ".png")).exists()
        (run / "multimodel_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2))
        reports.append(audit)
    (ROOT / "multimodel_summary.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2))
    print(json.dumps(reports, ensure_ascii=False))


if __name__ == "__main__":
    main()
