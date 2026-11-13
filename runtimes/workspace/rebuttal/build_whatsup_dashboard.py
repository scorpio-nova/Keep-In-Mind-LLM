"""Build an offline, self-contained viewer from saved results (no model calls)."""
import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "whatsup_pilot"


def main():
    manifest = json.loads((DATA / "manifest.json").read_text())
    index = {c["case_id"]: c for c in manifest["cases"]}
    runs, cases = {}, []
    for split in ["pilot", "development"]:
        run = DATA / "runs" / f"sqz_qwen36_35b_{split}_20261107"
        report = json.loads((run / "results.json").read_text())
        assert report["completed"] == report["expected"]
        runs[split] = {k: v for k, v in report.items() if k != "results"}
        runs[split]["analysis"] = json.loads((run / "analysis.json").read_text())
        for row in report["results"]:
            source = index[row["case_id"]]
            image = (DATA / source["local_image"]).read_bytes()
            assert hashlib.sha256(image).hexdigest() == row["image_sha256"]
            records = {a: json.loads((run / "requests" / (row["case_id"] + "_" + a + ".json")).read_text())
                       for a in ["note", "G1", "G2", "G3", "G4"]}
            for a in ["G2", "G4"]:
                assert records[a]["note_sha256"] == hashlib.sha256(row["note"].encode()).hexdigest()
            cases.append({**row, "object_a": source["object_a"], "object_b": source["object_b"],
                          "source_image_path": source["source_image_path"], "records": records,
                          "image": "data:image/jpeg;base64," + base64.b64encode(image).decode()})
    payload = json.dumps({"runs": runs, "cases": cases}, ensure_ascii=False, separators=(",", ":"))
    # Data is inert JSON; escape closing script sequences from raw model text.
    payload = payload.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    template = (ROOT / "whatsup_dashboard_template.html").read_text()
    output = DATA / "dashboard" / "index.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__DASHBOARD_DATA__", payload))
    print(json.dumps({"output": str(output), "cases": len(cases), "runs": list(runs), "bytes": output.stat().st_size}))


if __name__ == "__main__":
    main()
