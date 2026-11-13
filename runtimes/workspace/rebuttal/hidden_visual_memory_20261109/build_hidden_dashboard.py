"""Local, self-contained viewer for raw development cases and isolation checks."""
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "ir3d_pilot"
RESULTS = ROOT / "eight_gpu_results"


def main():
    manifest = json.loads((DATA / "manifest.json").read_text())
    cases = []
    for case in manifest["cases"]:
        gt = json.loads((DATA / case["ground_truth"]).read_text())
        cases.append({**case, "original": "data:image/png;base64," + base64.b64encode((DATA / case["image"]).read_bytes()).decode(),
            "expected_order": [{"color": o["color"], "shape": o["shape"]} for o in sorted(gt["objects"], key=lambda o: o["pixel_coords"][0])]})
    records = {}
    for folder in RESULTS.iterdir() if RESULTS.exists() else []:
        if folder.is_dir():
            records[folder.name] = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    status_path = RESULTS / "PILOT_STATUS.json"
    payload = {"cases": cases, "records": records,
        "status": json.loads(status_path.read_text()) if status_path.exists() else {"status": "starting"}}
    final = RESULTS / "FINALIZATION_STATUS.json"
    if final.exists():
        payload["status"]["final_verdict"] = json.loads(final.read_text())["status"]
    template = ROOT / "hidden_dashboard_template.html"
    output = ROOT / "dashboard/index.html"
    output.parent.mkdir(exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(template.read_text().replace("__DATA__", json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")))
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
