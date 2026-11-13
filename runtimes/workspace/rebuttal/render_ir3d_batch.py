"""Render saved scene JSONs and record every success/failure; never executes model code."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent


def render(source, blender, run):
    image = run / "renders" / (source.stem + ".png")
    log = run / "renders" / (source.stem + ".log")
    if image.exists():
        return {"scene": source.name, "image": str(image.relative_to(run)), "status": "existing"}
    start = time.monotonic()
    with log.open("w") as stream:
        try:
            result = subprocess.run([str(blender), "--background", "--factory-startup", "-t", "4",
                                     "--python", str(ROOT / "render_ir3d_preview.py"), "--", str(source), str(image)],
                                    stdout=stream, stderr=subprocess.STDOUT, timeout=180)
            status = "ok" if result.returncode == 0 and image.exists() else "failed"
        except subprocess.TimeoutExpired:
            status = "timeout"
    return {"scene": source.name, "image": str(image.relative_to(run)) if image.exists() else None,
            "status": status, "elapsed_seconds": round(time.monotonic() - start, 2), "log": str(log.relative_to(run))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blender", type=Path, required=True)
    ap.add_argument("--run", type=Path, default=ROOT / "ir3d_pilot/runs/sqz_qwen36_35b_development_20261108")
    args = ap.parse_args()
    run = args.run
    scenes = sorted((run / "scenes").glob("*.json"))
    results = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for f in as_completed([pool.submit(render, s, args.blender.resolve(), run) for s in scenes]):
            row = f.result()
            results.append(row)
            (run / "render_results.json").write_text(json.dumps(results, indent=2))
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
