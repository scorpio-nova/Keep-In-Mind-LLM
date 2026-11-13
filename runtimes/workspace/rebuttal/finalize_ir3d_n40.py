"""Wait for the bounded suite, score all available outputs, plot N curves, refresh UI."""
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ROOT = HERE / "ir3d_n40_20261108"
BLENDER = WORK / ".runtime/ir3d_blender/mount/Blender.app/Contents/MacOS/Blender"
PLOT_PYTHON = WORK / ".runtime/ir3d_plot_env/bin/python"


def run(command):
    subprocess.run([str(x) for x in command], cwd=WORK, check=True)


def main():
    started = time.monotonic()
    while True:
        status_file = ROOT / "SUITE_STATUS.json"
        if status_file.exists():
            status = json.loads(status_file.read_text())
            if status["status"] != "running":
                break
        if time.monotonic()-started > 11100:
            raise TimeoutError("Suite has not reached a terminal state")
        time.sleep(5)
    out = ROOT / "spatial_scoring_v1_20261108"
    run([BLENDER, "-b", "--python", HERE / "export_ir3d_scoring_geometry.py", "--", out / "geometry_cache.json", ROOT])
    run([sys.executable, HERE / "score_ir3d_results.py", "--data-root", ROOT])
    run([PLOT_PYTHON, HERE / "plot_ir3d_n_curves.py", "--data-root", ROOT])
    run([sys.executable, HERE / "build_ir3d_dashboard.py", "--data-root", ROOT,
         "--output", HERE / "whatsup_pilot/dashboard/ir3d-n40/index.html"])
    # Render requests already queue separately. Wait for the exact available scene set,
    # bounded so a failed Blender run never prevents numerical results being published.
    wait_started = time.monotonic()
    while time.monotonic()-wait_started < 1800:
        paths = list((ROOT / "runs").glob("*/scenes/*.json"))
        pending = [p for p in paths if not (p.parent.parent / "renders" / (p.stem+".png")).exists()]
        if not pending:
            break
        time.sleep(5)
    run([sys.executable, HERE / "build_ir3d_dashboard.py", "--data-root", ROOT,
         "--output", HERE / "whatsup_pilot/dashboard/ir3d-n40/index.html"])
    score = json.loads((out / "scores.json").read_text())
    record = {"status": "available_results_scored", "counts": score["counts"],
              "suite_status": status["status"], "curve_directory": str(ROOT / "curves"),
              "rendered": len(list((ROOT / "runs").glob("*/renders/*.png"))),
              "scene_jsons": len(list((ROOT / "runs").glob("*/scenes/*.json"))),
              "blocked_settings": [p.parent.name for p in (ROOT / "runs").glob("*/PROVIDER_STATUS.json")]}
    (ROOT / "FINALIZATION_STATUS.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
