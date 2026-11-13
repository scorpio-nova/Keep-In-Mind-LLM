"""Bounded local process supervisor for the authorized 40-scene API experiment."""
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE / "ir3d_n40_20261108"


def save_status(value):
    path = ROOT / "SUITE_STATUS.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def main():
    profiles = json.loads((ROOT / "run_profiles.json").read_text())
    manifest_path = ROOT / "manifest.json"
    started = time.monotonic()
    while not manifest_path.exists():
        if time.monotonic()-started > 1800:
            raise TimeoutError("Data preparation did not finish within 30 minutes")
        time.sleep(2)
    manifest = json.loads(manifest_path.read_text())
    assert len(manifest["cases"]) == 40
    children, streams, status = {}, {}, {}
    try:
        for profile in profiles:
            output = Path(profile["output"])
            result_path = output / "results.json"
            if not result_path.exists():
                conf = profile["public_config"]
                report = {"scope": manifest["scope"], "model": profile["model"], "completed": 0, "expected": 40,
                          "run_id": conf.get("run_id", profile["model"]), "label": conf.get("label", profile["model"]),
                          "description_budget_words": conf.get("description_budget_words", 400), "results": []}
                result_path.write_text(json.dumps(report, indent=2))
            stream = (output / "execution.log").open("a")
            streams[profile["name"]] = stream
            command = [sys.executable, str(HERE / "run_ir3d_pilot.py"), "--config", profile["config_path"],
                       "--model", profile["model"], "--output", profile["output"], "--data-root", str(ROOT),
                       "--workers", str(profile["workers"])]
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            children[profile["name"]] = process
            status[profile["name"]] = {"pid": process.pid, "status": "running", "workers": profile["workers"]}
        save_status({"status": "running", "runs": status})
        print(json.dumps({"launched": len(children), "planned_scenes_each": 40}), flush=True)
        last = None
        while any(p.poll() is None for p in children.values()):
            if time.monotonic()-started > 10800:
                raise TimeoutError("Suite reached three-hour bound")
            snapshot = {}
            for profile in profiles:
                name = profile["name"]
                process = children[name]
                report = json.loads((Path(profile["output"]) / "results.json").read_text())
                status[name].update(completed=report["completed"], expected=40,
                                    status="running" if process.poll() is None else "complete" if process.returncode == 0 else "failed",
                                    exit_code=process.poll())
                snapshot[name] = report["completed"]
            save_status({"status": "running", "elapsed_seconds": round(time.monotonic()-started), "runs": status})
            if snapshot != last:
                print(json.dumps({"progress": snapshot}), flush=True)
                last = snapshot
            time.sleep(5)
        for name, process in children.items():
            status[name].update(status="complete" if process.returncode == 0 else "failed", exit_code=process.returncode)
        success = all(p.returncode == 0 for p in children.values())
        save_status({"status": "complete" if success else "some_runs_failed", "elapsed_seconds": round(time.monotonic()-started), "runs": status})
        if not success:
            raise SystemExit("Some runs failed; saved outputs retained for diagnosis")
    finally:
        for name, process in children.items():
            if process.poll() is None:
                process.terminate()
        for stream in streams.values():
            stream.close()


if __name__ == "__main__":
    main()
