"""Resume only service-failed beeAPI requests after the user restores balance.

Explicit command, never called automatically while the account is unfunded.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE / "ir3d_n40_20261108"


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def pid_running(pid):
    if not pid:
        return False
    try:
        result = subprocess.run(["ps", "-p", str(pid), "-o", "stat=", "-o", "args="], capture_output=True, text=True)
        return result.returncode == 0 and not result.stdout.lstrip().startswith("Z") and "run_ir3d_pilot.py" in result.stdout
    except ProcessLookupError:
        return False


def main():
    all_profiles = json.loads((ROOT / "run_profiles.json").read_text())
    profiles = [p for p in all_profiles if p["name"].startswith("beeapi_")]
    suite_path = ROOT / "SUITE_STATUS.json"
    suite = json.loads(suite_path.read_text())
    for profile in profiles:
        if pid_running(suite["runs"].get(profile["name"], {}).get("pid")):
            raise RuntimeError("A beeAPI run is already active; do not duplicate requests")
    processes, handles = {}, []
    renderer = None
    try:
        for profile in profiles:
            run = Path(profile["output"])
            status_path = run / "PROVIDER_STATUS.json"
            if status_path.exists():
                history = run / "failed_request_history"
                history.mkdir(exist_ok=True)
                archive = history / "provider_status_before_balance_resume.json"
                if not archive.exists():
                    archive.write_bytes(status_path.read_bytes())
                status_path.unlink()
            handle = (run / "execution.log").open("a")
            handles.append(handle)
            processes[profile["name"]] = subprocess.Popen([sys.executable, str(HERE / "run_ir3d_pilot.py"),
                "--config", profile["config_path"], "--model", profile["model"], "--output", profile["output"],
                "--data-root", str(ROOT), "--workers", str(profile["workers"]), "--retry-service-failures"],
                stdout=handle, stderr=subprocess.STDOUT)
            suite["runs"][profile["name"]] = {"pid": processes[profile["name"]].pid, "status": "running", "workers": profile["workers"]}
        suite["status"] = "running"
        atomic_json(suite_path, suite)
        render_handle = (ROOT / "beeapi_resume_render.log").open("a")
        handles.append(render_handle)
        renderer = subprocess.Popen([sys.executable, str(HERE / "render_ir3d_watch.py"), "--blender",
            str(HERE.parent / ".runtime/ir3d_blender/mount/Blender.app/Contents/MacOS/Blender"),
            "--max-seconds", "10800", "--runs", *[p["output"] for p in profiles]], stdout=render_handle, stderr=subprocess.STDOUT)
        started = time.monotonic()
        while True:
            if time.monotonic()-started > 10800:
                raise TimeoutError("Resumed suite reached three-hour bound")
            state = {n: {"pid": p.pid, "exit_code": p.poll()} for n, p in processes.items()}
            atomic_json(ROOT / "BEEAPI_RESUME_STATUS.json", {"status": "running", "runs": state})
            for profile in all_profiles:
                name = profile["name"]
                row = suite["runs"][name]
                report = json.loads((Path(profile["output"]) / "results.json").read_text())
                active = processes[name].poll() is None if name in processes else pid_running(row.get("pid"))
                row.update(completed=report["completed"], expected=40,
                           status="running" if active else "complete" if report["completed"] == 40 else "failed")
                if name in processes:
                    row["exit_code"] = processes[name].poll()
            atomic_json(suite_path, suite)
            if not any(p.poll() is None for p in processes.values()) and not any(pid_running(suite["runs"][p["name"]].get("pid")) for p in all_profiles if p["name"].startswith("sqz_")):
                break
            time.sleep(5)
        success = all(p.returncode == 0 for p in processes.values())
        atomic_json(ROOT / "BEEAPI_RESUME_STATUS.json", {"status": "complete" if success else "failed", "runs": {n: {"exit_code": p.returncode} for n,p in processes.items()}})
        suite["status"] = "complete" if success else "some_runs_failed"
        atomic_json(suite_path, suite)
        if not success:
            for profile in profiles:
                if processes[profile["name"]].returncode != 0:
                    (Path(profile["output"]) / "PROVIDER_STATUS.json").write_text(json.dumps({"status": "stopped_after_resume_failure", "reason": "Inspect saved request/execute logs; source outputs retained"}, indent=2))
        print("All beeAPI settings completed; generating scores, curves and dashboard.", flush=True)
        subprocess.run([sys.executable, str(HERE / "finalize_ir3d_n40.py")], check=True)
    finally:
        for p in processes.values():
            if p.poll() is None:
                p.terminate()
        for h in handles:
            h.close()


if __name__ == "__main__":
    main()
