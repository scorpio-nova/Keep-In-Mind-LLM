#!/usr/bin/env python3
"""Archive the single startup routing error and requeue only that failed job."""
from collections import Counter
import fcntl
import os
from pathlib import Path
import shutil
import time
from urllib.parse import urlparse

from run import HERE, read, atomic
from src.judge_client import load_claude_code_env


def main():
    with (HERE / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state, index = read(HERE / "status.json"), read(HERE / "index.json")
        assert state["status"] == "failed" and state["http_requests_this_run"] == 1 and not state["active"]
        failed = [r for r in index.values() if r["status"] == "failed"]
        assert len(failed) == 1 and failed[0]["http_status"] == 404
        assert failed[0]["attempts"] == 1
        assert not (HERE / "attempts").exists()
        load_claude_code_env()
        url = urlparse(os.environ["ANTHROPIC_BASE_URL"])
        assert url.scheme == "https" and url.hostname == "api.xiaomimimo.com" and url.path == "/anthropic"
        history = HERE / "runtime_history/startup_route_404"
        history.mkdir(parents=True, exist_ok=False)
        for name in ("manifest.json", "index.json", "status.json", "run.log", "completion_audit.json", "summary.json"):
            if (HERE / name).exists():
                shutil.copyfile(HERE / name, history / name)
        failed[0]["status"] = "pending"
        for name in ("error_type", "http_status"):
            failed[0].pop(name, None)
        atomic(HERE / "index.json", index)
        atomic(HERE / "runtime_routing.json", dict(updated_at=time.time(),
            endpoint_base=url.geturl(), endpoint_path=url.path + "/v1/messages",
            source="Existing Claude Code MiMo endpoint configuration; no credential values are persisted.",
            supersedes_manifest_endpoint_path="/v1/messages",
            startup_error=dict(http_status=404, logical_job=failed[0]["id"], requests=1,
                               provenance=str(history.relative_to(HERE))),
            policy="Prompt, judge model, inputs, output budget and pacing remain unchanged. Retry only the failed routing attempt."))
        atomic(HERE / "status.json", dict(status="requeued_after_route_fix", updated_at=time.time(),
            total=len(index), concurrency=100, counts=dict(Counter(r["status"] for r in index.values()))))
        print("Archived one 404 request; restored configured /anthropic/v1/messages route; requeued one job.")


if __name__ == "__main__":
    main()
