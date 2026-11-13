"""Resume only the frozen MiMo evaluation; never restart GLM generation."""
import fcntl
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.glm53_720_20260925 import evaluate, pipeline

if __name__ == '__main__':
    with (HERE/'pipeline.lock').open('a') as pipeline_lock, (HERE/'evaluation/.lock').open('a') as judge_lock:
        for handle in (pipeline_lock, judge_lock):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pipeline.state('evaluation', resumed=True)
        try:
            evaluate.main()
            pipeline.state('complete', report=str(HERE/'evaluation/REPORT.md'))
        except BaseException as exc:
            pipeline.state('failed', error_type=type(exc).__name__, error=str(exc))
            raise
