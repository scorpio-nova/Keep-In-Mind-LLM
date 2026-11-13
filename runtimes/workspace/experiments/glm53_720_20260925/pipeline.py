#!/usr/bin/env python3
"""Resume generation with GLM_API_KEY2, then score and judge with MIMO_API_KEY."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def credentials():
    values = {}
    for line in (ROOT / '.env').read_text().splitlines():
        if '=' in line and not line.lstrip().startswith('#'):
            key, value = line.split('=', 1)
            values[key.strip()] = value.strip().strip('\"\'')
    if not values.get('GLM_API_KEY2') or not values.get('MIMO_API_KEY'):
        raise RuntimeError('GLM_API_KEY2 and MIMO_API_KEY must be saved in project .env')
    env = os.environ.copy()
    env.update(ZHIPU_OFFICIAL_KEY=values['GLM_API_KEY2'],
               ZHIPU_BASE_URL='https://open.bigmodel.cn/api/paas/v4',
               ANTHROPIC_AUTH_TOKEN=values['MIMO_API_KEY'],
               ANTHROPIC_BASE_URL='https://api.xiaomimimo.com/anthropic')
    return env


def state(phase, **extra):
    value = dict(phase=phase, pid=os.getpid(), updated_at=time.time(),
                 generation_key_env='GLM_API_KEY2', judge_key_env='MIMO_API_KEY', **extra)
    temporary = HERE / 'pipeline_status.json.tmp'
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(HERE / 'pipeline_status.json')
    print(json.dumps(value), flush=True)


def main():
    concurrency = int(os.environ.get('GLM_EXPERIMENT_CONCURRENCY', '4'))
    if concurrency < 1:
        raise ValueError('GLM_EXPERIMENT_CONCURRENCY must be positive')
    with (HERE / 'pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            env = credentials()
            state('generation', concurrency=concurrency, generation_budget_policy='provider_max_131072_after_user_amendment', max_tokens=131072)
            subprocess.run([sys.executable, '-u', str(HERE / 'run_relaxed.py'), '--execute',
                            '--accept-unseeded-api', '--concurrency', str(concurrency)], cwd=ROOT, env=env, check=True)
            state('evaluation')
            subprocess.run([sys.executable, '-u', str(HERE / 'evaluate.py')],
                           cwd=ROOT, env=credentials(), check=True)
            state('complete', report=str(HERE / 'evaluation/REPORT.md'))
        except BaseException as exc:
            state('failed', error_type=type(exc).__name__, error=str(exc))
            raise


if __name__ == '__main__': main()
