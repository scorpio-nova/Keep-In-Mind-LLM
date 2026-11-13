"""Same MiMo V3.8.1 screening protocol as the fourteen-model figures."""
from pathlib import Path
import hashlib
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rebuttal.naive_bias_20261107 import judge_recovery32k as executor
from src.judge_prompts import VERSION, JUDGE_SYSTEM, TEMPLATE

RUN = ROOT / 'rebuttal/glm52_nonthinking_20261111'
JUDGE = RUN / 'judge_mimo_v381'


if __name__ == '__main__':
    files = ['src/judge_prompts.py', 'src/analysis.py', 'src/sample_tags.py', 'src/response_json.py',
         'experiments/judge_v37_20260911/protocol.py', 'experiments/judge_v37_20260911/run.py',
         'rebuttal/naive_bias_20261107/judge_recovery32k.py']
    config = dict(judge_model='mimo-v2.6-pro', temperature=0, max_tokens=32768, protocol_version=VERSION,
         prompt_sha256=hashlib.sha256((JUDGE_SYSTEM + '\n\n' + TEMPLATE).encode()).hexdigest(),
         scope='All complete new official GLM-5.2 nonthinking S0 and episodes; no graph score selection',
         source_hashes={rel:hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in files})
    target = JUDGE / 'manifest.json'
    if target.exists():
        assert executor.read(target) == config
    else:
        executor.atomic(target, config)
        for rel in files:
            dest = JUDGE / 'executed_sources' / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((ROOT / rel).read_bytes())
    executor.JUDGE = JUDGE
    executor.judge_loop(time.time() + 24 * 3600, 3, 0)
