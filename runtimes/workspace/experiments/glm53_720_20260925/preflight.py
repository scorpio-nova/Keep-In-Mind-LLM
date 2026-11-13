#!/usr/bin/env python3
"""Three-call API check, kept outside the full experiment's denominators."""
from dataclasses import asdict, replace
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.glm53_720_20260925.run import HERE, SPEC, prepare
from scripts.run_inventory_grid import atomic_json, complete_turn
from src.runner import Turn, make_client, _build_transcript_for_replay


def main():
    manifest = prepare()
    unit = next(u for u in manifest['units'] if u['dimension'] == 2 and u['n_objects'] == 3 and u['language'] == 'en')
    initial = make_client(SPEC).call([{'role': 'user', 'content': unit['initial_prompt']}], unit['system'])
    atomic_json(HERE / 'preflight' / 'initialization.json', asdict(initial))
    assert complete_turn(initial) and initial.thinking, 'Preflight S0 must complete and expose thinking'
    print('S0 complete; thinking returned', flush=True)
    history = [Turn('user', unit['initial_prompt']), initial]
    for replay in (False, True):
        spec = replace(SPEC, replay_thinking=replay)
        messages = _build_transcript_for_replay(history, spec)
        messages.append({'role': 'user', 'content': unit['branches'][0]['prompts'][0]})
        result = make_client(spec).call(messages, unit['system'])
        atomic_json(HERE / 'preflight' / f'replay_{int(replay)}.json', asdict(result))
        assert complete_turn(result), f'Replay {replay} did not complete'
        assert result.raw_payload['history_reasoning_messages'] == int(replay)
        print(f'replay={replay}: complete; historical reasoning messages={int(replay)}', flush=True)
    atomic_json(HERE / 'preflight' / 'summary.json', {
        'status': 'passed', 'calls': 3, 'included_in_main_experiment': False,
        'unit': unit['id'], 'configuration_sha256': manifest['configuration_sha256'],
        'caveat': 'Successful requests verify endpoint compatibility, not hidden server internals or bitwise determinism',
    })


if __name__ == '__main__': main()
