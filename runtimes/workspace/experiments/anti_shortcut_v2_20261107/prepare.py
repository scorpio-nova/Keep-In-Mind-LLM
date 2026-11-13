"""Amend the frozen v1 grid without mutating any v1 source or evidence."""
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.anti_shortcut_v2_20261107.policies import pair_prompt, sampling_policy, VERSION

HERE = Path(__file__).resolve().parent


def main():
    old = json.loads((ROOT/'experiments/anti_shortcut_20261107/manifest.json').read_text())
    m = copy.deepcopy(old)
    defaults = json.loads((HERE/'sampling_defaults.json').read_text())
    m.update(run_id=HERE.name, amendment=VERSION, supersedes_configuration_sha256=old['configuration_sha256'],
             sampling_defaults=defaults, sampling_regimes=['greedy', 'model_default'])
    m['sampling_policies'] = {name: {regime: sampling_policy(defaults[name], regime, spec['backend'])
                                    for regime in m['sampling_regimes']} for name, spec in m['models'].items()}
    for unit in m['units']:
        for branch in unit['branches']:
            if branch['branch'] != 'pairwise':
                continue
            sizes = []
            # Preserve the v1 batch partition exactly.
            for prompt in branch['prompts']:
                sizes.append(sum(1 for line in prompt.splitlines() if line.strip().startswith('q') and ':' in line))
            assert sum(sizes) == len(branch['queries'])
            prompts = []; offset = 0
            for size in sizes:
                batch = branch['queries'][offset:offset+size]; offset += size
                prompts.append(pair_prompt([(q['query_id'],q['object_a'],q['object_b']) for q in batch], unit['dimension'], unit['language']))
            branch['prompts'] = prompts
    m['source_sha256'].pop('experiments/anti_shortcut_20261107/prepare.py', None)
    for p in HERE.glob('*.py'):
        m['source_sha256'][str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    m['default_sampling_interpretation'] = ('Pinned checkpoint sampling values take priority. Explicit do_sample=false is respected; '
        'missing temperature uses backend sampling default temperature=1, not an asserted author recommendation. '
        'No checkpoint max_new_tokens cap is inherited; both arms use full context minus input.')
    m['s0_policy'] = ('Separate S0 generation per sampling regime using identical initial prompts and paired request seeds; '
        'within each regime all orientation/order/replay branches share the exact S0. No forced sharing across regimes.')
    m['seed_policy'] = 'SHA256(master_seed:model:unit:stage) first 32 bits; same request seed across sampling regimes'
    m['total_sequences_per_regime'] = old['total_sequences']
    m['total_sequences'] = old['total_sequences']*2
    m['planned_new_protocol'] = old['planned_new_protocol']*2
    m['planned_lex_controls'] = old['planned_lex_controls']*2
    m['pilot_sequences_per_regime'] = 1440
    m['failure_policy'] += ' Operator-interrupted v1 requests are not dead-loop/model failure outcomes.'
    m.pop('configuration_sha256')
    m['configuration_sha256'] = hashlib.sha256(json.dumps(m,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    target = HERE/'manifest.json'
    if target.exists():
        assert json.loads(target.read_text()) == m, 'Frozen v2 manifest differs'
    else:
        target.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
    (HERE/'judge_prompt.json').write_bytes((ROOT/'experiments/anti_shortcut_20261107/judge_prompt.json').read_bytes())
    print(json.dumps(dict(config=m['configuration_sha256'],sequences=m['total_sequences'],pilot=2880)))


if __name__ == '__main__':
    main()
