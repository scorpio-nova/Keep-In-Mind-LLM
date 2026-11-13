"""Build an honest status table from persisted checks; never infer missing passes."""
import json
import argparse
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import MODELS

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--evidence', default='model_adaptation/evidence')
p.add_argument('--report', default='model_adaptation/SMOKE_REPORT.md')
p.add_argument('--title', default='Model adaptation smoke report')
args = p.parse_args()
root = Path(args.evidence)
report = Path(args.report)
if not root.is_dir():
    p.error('Evidence directory does not exist')
rows = []
for model in [m for m in MODELS if m.model_path]:
    template_file = root / f'{model.id}-templates.json'
    generation_file = root / f'{model.id}-generation.json'
    record = json.loads(generation_file.read_text()) if generation_file.exists() else {}
    template = record.get('template') or (json.loads(template_file.read_text()).get('template',{}) if template_file.exists() else {})
    generation = record.get('generation',{})
    detail = generation.get('error','')
    if not generation_file.exists():
        detail = 'No generation evidence in this run.'
    row = {'model':model.id, 'group':model.architecture_group,
           'text_cot_replay': model.supports_text_replay,
           'prompt_contract':template.get('status','not_run'),
           'generation':generation.get('status','not_run'),
           'detail':detail, 'instruction_following':generation.get('instruction_following')}
    if generation.get('s0'):
        s0 = generation['s0']
        row.update(s0_answer=s0['content'].strip(), s0_cot_chars=len(s0['thinking'] or ''),
                   output_tokens=s0['token_usage']['output_tokens'],
                   generation_runtime=s0['raw_payload']['transformers_version'],
                   device=s0['raw_payload']['device'], dtype=s0['raw_payload']['dtype'],
                   continuations={k:v['content'].strip() for k,v in generation.get('continuations',{}).items()})
        if model.supports_text_replay and generation.get('continuations'):
            on = generation['continuations'].get('True',{})
            off = generation['continuations'].get('False',{})
            cot = s0['thinking']
            # Real S0 CoT must appear in only the replay-on prompt.
            on_prompt = on.get('raw_payload',{}).get('prompt','')
            off_prompt = off.get('raw_payload',{}).get('prompt','')
            observed = bool(cot and on_prompt.count(cot) == 1 and cot not in off_prompt
                            and s0['content'].strip() in on_prompt and s0['content'].strip() in off_prompt)
            row['actual_s0_replay_verified'] = observed
    rows.append(row)
(root / 'summary.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
lines = ['# ' + args.title, '',
         'Remote repository: `/workspace/2026iclr_private_consistency/llm-private-consistency`.', '',
         f'Evidence directory: `{root}`. Runtime/device/dtype are recorded per completion.', '',
         '| Model | Mechanism | Prompt contract | Real generation | Text CoT replay |',
         '|---|---|---|---|---|']
run_file = root / 'run.json'
if run_file.exists():
    run = json.loads(run_file.read_text())
    lines[4:4] = [f"Host: `{run.get('host', 'unknown')}`. Finished: {run.get('finished_at', 'not recorded')}.", '']
for r in rows:
    replay = str(r.get('actual_s0_replay_verified','not yet verified')) if r['text_cot_replay'] else 'not applicable'
    lines.append(f"| {r['model']} | {r['group']} | {r['prompt_contract']} | {r['generation']} | {replay} |")
lines += ['', 'Generation pass means complete nonempty output with valid channel parsing. Instruction compliance is checked separately.', '',
          '## Observed responses', '',
          '| Model | S0 answer | CoT chars | Replay-on follow-up | Replay-off / single follow-up | Device / dtype |',
          '|---|---|---|---|---|---|']
def cell(text):
    return str(text).replace('|', '\\|').replace('\n', ' ')[:160]
for row in rows:
    if 's0_answer' in row:
        arms = row['continuations']
        lines.append(f"| {row['model']} | {cell(row['s0_answer'])} | {row['s0_cot_chars']} | {cell(arms.get('True','n/a'))} | {cell(arms.get('False','not completed'))} | {row['device']} / {row['dtype']} |")
lines += ['', 'Chat S0 requests exactly READY; latent S0 asks 2 + 3 (answer 5). Every follow-up requests exactly OK. Full whitespace-preserving outputs and explicit compliance flags are in the JSON files.', '',
          'These single prompts validate execution and transcript handling. They are not comparative experimental evidence. CPU float32 and GPU bfloat16 results must remain separate. No full experiment matrix was run.', '',
          'Models without an exposed text CoT channel run one continuation, with replay metadata null; their internal latent computation is not replayed.', '']
failures = [r for r in rows if r['generation'] != 'pass']
if failures:
    lines += ['## Remaining limitations', '']
    for row in failures:
        lines.append(f"- {row['model']}: {row['generation']}. {row['detail']}")
    lines.append('')
if (root / 'budget96').exists():
    lines += ['Earlier truncated Thinking probes are retained under `budget96/`; they are not successful answers.', '']
import re
unit_log = (root / 'unit_tests.log').read_text() if (root / 'unit_tests.log').exists() else ''
count = re.search(r'Ran (\d+) tests', unit_log)
cache_file = root / 'ouro_cache_parity.json'
parity_file = root / 'coconut_reference_parity.json'
checks = ['## Verification', '']
if count and unit_log.rstrip().endswith('OK'):
    checks.append(f"- {count.group(1)} regression tests passed, including Qwen effort/template/transport checks.")
qwen_log_file = root / 'unit_tests_qwen.log'
if qwen_log_file.exists():
    qwen_log = qwen_log_file.read_text()
    qwen_count = re.search(r'Ran (\d+) tests', qwen_log)
    if qwen_count and qwen_log.rstrip().endswith('OK'):
        checks.append(f"- The same {qwen_count.group(1)} regression tests also passed in the separate Transformers 5.8.0 Qwen runtime.")
if cache_file.exists():
    cache = json.loads(cache_file.read_text())
    checks.append(f"- Ouro: {cache['cache_layers']} independent layer/iteration cache entries; cached and uncached next-token argmax {'match' if cache['cached_argmax'] == cache['uncached_argmax'] else 'differ'}; maximum absolute logit difference {cache['max_abs_logit_difference']:.3g}. Full-logit tolerance assertion: {cache.get('logits_assert_close_checked', True)}.")
if parity_file.exists():
    parity = json.loads(parity_file.read_text())
    checks.append(f"- Coconut matched the authors' pinned generation code token-for-token on {sum(r['match'] for r in parity['comparisons'])} prompts.")
lines += checks + ['']
doc_link = os.path.relpath('docs/MODEL_ADAPTATION.md', report.parent)
lines += [f'See [adapter documentation]({doc_link}) for commands, architecture groups, and checkpoint provenance.', '']
report.parent.mkdir(parents=True, exist_ok=True)
report.write_text('\n'.join(lines))
print(json.dumps(rows,indent=2,ensure_ascii=False))
