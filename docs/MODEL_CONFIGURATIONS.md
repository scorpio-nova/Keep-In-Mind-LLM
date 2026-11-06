# Recorded model configurations

`data/releases/paper-final-v37/model_configuration.csv` is a compact 13-model
navigation table; it does not assert one uniform historical configuration.
`historical_parameters.csv` retains the separately evidenced historical settings
and unknowns. `cohorts.csv` and `coverage.json` are recomputed from included rows
and enumerate exact model/series/arm scope, statuses and available labels.

## Completed local replacements

| Model | Slots | Context C | Budget | Backend | Replay |
|---|---:|---:|---|---|---|
| Qwen3-4B Thinking | 1440 | 32768 | C-P | vLLM TP2 | ON/OFF |
| Qwen3-4B Instruct | 720 | 32768 | C-P | vLLM TP2 | not applicable |
| Nemotron-Nano-9B | 720 | 131072 | C-P | vLLM TP1 | ON |
| Ouro-1.4B | 720 | 65536 | C-P | vLLM TP1; 4 recurrent steps | not applicable |

All four use T=0, explicit request/engine seed 2026, BF16, no prefix caching,
max_num_seqs=8, max_num_batched_tokens=8192, and eight clients per engine.
Exact checkpoint revisions are in the CSV; the executed serializer records
are in `protocols/aligned_templates.json`. Qwen and Nemotron use custom Python
serialization; Ouro uses its pinned tokenizer Jinja. Possessing a tokenizer
template file does not mean the run invoked it.

Five other aligned reruns were partial at the cutoff and remain excluded from
replacement: MiMo-7B, Phi-4-mini, Huginn and both Ouro Thinking variants. The
main release keeps their earlier cohorts, not a mixture with the new partials.

## Retained historical cohorts

- Qwen3.8-27B: ON/OFF, 1438 slots at fixed32768 plus two dynamic-budget topups;
  pinned checkpoint, native, BF16, effort=medium. Recorded topup context262144
  must not be confused with a uniform historical output cap.
- Ouro-2.6B base: 720 slots, native, 4 steps, fixed1024; launch context unknown.
- Ouro-1.4B Thinking: 1440 slots at cap8192, native/vLLM/mixed stages; the severe
  missingness is retained. Ouro-2.6B Thinking also combines original/accelerated
  and topup configurations; ON/OFF is descriptive in the main replay panel.
- Huginn: 720 slots, native,32 steps; original1024 and topup budgets differ.
- MiMo/Phi: earlier run settings are partly unknown; known topup revisions and
  contexts do not retroactively identify every historical request.
- GLM-5.2: 360 historical-OFF-labelled slots and720 preserved-ON slots. The
  historical server replay behavior is unverified; they are not a paired run.
- GLM-5.3: 1440 complete generation records, T=0, thinking enabled, effort=max,
  official API, no supported inference seed or pinned provider revision.
  Generation budget groups:1089 slots8192,31 mixed8192+131072,320 slots131072.
  This is a separate read-only manuscript overlay; same-budget-group checks
  apply within arms. No matched replay effect is claimed.

Context length, output-token cap and reasoning budget are different quantities.
Unknown fields stay unknown. Re-running under a common new configuration can
produce a new cohort but cannot repair historical metadata or overwrite it.
