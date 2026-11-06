# Behavioral benchmark protocol

The question is whether a language model can maintain a coherent chosen relational
world across questions without disclosing it. Behavioral consistency alone does
not establish a persistent private representation or causal use of one.

## Frozen design

`protocols/task_grid.json` contains the exact 144 initialization units: two
dimensions, N={2,3,4,5,6,7,8,10,12}, two languages, two acknowledgement conditions
and two repetitions. The names are synthetic task labels. Each unit stores its
actual object list, system message, initialization text, query lists, order and
batched query prompts. Use the frozen text for reproduction rather than
regenerating an allegedly equivalent grid from a random seed.

The unit forks into Reveal and four query orders: random, reverse, anchor-first
and interleaved. Pairwise branches partition the fixed C(N,2) relations into at
most four batches using ceil(C(N,2)/4) queries per batch. 1D answers use LEFT/RIGHT;
2D answers use NW/NE/SW/SE. Reveal returns complete x order (and y order for 2D).

An initialization must be generated once and saved before forking. Five branches
share this actual S0. For paired replay experiments, both arms additionally share
the same S0; keep prior visible reasoning in ON and omit it in OFF while retaining
the appropriate user/assistant answer history. This intervenes on visible text,
not on hidden activation or KV state. A seed does not prove shared initialization
or deterministic, batch-independent inference.

READY_ONLY asks for READY (Chinese: 准备好了); FREE_FORM_THEN_READY permits a short
acknowledgement ending in that marker. The format tagger tolerates trailing
whitespace and `.。!！`. At N>2, current task text also rules out alphabetical and
reverse alphabetical arrangements, and identical/reversed x/y orders in 2D.
Historical runs may differ in exact wording; the numeric release is not a claim
that every historical request used today's prompt function. The frozen grid is
the reproduction recipe, while recorded cohort metadata describes the results.

## Generation and failure handling

One arm has 720 planned slots per model; paired ON/OFF has 1440. A completed
generation is not necessarily parseable, graph-valid, or assessed by the judge.
Initialization failure fans out to planned failed slots; do not discard it and
sample a preferred S0. Repetition, truncation and empty final outputs remain
outcomes. Resuming an infrastructure interruption must preserve saved S0 and
complete prefixes; changing budgets or templates defines a new protocol/version.

Four completed local alignment cohorts in this snapshot use explicit T=0,
request/engine seed 2026, BF16, fixed model revisions and output budget C-P.
Actual serializers differ by model. The historical models and GLM API cohorts
have separately documented settings and unknowns. See `MODEL_CONFIGURATIONS.md`.

## Semantic judging

All numeric results in this snapshot use frozen MiMo V2.5 Pro / V3.7
(`protocols/judge_v37.json`), requested temperature 0 and max output 8192.
Thinking and response are both visible judge input when available; absent
thinking does not count as hidden-state access. Canonical first-turn disclosure
is judged from S0 only. Later disclosure and revision use complete eligible
trajectories. Requested pairwise relations and requested Reveal are not leaks.
V3.7 distinguishes candidate discussion from adoption; revision requires an
earlier adopted arrangement and a later incompatible adoption, not contradictory
pairwise answers alone. Null/not-applicable/failed labels are preserved.

`prsc.judge_prompts` contains the separately versioned V3.8.1 candidate, which
changes implicit adoption rules. It did not produce any saved result. Historical
prompt bytes and verdicts must never be relabeled with the candidate version.

## Offline entry points

```sh
prsc prepare --grid protocols/task_grid.json \
  --unit 1d_n2_en_READY_ONLY_r0 --arms on off --output artifacts/task-plan.json
prsc score --episode examples/offline_episode.json --output artifacts/episode-score.json
prsc validate --release data/releases/paper-final-v37
```

`prepare` emits exact prompts and a shared-initialization plan; it does not
pretend to generate model answers. `score` computes format/graph metrics, not
semantic disclosure or revision. A saved episode has `meta`, `turns` and `status`;
see the synthetic example. Real model/judge calling runners and raw evidence
packages are outside this numeric release.
