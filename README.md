# Private Relational Consistency

A benchmark and analysis snapshot for private relational self-consistency,
with portable PRISM spatial readouts.

**Anonymous review artifact candidate.** This repository has a fresh Git history.
It contains generation/scoring source, numeric results, raw transcript and judge
evidence shards, with a separate registry for unavailable probe artifacts. Behavioral code is MIT; numeric results, frozen
protocol artifacts and behavioral figures are CC BY 4.0. The confirmed paper
title is **Keep in mind: Can LLMs imagine object relations without speaking?**;
authors remain anonymous in [CITATION.cff](CITATION.cff).
See [release status](docs/RELEASE_STATUS.md) for reproduction scope and remaining
internal-analysis artifacts.
The [requested-materials checklist](docs/REVIEWER_REPRODUCIBILITY.md) separates
available code/transcripts/verdicts from missing probe artifacts.
The compact release fits the default 2 GiB source allowance (about **1.23 GiB**).
Only storage encoding changes; all **210,881 evidence files** are retained.
Run `python scripts/check_hosting_size.py` to verify the current source size.

## Reproduce the saved behavioral results

The included `paper-final-v37` analysis release has **13,320 planned trajectory
slots across 13 model IDs**: the final 11,880-slot active cohort plus the completed
1,440-slot GLM-5.3 manuscript overlay. It uses frozen **MiMo V3.7** judgments.
Failed generations and unassessed fields remain separate; counts are not all
successful or independently initialized observations.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[figures,dev]'
prsc verify --root .
prsc validate --release data/releases/paper-final-v37
prsc summarize --release data/releases/paper-final-v37 --output artifacts/summary
prsc figures --release data/releases/paper-final-v37 --output artifacts/figures
pytest
```

Use a new output directory on every invocation. These commands are offline
after installation and do not call model or judge APIs. The package can also
be invoked as `python -m prsc` from outside the repository after installation,
using explicit absolute input and output paths.

To inspect an exact task or score an existing answer without a model backend:

```sh
prsc prepare --grid protocols/task_grid.json --unit 1d_n2_en_READY_ONLY_r0 \
  --arms on off --output artifacts/task-plan.json
prsc score --episode examples/offline_episode.json --output artifacts/episode-score.json
```

See [benchmark protocol](docs/BENCHMARK_PROTOCOL.md), [metrics](docs/METRICS.md),
[model configurations](docs/MODEL_CONFIGURATIONS.md), [schema](docs/RESULT_SCHEMA.md)
and [figure map](paper/FIGURE_MAP.md) for definitions and exact scope.

The figure command rebuilds the two disclosure panels, combined behavioral
panel, and two replay panels. Their support CSVs are checked against the final
paper snapshot. Final PDF snapshots are in [paper/figures](paper/figures/).
PDF byte equality is not promised across plotting-library versions.
The fresh isolated analysis/audit environment is recorded in
`envs/analysis-clean-tested.txt` (Python 3.13); the earlier preparation environment
is retained in `envs/analysis-tested.txt`. Use a separate pinned GPU environment
for capture. For a pinned CPU setup, install the clean requirements first, then
install this package with `python -m pip install --no-deps -e .`.

The unchanged numeric release is supplemented by **raw transcript and judge
evidence**, generation/scoring runtime sources, and rebuttal experiment records.
See [evidence contents and reproduction](docs/EVIDENCE.md), and the
[revised Figure 3 / visual appendix snapshot](paper/rebuttal_snapshot/README.md). Exact coverage,
redactions and hashes are in `data/evidence/registry.json` and its file inventory.

```sh
python scripts/evidence.py list
python scripts/evidence.py verify
python scripts/evidence.py extract --group behavioral-cases \
  --group behavioral-generation --group behavioral-judges-v37 \
  --output artifacts/raw-paper
python scripts/rescore_transcripts.py --evidence artifacts/raw-paper \
  --output artifacts/raw-paper-audit
```

These commands do not call model/judge APIs. Missing evidence and parser
changes are reported explicitly. The [release audit](data/EVIDENCE_AUDIT.json)
and [missing artifact registry](models/ARTIFACTS.json) define practical limits.
See [anonymous publication](docs/ANONYMOUS_PUBLICATION.md) for hosting status.

## Internal spatial readouts

PRISM's `prism_readout` package supplies frozen 1D/2D relation heads, portable
bundle loading and a cache-reading CLI. Cached readout requires only NumPy;
new backbone capture is optional and requires a separately validated Torch /
Transformers environment.

```sh
prism-readout --help
# Once the separately distributed model bundle and hidden array are available:
prism-readout predict --bundle models/1d --hidden hidden.npy \
  --queries queries.json --input-kind sequence --output artifacts/predictions.json
```

**The trained weights, real hidden caches and 27B backbone are not included.**
The [probe supplement](paper/probe_supplement/README.zh-CN.md) contains detailed
training/split settings, 127,590 scalar comparisons and cross-question analysis.
Verify those measurements with:

```sh
python scripts/verify_probe_comparisons.py --output artifacts/probe-audit
```
No download URL is invented. See [readout usage](docs/prism_readout.md) and
[artifact registry](models/ARTIFACTS.json). The existing code reads the answer-pre
W4 window at zero-based block 35 using a 512-dimensional gradient subspace;
this is distinct from READY-position cone plots.

## Layout

```text
runtimes/workspace/        historical generation, judge and visual-scoring source
data/evidence/             hashed transcript, raw-response and verdict shards
src/prsc/                  task prompts, scoring, frozen-result statistics, plots
src/prism_readout/          portable 1D/2D relation readout
src/jlens/                 Jacobian lens and Qwen adapters, with upstream notices
protocols/                 frozen V3.7 prompt and exact task grid
data/releases/             curated numeric release and reference support tables
paper/figures/             final behavioral panels only
scripts/                   PRISM lens diagnostics; require separate data/weights
provenance/                source hashes and upstream verification records
tests/                     offline and optional Torch tests
docs/                      methods, reproduction limits and release handoff
```

Current `prsc.judge_prompts` is separately versioned **V3.8.1**.
It did not produce the frozen V3.7 numeric release; it was used in supplementary
batches recorded separately in the evidence registry. Never relabel existing V3.7 verdicts
as V3.8.1 or combine them without a distinct analysis release.

## Provenance and licensing

PRISM was imported from `jychen01/PRISM` commit
`082cda80a5f469489bd44257de0868e55d63a848`; its MIT license and the vendored
Jacobian Lens Apache-2.0 license/NOTICE are retained in [LICENSES](LICENSES/).
Project-original behavioral source is covered by [MIT](LICENSE); included numeric
results, frozen protocol artifacts and behavioral figures by [CC BY 4.0](DATA_LICENSE.md).
The citation is intentionally anonymous during review. The source is staged in a private repository; anonymous mirror access still
requires authorization and a verified review URL.
