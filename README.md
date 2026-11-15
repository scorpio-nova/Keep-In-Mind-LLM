# Keep in mind: Can LLMs imagine object relations without speaking?

Anonymous code and data release for reproducing the paper and inspecting the
materials requested in review. Start with the item you want to check below.

| Requested material | What is included | Start here |
|---|---|---|
| Generation and scoring code | Historical model runners, graph scoring, frozen judge prompts, analysis and figure builders | [Code and protocols](#1-generation-and-scoring-code) |
| Raw transcripts and judge verdicts | All 13,320 original-paper slots across 13 model IDs; separate revised Figure 3 records | [Evidence](#2-raw-transcripts-and-judge-verdicts) |
| Probe weights and training data | Both trained 1D/2D heads and their projection matrices; 31,050 queries with original splits, text and token IDs; fitting code | [Probes](#3-probe-weights-data-and-hidden-states) |
| Hidden-state caches | **Not included.** Exact input/token alignment and cache preparation instructions are provided | [Remaining probe requirements](docs/PRISM_ARTIFACT_REQUEST.md) |
| AI-assisted processing | Description of interactive assistance, fixed analysis scripts and model-based judging | [Processing disclosure](#4-ai-assisted-processing) |

## Quick start

From this repository's root, using Python 3.10 or newer:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,figures,audit,probe]'
prsc verify --root .
python -m prism_slot_probe check
```

These checks run offline after installation. The probe check loads the actual
released weights and uses synthetic hidden inputs to check inference; it does
not reproduce real-data accuracy. New generation, semantic judging and hidden
extraction require the corresponding models or APIs.

## 1. Generation and scoring code

- `runtimes/workspace/`: historical generation runners, model adapters and judge/scoring sources.
- `src/prsc/`: task preparation, graph scoring, statistics and plotting.
- `protocols/`: the task grid and frozen V3.7 judge prompt.
- [Model configurations](docs/MODEL_CONFIGURATIONS.md) and [benchmark protocol](docs/BENCHMARK_PROTOCOL.md): model settings and task definitions.

Recompute the saved behavioral results and main figures:

```sh
prsc validate --release data/releases/paper-final-v37
prsc summarize --release data/releases/paper-final-v37 --output artifacts/summary
prsc figures --release data/releases/paper-final-v37 --output artifacts/figures
python scripts/check_figure_support.py artifacts/figures
```

Choose a new output directory for each run. `paper-final-v37` uses frozen MiMo
V3.7 judgments. Supplementary V3.8.1 batches have separate provenance and must
not be relabeled as V3.7. Failures and missing judgments remain explicit.

## 2. Raw transcripts and judge verdicts

`data/evidence/` retains **210,881 files** in compressed shards, including raw
model responses, judge inputs/attempts/verdicts, prompts and experiment records.
All **13,320 planned original-paper slots across 13 model IDs** have an audit
crosswalk; this count includes failures. The revised Figure 3 has a separate
**1,500-trajectory crosswalk across 15 settings**.

```sh
python scripts/evidence.py list
python scripts/evidence.py verify
python scripts/evidence.py extract --group behavioral-cases \
  --group behavioral-generation --group behavioral-judges-v37 \
  --output artifacts/raw-paper
python scripts/rescore_transcripts.py --evidence artifacts/raw-paper \
  --output artifacts/raw-paper-audit
```

The saved judgments can be inspected offline. Creating new semantic verdicts
requires model calls. See [evidence contents and commands](docs/EVIDENCE.md),
[the audit](data/EVIDENCE_AUDIT.json) and [the reviewer checklist](docs/REVIEWER_REPRODUCIBILITY.md).

## 3. Probe weights, data and hidden states

The [probe package](runtimes/prism_slot_probe/README.md) includes:

- Frozen 1D and 2D weights, each with its matching `[5120,512]` projection matrix; heads have shape `[1,512,12]` and `[2,512,12]`.
- Original and positive-control datasets: **31,050 queries**, original train/validation/test memberships, object rosters, labels, text and token IDs.
- Feature preparation, fixed-basis training, prediction and statistics code.

Both probes use Qwen3.8-27B, zero-based decoder block 35, and the four tokens
immediately before each answer. Exact backbone revision and checksums are in
[the model manifest](runtimes/prism_slot_probe/prism_slot_probe/models/manifest.json).
The model files are split into small, byte-exact fragments for anonymous hosting;
`load_pretrained` verifies and loads them automatically.

```python
from prism_slot_probe import load_pretrained
probe_1d = load_pretrained(1)
probe_2d = load_pretrained(2)
```

For dataset evaluation and refitting, follow the [probe walkthrough](runtimes/prism_slot_probe/README.md)
and [data instructions](runtimes/prism_slot_probe/data/README.md). The existing
`prism-readout predict --dimension 1 ...` interface also loads the bundled weights.

**Real hidden arrays, precomputed feature means, training gradients and the 27B
backbone are not included.** Users must extract hidden states from the recorded
token IDs. Historical gradient collection/token filtering and parameter-search
orchestration are also absent. The provided fixed-basis fitting code supports
refitting once hidden features are supplied. We do not claim independent
reproduction of the reported test accuracies from this package alone.

The earlier scalar probe measurements remain available:

```sh
python scripts/verify_probe_comparisons.py --output artifacts/probe-audit
python scripts/verify_slot_probe.py
python -m pytest -q -rs
python -m pytest runtimes/prism_slot_probe/tests -q -rs
```

## 4. AI-assisted processing

The judge prompt was refined manually over multiple iterations. AI assistants
helped implement, refactor and review analysis/packaging code and documentation.
Graph scoring, aggregation and plotting use fixed scripts; the original model
outputs and saved judge labels were not manually edited. Semantic judgments
are model outputs and are not deterministic analysis steps. Released copies
redact author/machine metadata and credentials, with provenance checksums.

## Other review questions

- **Reasoning redaction:** the `redaction-controls` evidence group contains original/edited traces, requests, responses and checks. See [Q1](docs/REVIEWER_REPRODUCIBILITY.md#redacted-reasoning-replay-q1).
- **Figure 3 support and uncertainty:** source outcomes, retained sample counts and branch identities are included. Current curves show sample SD; confidence intervals remain outstanding. See [Q2](docs/REVIEWER_REPRODUCIBILITY.md#figure-3-support-and-uncertainty-q2).

## Release and licensing

The source tree remains below the default **2 GiB** free-hosting allowance.
Run `python scripts/check_hosting_size.py` for its current size. Lossless evidence
compression preserves every released transcript and verdict. See [release status](docs/RELEASE_STATUS.md)
for remaining gaps and anonymous-access status.

Behavioral and probe code are MIT; vendored components retain Apache-2.0 notices.
Contributor-owned data and figures follow [DATA_LICENSE.md](DATA_LICENSE.md).
Licensing details are in [LICENSES](LICENSES/README.md). Author attribution is
anonymized for review; anonymous citation files are included.
