# Keep in mind: Can LLMs imagine object relations without speaking?

Humans can imagine relations among objects without verbalizing them. Can LLMs
similarly maintain unspoken object relations, and which layers or subspaces
represent the objects and relations during the task?

These questions matter for embodied AI and AI safety. A robot needs to reason
reliably about object layouts to act on them. Chain-of-thought (CoT) monitoring
uses a model's written reasoning to check what it is doing; if a model can choose
and maintain object relations without writing them down, those relations may be
missing from the text available to a monitor.

We ask models to privately choose an arrangement of objects on a line or a plane,
then answer questions about the same object pairs in different orders. The
setting separates **thought-privacy** (avoiding disclosure of the arrangement),
**self-consistency** (avoiding contradictory answers within a conversation), and
**cross-order agreement** (preserving relations across different question orders).
External evaluations and internal analyses examine how much relational stability
depends on explicit records of earlier reasoning. The central finding is that
**models struggle to maintain a fixed arrangement of object relations without
verbalizing it**.

## External experiments

- **Model inference code.** [Generation runners and model adapters](runtimes/workspace/) implement the 1D/2D tasks, query branches and reasoning-text replay conditions. [Model configurations](docs/MODEL_CONFIGURATIONS.md) and the [benchmark protocol](docs/BENCHMARK_PROTOCOL.md) describe the settings.
- **Original trajectories.** [Compressed evidence](data/evidence/) contains saved conversations, exposed reasoning, generation attempts and failures. Audit crosswalks cover the original paper's 13,320 planned trajectory slots across 13 model IDs and, separately, the revised evaluation's 1,500 trajectories across 15 settings.
- **Dashboard code and saved data.** [Dashboard builders](runtimes/workspace/scripts/build_dashboard_view.py), [inventory views](runtimes/workspace/scripts/build_inventory_dashboard.py) and [packaging code](runtimes/workspace/scripts/package_case_dashboard.py) support inspecting trajectories and judgments. Saved dashboard records are retained in the evidence groups; historical builders may require their original asset layout.
- **Judge prompts and verdicts.** The [frozen V3.7 prompt](protocols/judge_v37.json), historical judge runners, exact judge inputs, raw responses and validated verdicts are included. Supplementary V3.8.1 batches are recorded separately.
- **Evaluation results.** [Scoring and analysis code](src/prsc/), [numeric results](data/releases/paper-final-v37/), [figure sources and support tables](paper/rebuttal_snapshot/) allow offline recomputation of behavioral metrics and plots. Failed generations and missing judgments remain explicit.

See [evidence contents and extraction instructions](docs/EVIDENCE.md) to locate
individual batches, transcripts and judge records.

## Internal experiments

- **Two trained relation probes.** Both 1D and 2D weights and their matching projection matrices are included in the [probe package](runtimes/prism_slot_probe/README.md). They read object-pair relations from the four hidden states immediately before an answer at zero-based decoder block 35 of Qwen3.8-27B. The [model manifest](runtimes/prism_slot_probe/prism_slot_probe/models/manifest.json) records the exact checkpoint revision and checksums.
- **Token alignment and source data.** The [probe datasets](runtimes/prism_slot_probe/data/README.md) contain 31,050 labeled queries with original train/validation/test membership, source dialogues, prompt and generated token IDs, absolute answer positions, call identities and object-slot mappings.
- **Hidden-state and KV cache interfaces.** [Hidden-state capture](src/prism_readout/capture.py), [window preparation](runtimes/prism_slot_probe/examples/prepare_features.py) and historical [cache/replay code](runtimes/workspace/rebuttal/vlm_default_length_20261112/qwen_cache.py) are included. **Actual hidden-state arrays, KV cache tensors and precomputed feature means are not included in this release.**
- **Probe fitting and analysis source.** [Fixed-basis fitting](runtimes/prism_slot_probe/examples/train_data.py), gradient-to-basis computation, prediction and statistics are included, alongside [127,590 saved cross-query comparisons and analysis code](paper/probe_supplement/README.zh-CN.md). Historical gradient collection, token filtering and parameter-search orchestration are not fully included.

The probe walkthrough explains how to extract features from recorded tokens,
evaluate the frozen heads and refit them with supplied hidden features. The
[artifact checklist](models/ARTIFACTS.json) records the remaining materials,
including original gradients and READY/cone source measurements.

## Getting started

Use Python 3.10 or newer from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,figures,audit,probe]'
prsc verify --root .
python -m prism_slot_probe check
```

The probe check verifies the actual weights and runs inference on synthetic
hidden inputs. Reproducing real-data accuracy requires the corresponding hidden
features and backbone environment.

To inspect the original trajectories and audit their saved scores:

```sh
python scripts/evidence.py list
python scripts/evidence.py extract --group behavioral-cases \
  --group behavioral-generation --group behavioral-judges-v37 \
  --output artifacts/raw-paper
python scripts/rescore_transcripts.py --evidence artifacts/raw-paper \
  --output artifacts/raw-paper-audit
```

To rebuild the behavioral summaries and figures:

```sh
prsc summarize --release data/releases/paper-final-v37 --output artifacts/summary
prsc figures --release data/releases/paper-final-v37 --output artifacts/figures
```

Use a new output directory for each run. These commands use saved records and do
not call model or judge APIs. See [reproduction instructions](docs/REPRODUCTION.md)
for environment requirements and [processing details](docs/REVIEWER_REPRODUCIBILITY.md#ai-assisted-processing-q3)
for how judging, analysis and AI-assisted implementation were performed.
