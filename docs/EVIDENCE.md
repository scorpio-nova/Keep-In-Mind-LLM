# Anonymous evidence snapshot (compact transport, 2026-11-14)

The evidence snapshot supplements the unchanged `paper-final-v37` numeric
release. It includes historical and rebuttal batches; they are distinct
experiments. A planned trajectory, generated answer, judge task and judge
attempt are different counting units. Do not pool batches or judge versions.

## Verify and extract

No Git LFS, external data account, model API or GPU is needed to read the
included evidence. Each compressed shard is smaller than 6.5 MB. Files larger
than one MiB are split into ordered chunks and reconstructed exactly. Shard,
restored-file and inventory SHA256 checksums are included. Never substitute a
Git LFS pointer for an evidence shard.

The current `gzip-binary-chunks-v2` transport stores a JSON header line, exactly
`chunk_bytes` raw bytes, and a newline for each chunk, inside a gzip stream.
It removes the old Base64 encoding and compresses the complete shard together.
`scripts/evidence.py` reads both formats. Every restored file and inventory
part is byte-identical to the preceding release. `REPACK_AUDIT.json` records
before/after sizes and verification. `scripts/repack_evidence.py` reproduces
the conversion from the earlier release into a new directory.

```sh
python scripts/evidence.py list
python scripts/evidence.py verify
python scripts/evidence.py extract --group behavioral-cases \
  --group behavioral-generation --group behavioral-judges-v37 \
  --output artifacts/raw-paper
python scripts/rescore_transcripts.py --evidence artifacts/raw-paper \
  --output artifacts/raw-paper-audit
```

Omit `--group` to restore all groups into a new directory. The evidence root is
explicit (`--root`); it does not discover the private workspace. Extraction
rejects existing output directories, duplicate file paths and directory escapes.
The inventory parts listed in `data/evidence/registry.json` map each original relative path
to its shard group, original hash, released hash, byte count and redaction counts.
`registry.json` records exact file and shard counts. `data/EVIDENCE_AUDIT.json`
records the locally executed verification and unresolved differences.
Its `data/audits/` crosswalks trace the original 13,320 paper slots and the
revised 1,500 randomized outcomes back to restored transcript files.

## Contents

| Group | Evidence |
|---|---|
| behavioral-cases | All saved case transcripts, including thinking when exposed, metadata, statuses, embedded judge summaries and the case index; includes archived cohorts |
| behavioral-generation | Original generation records, initializations, retained attempts, model templates and the independent GLM-5.3 recovery cohort |
| behavioral-judges-v37 | Frozen prompts, exact judge inputs, mappings, all retained attempts, raw responses and validated verdicts for the included V3.7 batches |
| randomized-generation | Sealed randomized-protocol generation, both decoding regimes where present, shared S0, requests, attempts and terminal records |
| strong-generation | Sealed three-model generation, requests/calls, shared S0 and frozen source |
| randomized-judges-and-controls | MiMo V3.8.1, GPT, Anthropic, DeepSeek and GLM judge records, supplementary rounds, cyclic controls, nonthinking controls and strong-model judgments |
| visual-generation-and-scoring | Frozen images/ground truth, generated answers, preparation/cache audits, protocols and saved scores for visual-state retention, READY, description and reconstruction experiments |
| probe-source-generations | Original Qwen3.8-27B generations from the sealed 2026-09-11 archive used for probe analysis, separate from later reruns |
| redaction-controls | Saved CoT-redaction experiment results, requests, judgments and protocol files |

This is a snapshot of the retained files, including failures and incomplete
work. Repeated backups and monitoring/credential/host records are excluded.
Upstream model checkpoints are obtained separately under their original terms.
A cache digest in a visual audit is **not** the KV tensors themselves.
The registry does not assert that every historical wire response survived.

The frozen paper release has 13,320 slots and 13 model IDs. Its GLM-5.3 overlay
has 1,440 slots and is read from `recovery_after_recharge/results` and
`evaluation_recovered`, rather than the current case index. The offline audit
traces these separately, recomputes graph scores from transcripts and checks
semantic fields against saved verdicts. It reports differences and exits with
failure if the evidence disagrees; it never replaces missing labels with false.

## Anonymization and evidence integrity

Scientific prompt/response text, query IDs, model IDs, settings and verdicts are
retained. Credential fields/known credential values, personal filesystem prefixes,
private IPs and author account identifiers are redacted in released copies.
Redaction counts are recorded per file. Files without changes retain their
original bytes; changed files have distinct source and released hashes.
A source hash is a provenance identifier, not a signature or a download URL.
Original frozen manifests keep their historical hashes; anonymization does not
make those hashes refer to modified runtime source. New experiments need new
manifests and new output directories.

Third-party copyright/license notices remain intact. No private repository
history, .env file, SSH configuration, provider key or reviewer conversation is
included. Required third-party attribution may reveal an upstream project and
must not be removed to disguise provenance.

## Generation and scoring source

The installable `prsc` package provides task construction, graph scoring,
release validation, statistics and plots. `runtimes/workspace/` contains the
historical generation clients, native model adapters, model inventory,
randomized runners, semantic-judge executors and visual scorers. Its namespace
is isolated so `from src...` imports continue to work. `SOURCE_MAP.json` gives
original/released hashes and redactions. Frozen executed sources are also
preserved in the evidence groups where retained.

For a new generation plan, from the repository root:

```sh
python runtimes/workspace/run_experiment.py --scenario abstract \
  --model qwen3-4b-thinking --dim 1 --n 3 --lang en --repetitions 1 \
  --replay both --dry-run
```

For actual inference, install the runtime requirements in a separate environment,
set `HF_HUB_CACHE` or pass explicit model paths, use the recorded checkpoint
revision/template and select a new `--output`. Provider credentials are supplied
in the process environment. Keep historical source/manifest guards intact;
do not append newly generated data to a sealed historical batch. Historical
scheduler/SSH deployment defaults are not portable inference configurations.
A CPU dry run does not verify model loading or reproduce a GPU experiment.

To use a historical scorer against restored data, create a new working copy
combining `runtimes/workspace/` with the selected extracted evidence paths.
Some visual scripts import helpers by filename: include the corresponding
`rebuttal/hidden_visual_memory_20261109` directory on `PYTHONPATH`. Their exact
model/runtime requirements are in the restored protocol and environment files.
Use a disposable working copy because historical scoring scripts may write
score files beneath their input experiment directory.

## Artifacts still missing

`models/ARTIFACTS.json` records the missing 1D/2D trained probe bundles, real
hidden-state caches, complete feature/token alignment and fitting executables,
and READY/cone source measurements. Detailed training settings, the split
algorithm, test-trajectory inventory, 127,590 scalar comparisons and the
cross-question analysis script are available in `paper/probe_supplement/`. The local
PRISM checkout has no numerical weights/caches. Synthetic tests and collaborator
validation reports are not substitutes for these artifacts. No full probe or
hidden-cache release is claimed until real files and checksums are present.

## Rejudge the exact saved inputs in a new batch

The portable runner below copies the original system/user strings and seals a
new request plan. Without `--execute` it makes zero API calls. This example
prepares one task; omit `--limit` for the input directory's complete task list.
Select the actual provider's full endpoint, model ID, token budget and supported
sampling/reasoning parameters. These are a new judge configuration and must not
be presented as a replay of provider internals.

```sh
python scripts/rejudge.py \
  --inputs artifacts/raw-paper/experiments/judge_v37_20260911/inputs \
  --output artifacts/new-judge-plan --model YOUR_JUDGE_MODEL \
  --transport messages --endpoint https://api.example.org/v1/messages \
  --max-tokens 8192 --temperature 0 --limit 1
```

For actual calls, supply `JUDGE_API_KEY` in the environment, choose a different
new output directory and add `--execute`. Requests, response bytes, validation
errors and verdicts are retained. Missing/truncated/malformed verdicts are
failures, never negative labels. This runner sends sequential requests without
automatic retries. Historical scripts remain available for the original
provider-specific pacing and reasoning settings. Saved semantic verdicts can
always be audited offline without contacting any provider.

### Final review of scientific text

`data/PRIVACY_REVIEW.json` records eleven exact-file exceptions for a common
proper name found in generated nonresponsive continuations and an upstream
tokenizer vocabulary. The name is represented by a match hash in the review
record. These texts are preserved as evidence. A review applies only to the
recorded file SHA256 and that one word hash; it does not exempt credentials,
filesystem paths or other author identifiers. Seven separate metadata files
had author/host identifiers in dictionary keys anonymized, with source and
released hashes and redaction counts retained in the evidence inventory.

## Compact source footprint

The binary transport reduces shard bytes from 2,373,865,785 to 1,288,453,791
without removing a released evidence file. The complete current source tree is
approximately 1.23 GiB; run `python scripts/check_hosting_size.py` for its exact
size and free-allowance headroom. `data/FREE_HOSTING_SIZE.json` records the
sealed release measurement.
