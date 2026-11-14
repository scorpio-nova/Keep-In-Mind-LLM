# PRISM artifact audit and collaborator request (2026-11-14)

## What was checked

The upstream repository is `git@github.com:jychen01/PRISM.git`. SSH access
resolved both branches:

| ref | commit | tracked tree size | result |
|---|---|---:|---|
| `main` | `06d91cf95becb6dccfdb5836ab447cee89595b48` | 244,830 bytes | source and tests only |
| `codex/extract-spatial-readouts` | `082cda80a5f469489bd44257de0868e55d63a848` | 341,483 bytes | portable reader/capture code and tests; source only |

Both trees contain only `outputs/.gitkeep`; neither contains a tracked
`basis.npy`, `weights.npy`, `.pt`, `.npz`, `.npy`, `.safetensors`, hidden/cache
array, checkpoint, training split, or probe-fitting data file. The upstream
README states that `data/` and `outputs/` are gitignored and that a fresh clone
does not contain episode transcripts or fitted lenses. The GitHub API view is
not available to the current account, but the authenticated SSH refs and full
tree listings are sufficient for this content audit.

## Already available here

This release contains the PRISM reader/capture interfaces and upstream notices,
the Qwen3.8-27B revision, the probe experiment settings and split algorithm,
the test trajectory inventory, 127,590 scalar cross-question measurements, 792
recomputed aggregate rows, and 4,464 original Qwen probe-source generation
records. Those measurements are retained evidence; they are not a substitute
for the feature arrays or fitted heads.

## Request to the collaborator

Please provide a new transfer directory or archive containing the following
items. Do not overwrite a historical result directory; preserve the files as a
new artifact release with a manifest.

### P0: the two published readout bundles

```text
prism-relation-1d-L35-G512-W4/
  basis.npy
  weights.npy
  metadata.json
prism-relation-2d-L35-G512-W4/
  basis.npy
  weights.npy
  metadata.json
```

For each file, include SHA-256, byte count, NumPy dtype/shape, model ID,
checkpoint repository and exact revision, zero-based layer, answer-pre window,
hidden size, rank, slot count, output axis order, regularization, fitting code
revision, training/validation/test IDs, and selection criterion. The expected
heads are `(512, 12)` for 1D and `(2, 512, 12)` for 2D; the basis is expected to
be `(5120, 512)` for both current bundles. Shape alone is insufficient for
provenance.

### P0: a small real hidden-state fixture

```text
hidden-fixture/
  hidden.npy                  # or raw BF16 uint16, with dtype stated
  token_ids.npy
  queries.json
  trajectory.json
  metadata.json
  SHA256SUMS
```

The fixture must include exact rendered input token IDs, answer positions and
offsets, original object roster and slot map, model revision, block number,
cache layout, and the source trajectory ID. Include at least one 1D and one 2D
query and enough context to verify `[p-4, p)` extraction. A cache digest or a
prediction JSON is not a hidden-state cache.

### P1: fitting and provenance

```text
probe-training/
  fit_1d.py / fit_2d.py (or the exact equivalent source)
  basis_construction.py
  split_manifest.json
  training_config.json
  environment.txt
  source_manifest.json
  README.md
```

Document gradient-source positions, target-logit positions, answer-token
mapping, replay inclusion/exclusion, missing-query handling, random seeds,
regularization grid, optimizer/solver and tie-breaking. The split manifest must
map every unit/trajectory to train/validation/test without leaking sibling
branches across sets.

### P1: READY/cone panels

If the early READY/cone figures remain part of the paper, provide their original
numeric measurements, generator scripts, source trajectory crosswalk, and the
figure-to-data map. The current release records this as unavailable and does
not claim to reproduce those panels.

## Acceptance checks after transfer

Run `prism-readout` on the real fixture with both bundles, compare predictions
to the saved reference, recompute every listed SHA-256, and run the fitting
source in a clean environment. Only then change `models/ARTIFACTS.json` from
`missing` to `released`. Do not publish model checkpoints or provider data that
are not redistributable under their original terms.
