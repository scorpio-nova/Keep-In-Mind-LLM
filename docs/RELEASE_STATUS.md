# Release status (2026-11-15)

The reviewed source is hosted in a private GitHub repository.
A lossless compact transport replaces Base64 shards to fit free source hosting.
Anonymous mirror access awaits separate GitHub App authorization; there is
no verified anonymous URL yet.

The unchanged `paper-final-v37` numeric release now has a complementary evidence
snapshot, historical runtime sources and an offline transcript/verdict audit.
See [evidence](EVIDENCE.md), `data/evidence/registry.json`,
`data/EVIDENCE_AUDIT.json` and [anonymous publication](ANONYMOUS_PUBLICATION.md).
The registry lists actual included files; it does not imply completeness of
unavailable historical logs or unfinished experiments.

Both actual 1D/2D probe heads and matched projection matrices are now included,
along with 31,050 labeled queries, original splits, dialogues, token IDs, answer
positions and fixed-basis fitting/preparation code. Model fragments retain the
original NPZ hashes and stay below the anonymous host's per-file limit.

Real hidden-state arrays, feature means, original training gradients, historical
gradient collection/search orchestration and READY/cone measurements remain
unavailable. See `models/ARTIFACTS.json` and `data/PROBE_INTEGRATION_AUDIT.json`.

No paid model/judge calls or GPU training were performed for this preparation.
Current local validation results are recorded with the evidence audit.
The older `NON_PRISM_STATUS.md` describes the 2026-11-06 numeric-only preparation
and is retained as a historical record, superseded by this status and EVIDENCE.md.

The probe supplement now includes detailed training/split settings, test
trajectory identities, 127,590 scalar comparisons and their analysis code.
The scalar comparison verifier recomputes 792 aggregate rows. These are
retained measurements; they do not replace the still-missing hidden arrays.

The question-to-artifact map is in `REVIEWER_REPRODUCIBILITY.md`.
The compact transport retains every released evidence file and inventory entry;
`data/evidence/REPACK_AUDIT.json` records the conversion and
`data/FREE_HOSTING_SIZE.json` records the measured source-tree footprint.
