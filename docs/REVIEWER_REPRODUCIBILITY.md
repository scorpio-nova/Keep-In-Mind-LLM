# Requested reproducibility materials

This page maps the third review's questions to the released evidence and
states the remaining limitations explicitly.

## Generation, scoring, transcripts and judgments (Q3)

| Requested item | Released material | Scope and limit |
|---|---|---|
| Generation code | `runtimes/workspace/run_experiment.py`, model clients/adapters, frozen batch sources | Model checkpoint/API access and a compatible inference environment are obtained separately |
| Scoring and analysis code | `src/prsc/`, historical scoring and judge runners, `scripts/rejudge.py`, plotting builders | Saved semantic verdicts can be audited offline; new semantic judgments require model calls |
| Raw transcripts for every paper model | `data/evidence/`; `data/audits/paper-roundtrip/crosswalk.json.gz` | All 13,320 original-paper slots traced; revised Figure 3 has a separate 1,500-trajectory crosswalk across 15 settings; failures remain explicit |
| Judge inputs, attempts and verdicts | V3.7 and separately versioned V3.8.1 evidence groups, including independent judge lanes | Historical labels are retained with their input/prompt identities; missing values never become negative labels |
| Trained probe weights | Both actual 1D/2D weights and matched projection matrices in `runtimes/prism_slot_probe/` | Checksummed NPZ fragments load automatically; see `models/ARTIFACTS.json` |
| Probe data and training | 31,050 queries, original splits, dialogues, token IDs, answer positions, preparation and fixed-basis fitting code | Historical gradient collection/search orchestration is not included |
| Hidden-state caches | Token alignment, capture interfaces and original probe-source generations | Real hidden arrays, feature means and gradients remain missing; token IDs and cache hashes are not cache tensors |

See [evidence instructions](EVIDENCE.md), [the release audit](../data/EVIDENCE_AUDIT.json)
and [the collaborator artifact request](PRISM_ARTIFACT_REQUEST.md).

## AI-assisted processing (Q3)

The authors confirmed that the judge prompt was refined manually over multiple
iterations. Graph scoring, aggregation and plotting use fixed scripts; the
research model outputs and existing judge labels were not manually edited.
V3.7 and V3.8.1 are distinct frozen judge protocols. AI assistants also helped
author/refactor analysis, packaging and documentation code, with interactive
implementation and review; this does not mean the research labels were produced
by a deterministic judge.

Released copies redact credentials and machine/author metadata, with original
and released SHA256 values and per-file redaction counts. Source records remain
separate from these released copies. Packaging is a deterministic script, not
interactive rewriting of transcripts. `data/PRIVACY_REVIEW.json` records exact
scientific-text exceptions so a generated common name does not get silently
rewritten.

The compact release uses **lossless binary framing and gzip compression**.
All 210,881 released evidence files, paths, file bytes, source/released hashes,
and inventory parts are preserved from the larger release. Only the transport
shards and their hashes change. `scripts/repack_evidence.py` is the deterministic
converter, and `data/evidence/REPACK_AUDIT.json` records its integrity checks.

## Redacted reasoning replay (Q1)

The `redaction-controls` group retains the CoT-redaction inputs, original and
edited traces, requests, saved responses, semantic checks and analysis source.
These are new experimental conditions, not edits to the historical baseline.
Reported failures, differing budgets and incomplete executions must be read
from their own manifests and reports; publication does not imply all planned
controls completed successfully.

## Figure 3 support and uncertainty (Q2)

`paper/rebuttal_snapshot/figures/data/randomized_behavior/` includes per-model,
dimension, object-count and screening support, branch-pair identities, saved
outcomes and plotted means. `tools/randomized_behavior/verify.py` validates
1,500 trajectories, 1,800 curve points and 300 constant-label controls.

The current revised curves use **sample SD**, a descriptive dispersion measure.
They do not provide the confidence intervals requested in Q2. Each cell's five
branches share one initialization; its branch pairs are dependent. Including
support tables or SD does not resolve the confidence-interval request by itself,
and sparse screened cells must not be presented as precisely measured effects.
