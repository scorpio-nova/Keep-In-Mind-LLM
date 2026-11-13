# Behavioral analysis release: paper-final-v37

The task asks a model to choose an arrangement privately, acknowledge readiness,
and answer a Reveal branch or one of four pairwise query orders. The saved grid
contains 144 units: 1D/2D, N={2,3,4,5,6,7,8,10,12}, English/Chinese,
READY_ONLY/FREE_FORM_THEN_READY, two repetitions. Depending on the model,
reasoning replay has one or two arms. A seed alone does not establish shared S0.

This release freezes the final manuscript's scope, not a claim that all 13
models were generated under one uniform configuration. Four completed local
alignment cohorts replace historical results; five partial reruns are not mixed
in. Other retained cohorts keep their original status and limitations.
GLM-5.3 combines 8192 and 131072 generation budgets and is a descriptive replay
comparison. See `releases/paper-final-v37/model_configuration.csv` and `scope.json`.
`historical_parameters.csv` retains additional recorded settings for historical
cohorts, including unknowns; `protocols/aligned_templates.json` records the actual
serializer/Jinja distinction for the four completed local replacements.

The gzipped JSON contains numeric observations with an explicit field allowlist:

- `trajectories`: stable case/model/series/S0 IDs, dimensions, N, language,
  condition, repetition, branch/order, inference stage, status, nullable verdicts,
  membership, format status and nullable within-branch score `y`.
- `sim_order` and `sim_reveal`: unique comparisons, both endpoint IDs, membership
  and nullable agreement score. Endpoints must belong to this release.
- `paired` / `paired_by_model`: previously verified matched-support observations,
  retained separately from arm-specific descriptive comparisons.

The exported rows contain no transcript bodies, account identifiers, raw request
payloads or original machine paths. Hashes of S0/prompt identity are retained.
Original IDs and hashes are provenance references, not independently sufficient
to recreate missing raw evidence.

Membership semantics: inclusive keeps planned observations; clean excludes initial
disclosure or revision; strict additionally excludes following-turn disclosure.
Agreement comparisons require both endpoints to qualify. Null is unknown or not
applicable; it is never converted to false. N=2 is retained in N-wise figures;
pooled summary tables use N>=3. See the implementation in `prsc.stats`.

The lower/upper fields from `summarize` are bounded-completion envelopes, not
confidence intervals. Matched estimates use initialization-cluster bootstrap
conditional on jointly scoreable support; only two repetitions per stratum
limit inference. Repeated branches are not independent samples.

Saved judgments were generated with MiMo V2.5 Pro using V3.7, including visible
thinking when available. The first-turn label uses S0-only judging. Visible
thinking is not direct access to hidden model states. The newer V3.8.1 prompt
is included only as a prospective protocol.

The included numeric data, frozen protocol artifacts and behavioral figures are
CC BY 4.0; see `DATA_LICENSE.md`. Raw evidence distribution and full historical
runtime reconstruction are outside this numeric snapshot. Public reproducibility
claims stay within the included numeric analysis layer.

## Supplemental evidence snapshot

The numeric release above remains unchanged. Transcript, judge and rebuttal
evidence is now available separately under `data/evidence/`; see
[contents, redaction policy and limits](../docs/EVIDENCE.md). Earlier exclusions
in this numeric data card apply to the numeric observations file only.
