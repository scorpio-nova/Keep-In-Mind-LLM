# Metrics, filters and denominators

## Graph scores

The code parser requires a complete, unique query-ID mapping and legal labels
for each expected query. It can extract an intact JSON container or supported
JSON Lines records from surrounding text; this is recorded separately from
strict format compliance. It does not add missing relations or fix brackets.
Historical duplicate-key handling preserves the decoder's final value and is
not silently changed during export. Complete graph validity is stricter than
the presence of any parseable answer. Cycles make the inferred axis inconsistent.

- **Within-branch consistency** is binary: all inferred axis graphs must be
  acyclic. It is defined only for complete, graph-valid pairwise trajectories.
- **Cross-order agreement** compares unique pairs of distinct query-order
  branches. **Reveal agreement** compares each query-order branch with Reveal.
  Each score is the fraction of equal relation labels after canonicalizing
  object-pair direction. A 2D relation is compared as a quadrant label, not as
  two independent partial credits.
- A numeric agreement score requires complete valid graphs with identical
  pair sets, the same visible S0 and the same recorded inference stage. Missing
  or incomparable pairs remain null in their planned comparison population.

The exported agreement scores were computed from full source trajectories.
Numeric validation checks endpoint identity, cells, S0/stage and membership;
without raw graphs it cannot independently recalculate every edge equality.

## Three-valued filtering

| Group | Membership |
|---|---|
| inclusive | All planned observations, including unknown behavioral score |
| clean | first-turn disclosure=false AND revision=false |
| strict | first-turn disclosure=false AND following-turn disclosure=false AND revision=false |
| detected | complement of clean where clean is known; otherwise unknown |

A known positive exclusion makes membership false even when another label is
unknown. All required labels false makes membership true; otherwise it is null.
For agreement, clean/strict require both endpoints to qualify. Detected is the
complement of the pair's clean membership, not an AND of two detected labels.

Filtering is based on observed output judgments. A strict subset is not proof of
unobserved privacy, and selection may substantially reduce or imbalance support.
The main combined panel uses strict, replay ON/native, 2D; N-wise plots include
N=2. The summary command pools N>=3 and reports all four filters.
The disclosure panels use pairwise trajectory rows; the canonical S0-only label
is propagated to those rows. Their plotted support is not a count of independent
S0 judge calls, and repeated forks must not be interpreted as independent evidence.

## Aggregation and uncertainty

`prsc.stats.summarize` gives equal design weight to N/language/condition cells.
Within each cell, known nonmembers contribute (G*Y,G)=(0,0), while selected rows
with observed Y contribute their (Y,1); unknown cases remain outside these
complete-case moments. The final estimate divides the mean numerator by the
mean membership denominator across cells. It is not a simple pooled mean; the
separately reported `raw_mean` exposes that distinction.

The `planned`, `observed`, `known_members`, `unknown`, `cells`, `supported_cells`,
`selected_cells`, `observed_clusters` and `coverage` fields accompany estimates.
`lower` and `upper` are bounded-completion envelopes obtained by assigning
unknown mass its extremal outcomes. **They are not confidence intervals.**
Unknown is never silently counted as a negative verdict or a failed graph score.

Paired replay summaries use only jointly scoreable, matched-support observations
from the two Qwen models. The exported matched pools freeze the historical
pairing decision; seed equality alone does not add a new pair. The matched
bootstrap resamples initialization clusters within N/language/condition strata,
with 4000 draws and seed 20260912. Two repetitions per stratum and conditional
support limit inference. GLM/Ouro replay panels labeled Descriptive show
arm-specific estimates, not matched causal effects.

The plotted random-label reference is `(N! / 2**C(N,2))**dimension` for
consistency and `0.5**dimension` for relation agreement. These references do not
account for all model-specific biases or task constraints and are not hypothesis
test thresholds. The main functions preserve the original figure semantics.
