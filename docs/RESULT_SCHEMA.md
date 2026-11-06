# Numeric-release schema v1

Authoritative runtime checks are in `prsc.validation.validate`; the structural
JSON Schema is `data/observations.schema.json`. Run `prsc validate --release DIR`.
The validator rejects extra trajectory fields (including raw payloads), duplicate
IDs, non-finite/out-of-range scores, inconsistent null membership, crossed
model/task cells or replay arms, unknown endpoints and changed matched scores.
Every summary/figure load validates the release before computing outputs.
With the optional audit dependencies installed, `python scripts/check_release.py
--release DIR` additionally validates every collection against JSON Schema.

The top-level collections are:

| Collection | Unit | Current rows |
|---|---|---:|
| trajectories | planned branch/arm slot, including failed and Reveal |13320|
| sim_order | unique pair of different query-order branches |15984|
| sim_reveal | one query branch versus its Reveal branch |10656|
| paired | jointly scoreable legacy Qwen3.8 matched observations |1986|
| paired_by_model.qwen3-4b-thinking | matched observations from the completed new cohort |1235|

Common fields: `dim` is1/2; `n` is object count; `lang` en/zh; `condition`
READY_ONLY/FREE_FORM_THEN_READY; `rep`0/1; `series` keeps independently launched
cohorts separate; `replay` is on/off/na. `id` and `s0_id` are stable evidence
references; `cluster` encodes the historical aggregation unit and does not by
itself prove matching actual initialization content.

Trajectory-specific fields: `model`, `stage`, `branch`, nullable `order`, `status`,
`judge_protocol`, three nullable boolean verdicts, three-valued `membership`,
`format_clean`, and nullable consistency score `y`. `visible_s0`, `ordered_queries`
and `user_prompts` are identity hashes where available, not text. GLM-5.3 additionally
records `generation_budget_group`. No actual thinking/response body is included.

Pair rows contain `left`, `right`, `metric`, the shared task cell, conjunction
membership and nullable agreement score `y`. Matched rows contain `metric`, task
cell, `cluster`, `ids` in ON/OFF order, and non-null numeric `on`/`off`. For
consistency, matched IDs point to trajectories; for agreement, to pair rows.

`source_grid_sha256`/`grid_sha256` names the original source's frozen grid identity.
It is not asserted to equal a reserialization of today's task-grid wrapper. New
offline task plans additionally store their selected-unit canonical content hash.
`release-manifest.json` checks current delivered file bytes; it is not an external
authenticity signature. Source inventory hashes refer to the exported source
versions and do not imply the private historical evidence was all distributed.
