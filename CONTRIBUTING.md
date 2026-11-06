# Contributing

Keep generation, judgment, numeric analysis and display artifacts separate.
Project-original code contributions use MIT; included numeric results/protocols
and behavioral figures use CC BY 4.0. Preserve existing PRISM and Jacobian Lens
licenses. Do not add raw transcripts under the numeric-data grant without
reviewing their separate source and redistribution terms.
Never change frozen results or evidence IDs to match a changed implementation.
Record new data/protocol versions when altering prompts, parsing or metrics.

Default checks are offline. Paid API calls, GPU work and artifact downloads
must be explicit commands with separate outputs. Preserve nullable fields,
failed slots, initialization grouping and both endpoints of agreement scores.
Do not commit credentials, machine-specific settings, model caches or raw wire
payloads. Use small synthetic fixtures for interface tests; label actual
research validation and artifact-dependent skips accurately.

After reviewing deliberate candidate edits, run `python scripts/check_public_files.py`
and `python scripts/seal_snapshot.py`, then rerun verification/tests. Sealing
updates integrity hashes; it does not approve publication or change scientific
provenance. Changed source-data semantics require a new data release, not just
refreshed hashes.
