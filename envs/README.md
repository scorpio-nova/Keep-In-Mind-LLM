# Runtime environments

`analysis-clean-tested.txt` pins the existing CPU numerical/figure environment.
It is used for offline evidence validation too. The raw-evidence transport and
rejudge preparation tools use Python's standard library.

Generation uses a separate environment. Historical requirements are in
`runtimes/workspace/requirements*.txt`. Actual per-run environment records,
model revisions, templates and parameter manifests are retained in the evidence
where available. Native text adapters and visual model families require different
Transformers versions; do not install them all into the CPU analysis environment.
The version bounds in pyproject.toml are installation bounds, not a guarantee
of bitwise numerical reproduction or GPU compatibility.

No real GPU regeneration, provider-side determinism check or probe retraining
has been performed as part of the anonymous export. Unknown historical settings
remain unknown.

`probe-cpu-tested.txt` records the CPU probe verification/fitting-test dependencies.
It is not a reconstruction of the historical GPU capture/training environment.
