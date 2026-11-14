# Anonymous publication

Use this standalone curated tree, never the private parent repository.
A private GitHub source repository has been configured and upload is in
progress. The anonymous mirror still needs a separate authenticated GitHub App
connection and a verified review link. A private source URL is not an
anonymous review URL.

1. Check `data/EVIDENCE_AUDIT.json`, run all offline checks and review the
   missing-artifact registry. Keep the frozen numeric release separate from
   supplementary experiments.
2. Create a separate private GitHub source repository with anonymous commit
   authorship and only the reviewed release tree. Do not upload the parent Git
   history or attach it as a fork of a private research repository.
3. Sign in to https://anonymous.4open.science/ and grant its GitHub App read-only
   access to that source repository. Create a repository mirror with an opaque
   review identifier. Select removal on expiry, rather than redirecting to the
   source repository during double-blind review.
4. Review the actual anonymous URL in a signed-out session. Check README,
   code, downloads, binary shards and PDF metadata; text substitution does not
   sanitize image/PDF contents. Confirm a downloaded shard passes SHA256.
5. Put only the verified anonymous URL in the rebuttal. Record the mirror URL
   and release commit privately. Register a submodule in the private parent
   only after a real source remote exists; no local path belongs in .gitmodules.

The service's FAQ states an 8 MB per-file limit. Evidence uses smaller ordinary
Git files, without Git LFS or identifying external download URLs. Acceptance of
the complete repository size must still be checked with the service. Preserve
third-party licenses and notices. If its redaction rules change executable
identifiers or binary URLs, fix the distribution and re-run verification.

References: https://anonymous.4open.science/ and
https://anonymous.4open.science/faq (checked 2026-11-13).

A safe reviewer answer must describe what is actually reachable. Do not claim
that probe weights, hidden caches, all-model wire logs or a public anonymous
repository are available while their status remains missing or unpublished.

The original Base64 snapshot exceeded the GitHub single-push limit and was
uploaded as separate evidence commits. That older upload sequence is retained
below for provenance; the compact update can be pushed in one batch.
See https://docs.github.com/en/get-started/using-git/troubleshooting-the-2-gb-push-limit.

The prepared local history already follows this order: source/runtime commit
`5f40c66`, case evidence `a1e34f3`, behavioral generation/judges `affda03`,
randomized/probe generation `ae68d21`, randomized judges `feed77f`, visual
controls `68aaddb`, and the publication instructions `a9fe77b`/`a1e6dfb`. Push these commits in order after creating the empty source
repository. Use the current `main` HEAD after the final validation commit; do not stop at an intermediate evidence commit.

## GitHub App authorization

The SSH key used for upload and the CLI token do not create a logged-in session
on the mirror service. An owner must sign in at
https://anonymous.4open.science/anonymize and grant its GitHub App read-only
access to this source repository. Grant access only to the intended repository.
Then create the mirror and test it while signed out, including a binary shard
download and `python scripts/evidence.py verify`. Do not replace the private
source URL with an invented anonymous URL. The source stays private.

## Compact source and stale hosting reservations

The compact snapshot on `main` uses binary-framed gzip shards. Its exact source
tree byte count is recorded in `data/FREE_HOSTING_SIZE.json`; it is below the
default 2 GiB total source-file allowance. Git history size is a different
quantity: older, larger revisions remain in history, so choose the latest
`main` commit when preparing the mirror. No history rewrite is required.

The service's upstream `reserveRepository` implementation preserves a
reservation's maximum previous size when refreshing the same anonymous ID.
If the previous failed mirror still reports quota exhaustion after shrinking
the source, remove that failed mirror in the service dashboard, wait until
removal completes, and create a fresh anonymous mirror pinned to the new
`main` revision. Deleting the GitHub source repository is unnecessary. If a
stale reservation still blocks a fresh mirror, ask the service operator to
reconcile the reservation; do not assume a paid slot is required.
Source: https://github.com/tdurieux/anonymous_github/blob/main/src/core/billing/quotas.ts
(checked 2026-11-14; the hosted deployment may differ).

The compact transport update adds approximately 1.2 GiB of new shard objects,
which fits GitHub's 2 GiB single-push limit. Retained older history is not part
of the current source-file measurement.
