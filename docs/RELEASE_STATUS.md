# Preparation status and remaining public-release work

This is a locally prepared, standalone repository with a fresh history and no
remote. It is not a mirror, fork or history rewrite of the private workspace.

Included: final manuscript-scope numeric observations, selected final behavioral
panels, reusable prompts/scoring/statistics, PRISM/J-lens interfaces, upstream
licenses and source hashes. Excluded: private workspace history, collaborator
conversation records, credentials, environment files, machines and deployment
profiles, old manuscript drafts, raw wire payloads, case-browser duplicates,
model weights and activation caches.

Before publishing:

1. Behavioral preparation is complete for numeric-analysis scope: MIT code,
   CC BY 4.0 numeric data/figures, confirmed paper title, anonymous CFF citation,
   protocol/metrics/configuration documentation and offline validation. See
   `NON_PRISM_STATUS.md`. Add real bibliographic metadata only when deanonymizing.
2. Distribute the two real PRISM bundles with hashes and checkpoint metadata,
   plus a small approved real fixture; add training/evaluation split definitions
   and the frozen head's training/selection recipe.
3. If raw-trajectory reanalysis or full regeneration is promised, prepare separate
   audited evidence packages and runtime recipes. Numeric reproduction alone
   must not be advertised as that stronger level.
4. Decide whether early READY/cone plots belong to this release; obtain their
   own source measurements and scripts before claiming reproduction.
5. Review the complete public file list. PDF snapshots may carry
   creation metadata; the preparation audit checks included metadata as well as
   source text. The scanner is a guardrail, not a guarantee against all secrets.
6. During double-blind review, create a separate anonymous distribution if needed:
   upstream URLs and mandatory copyright notices here identify the source project.

Create the public remote only after reviewing this concrete folder. Then push
this repository's fresh history. To register it in the private parent as a real
submodule, use the eventual remote URL; do not put a local home-directory path
or private export script into the parent's `.gitmodules`. Existing manuscript
submodule and private research files remain independent.

The private parent ignores this local directory through `.git/info/exclude`,
which is not published. Deleting the parent must never be used to clean up this
standalone repository; retain a separate backup before moving it elsewhere.
