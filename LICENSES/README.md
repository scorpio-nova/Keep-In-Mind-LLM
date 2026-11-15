# Licensing boundaries

- `src/prism_readout`, PRISM-original `jlens` modules, PRISM tests and scripts:
  MIT, copyright 2026 Anonymous authors; see `PRISM-MIT.txt`.
- Vendored/modified Jacobian Lens components: Apache-2.0; retain
  `JacobianLens-Apache-2.0.txt`, `JacobianLens-NOTICE.txt` and the copies in
  `src/jlens`. The NOTICE lists the file-level boundaries.
- Project-original behavioral `prsc` source and accompanying original code/docs:
  MIT; see the top-level `LICENSE` for scope.
- Frozen task/judge artifacts, numeric observations and final behavioral figures:
  CC BY 4.0; see `DATA_LICENSE.md` and `CC-BY-4.0.txt`.

The author selected MIT for behavioral code and CC BY 4.0 for data/figures on
2026-11-06. Anonymous project attribution is used during review. A software
distribution includes components under MIT and Apache-2.0; no single top-level
license supersedes the upstream notices. The included numeric data license
does not extend to unshipped raw transcripts or model weights.

## Expanded evidence/runtime source (2026-11-13)

Original project generation/judge/scoring scripts in `runtimes/workspace/` are
covered by the top-level MIT grant. Vendored Transformers inspection sources
retain their Hugging Face copyright headers and Apache-2.0 terms; the complete
Apache-2.0 text is already included as `JacobianLens-Apache-2.0.txt`. That filename
does not limit the legal text to one upstream project. PRISM and Jacobian Lens
retain their existing notices. Evidence shard membership does not change the
license of embedded third-party code, datasets or model checkpoints. Released
contributor-owned transcript/judge evidence follows DATA_LICENSE.md.

## Anonymous review attribution

Project-contributor attribution in MIT notices is rendered as Anonymous authors
for double-blind review. Permission/warranty text and unrelated third-party
notices are retained. Identifying source repository URLs and commits are withheld.
The transferred probe implementation and weights use the supplied MIT grant;
contributor-owned probe datasets follow DATA_LICENSE.md.
