# Portable PRISM spatial readouts

Install this snapshot with `pip install -e .` for NumPy-only cached readout.
Use `pip install -e '.[internal]'` only for optional backbone capture; validate
the checkpoint and runtime separately. The original upstream usage document is
preserved at `../provenance/prism/READOUT_UPSTREAM.md`; its clone commands and
source-root imports refer to upstream's flat layout, not this src-layout package.

## Frozen models

Both use Qwen3.8-27B zero-based block 35 output, hidden size 5120, an exact
answer-pre window `[p-4,p)`, rank 512 and 12 original-roster object slots.
1D and 2D have different basis matrices. No current-answer token is included.
Means, projection, head multiplication and A/B differences are computed in
float64, without centering, intercept or normalization. Scores are not probabilities.
Positive x means A is right of B; positive y means A is above B. Zero selects
RIGHT / NE. Preserve object-roster order; do not sort names before assigning slots.

## Use a real bundle

Weights are not shipped. Each approved bundle will contain `basis.npy`,
`weights.npy`, `metadata.json`; keep them together and verify the metadata.
The registry in `models/ARTIFACTS.json` records what remains unavailable.

```python
from prism_readout import load_bundle
reader = load_bundle("models/1d")
a, b = reader.object_slots(["A", "B"], [("A", "B")])
# hidden: [tokens, 5120]; p: absolute answer-token position
result = reader.read_hidden(hidden, [p], a, b)
```

Existing windows `[N,4,5120]` can use `read_windows`; precomputed means
`[N,5120]` can use `read_means`. uint16 input is decoded as BF16 bits. Cropped
caches require the correct `hidden_offset`. Queries must be aligned to the exact
recorded token IDs; string re-tokenization does not establish that alignment.
The CLI requires explicit positions and slots and refuses overwriting outputs.

## Optional capture

`capture_windows` and `read_from_model` lazily import Torch. The model must
be frozen and in eval mode; the historical activation-gradient prefix-forward
path must run outside `torch.inference_mode()`. Use the exact checkpoint,
recorded input IDs, block definition and original roster. A cached-head regression
is not a substitute for real GPU capture calibration.

The included heads describe answer-pre relations. READY/cone analyses and claims
about private layout storage require separate experiments and evidence.
