# Probe transfer status and remaining materials (2026-11-15)

The collaborator transfer is integrated at `runtimes/prism_slot_probe/`.
This page supersedes the earlier source-only audit. Identifying upstream
repository names and commits are withheld during anonymous review.

## Received

- Both frozen 1D/2D probes, including their actual U and W arrays, original NPZ hashes and model/checkpoint settings. Ordered fragments reassemble byte-for-byte to the transferred NPZ files.
- Original 1D/2D and canonical A/B positive-control data: 31,050 labeled queries, train/validation/test membership, object rosters, source dialogues, prompt/generated token IDs and absolute answer positions.
- Window-mean preparation, fixed-basis Logistic head fitting, gradient-to-basis computation, prediction and hierarchical statistics code.
- Historical source references and dataset checksums. These paths are relative experiment identifiers, not required machine paths.

## Still needed from the collaborator

1. **Real hidden caches**, or at least a small real 1D and 2D fixture with reference predictions: hidden NPY/BF16 arrays, exact token IDs, answer positions, offsets, query/trajectory IDs, roster, checkpoint/layer metadata and checksums. Token IDs are included, but tokens are not hidden-state tensors.
2. **Full from-scratch provenance:** original training gradients, historical tokenizer filtering/backward collection orchestration, parameter-search/selection records and a locked original fitting environment. The current fixed-basis fitting implementation is released; the full historical collection/search pipeline is not.
3. **READY/cone panel sources**, if these panels remain in the paper: original numerical measurements, generators, source trajectory crosswalk and figure-to-data map.

The transferred README reports 1D 2590/3104 and 2D joint 2598/3054 with matching
historical hidden states. These remain collaborator-reported baselines. Local
checks load real weights, verify all dataset hashes/splits/token alignment and
compare the two inference interfaces on synthetic inputs; they do not verify
these accuracies without the real caches.

See `models/ARTIFACTS.json`, `data/PROBE_INTEGRATION_AUDIT.json`, and the
[probe instructions](../runtimes/prism_slot_probe/README.md).
