# Reproduction levels

| Level | Available now | Entry point |
|---|---|---|
| Verify curated source/data hashes | Yes | `prsc verify --root PATH` |
| Recompute behavioral tables | Yes | `prsc summarize --release PATH --output NEW_DIR` |
| Rebuild final main behavioral figures | Yes, optional plotting dependency | `prsc figures --release PATH --output NEW_DIR` |
| Validate memberships and endpoints | Yes | `prsc validate --release PATH` |
| Prepare exact task units | Yes, no inference | `prsc prepare --grid PATH --unit ID --arms on off --output NEW_FILE` |
| Parse and score new saved answers | Yes, graph scoring only | `prsc score --episode PATH --output NEW_FILE` |
| Audit original transcripts/verdicts | Included evidence and offline graph rescoring; LLM rejudging requires an API | `scripts/evidence.py`, `scripts/rescore_transcripts.py` |
| Generate new model answers | Historical runners/adapters included; checkpoints and validated GPU/API environment required | `runtimes/workspace/`, see EVIDENCE.md |
| Run synthetic spatial-readout checks | Yes | `pytest tests/test_relation_readout.py tests/test_readout_artifacts.py` |
| Read real hidden caches | Interface ready, external artifacts required | `prism-readout predict` |
| Load actual frozen heads | Yes, both dimensions | `python -m prism_slot_probe check`; `prism-readout --dimension` loads the bundled heads |
| Refit the frozen relation head | Code and splits included; real hidden features required | `runtimes/prism_slot_probe/examples/train_data.py` |
| Reproduce READY/cone paper panels | No | Original numerical data and generators pending |

Exact task units and query order are preserved in `protocols/task_grid.json`.
The package keeps historical scoring behavior; cleanup does not silently fix
the historical duplicate-JSON-key limitation or recalculate labels. Prospective
parser or judge changes must receive a new result version.

Output directories must be new. Reproduction commands never search sibling
directories, the private parent repository, a user model cache or a remote API.
Internal capture requires the exact backbone/tokenizer revision, rendered input
IDs and original object roster. A compatible tensor shape is not proof of a
compatible checkpoint. Recorded PRISM capture environment is Python 3.12.11,
Torch 2.8.0 and Transformers 5.16.1; the generic optional dependency bounds do
not reproduce that environment automatically.

PRISM source reports are in `provenance/prism/`. Their real-cache measurements
were performed by the collaborator; actual weights are now distributed, but the local snapshot cannot independently
repeat real-cache measurements until hidden arrays are supplied. Tests requiring Torch are explicitly
excluded from collection when Torch is absent; two real-cache tests skip when
the unshipped historical inputs are absent. Neither means full GPU reproduction.
