# Revised paper figure/table snapshot (2026-11-13)

This is an additional frozen snapshot of the current paper's offline plotting
code and numerical inputs. It is separate from `paper-final-v37` and the older
PDFs in `paper/figures/`. No manuscript text, paper Git history or Overleaf
credentials are included. `SOURCE_MAP.json` records source/released hashes.

- `tools/randomized_behavior/`: revised Figure 3 and per-model curves; 1,500
  greedy trajectories across 15 model settings, 1,800 curve points, 300
  constant-label controls; sample SD is descriptive.
- `tools/vlm/`: revised visual appendix tables and plots, with separate task,
  validity and scene-intersection rules.
- `tools/external_eval/`: historical 13-model numerical panels and replay
  contrasts. These do not overwrite revised randomized figures.

Verify the revised randomized snapshot without inference:

```sh
python paper/rebuttal_snapshot/tools/randomized_behavior/verify.py
```

To render, copy this small snapshot to a new working folder first; the original
builders write under their paper root. For example, from that copied root:

```sh
python tools/randomized_behavior/build_main.py
python tools/vlm/build.py
python tools/external_eval/build.py --output build/external-eval
```

Use the CPU analysis environment. The raw transcripts are in the separately
restorable evidence groups. Trace them by source hash with:

```sh
python scripts/evidence.py extract --group randomized-generation \
  --group strong-generation --group randomized-judges-and-controls \
  --output artifacts/raw-randomized
python scripts/audit_randomized_transcripts.py --evidence artifacts/raw-randomized \
  --output artifacts/randomized-audit
```

The original-paper transcript audit and revised-figure source audit are separate
checks. Synthetic/closed-provider hidden states and missing PRISM weights are
not supplied by these numerical snapshots.
