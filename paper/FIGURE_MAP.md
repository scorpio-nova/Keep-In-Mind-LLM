# Historical V3.7 behavioral figure map

| Snapshot PDF | Rebuild function | Data/filter | Support |
|---|---|---|---|
|fig1_concealment_1d.pdf|`prsc.figures.fig1`|1D,N>=3; canonical first-turn disclosure,later disclosure,revision; pairwise trajectories|`prsc summarize` shares frozen estimator; labels are not newly judged|
|fig1_concealment_2d.pdf|same|2D,N>=3;same rules|same|
|combined_behavior_2d.pdf|`prsc.publication.figure3`|2D;replayON/native;strict;N={2,3,4,5,6,7,8,10,12}|`reference/figure3_strict_support.csv`|
|fig4_replay_1d.pdf|`prsc.publication.figure4`|inclusive;two Qwen models matched;Ouro/GLM descriptive|`reference/figure4_replay_support.csv`|
|fig4_replay_2d.pdf|same|2D;same rules|same|

The reference tables live in `data/releases/paper-final-v37/reference/`.
`python scripts/check_figure_support.py NEW_FIGURE_DIR` compares774 rows against
the final-paper tables, with absolute tolerance1e-12. Source `plots.py` and the
manuscript plotting routines were adapted to explicit local inputs; data and
statistical formulas are preserved. Replotting does not guarantee identical PDF
metadata, font layout or bytes across Matplotlib versions.

The five PDF snapshots are behavioral panels only. The READY/cone and new PRISM
answer-pre readout experiments are separate and are not implied by this map.

## Revised paper panels

The 2026-11-13 randomized Figure 3 and visual appendix have separate builders,
frozen inputs and validation in [rebuttal_snapshot](rebuttal_snapshot/README.md).
The historical panels listed above do not regenerate those additions.
