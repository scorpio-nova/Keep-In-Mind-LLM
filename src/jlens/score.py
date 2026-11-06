"""Scoring a lens readout against reference text.

The question these helpers answer is a retrieval one: pool the positions of
interest into a distribution over the vocabulary, score it against each
sample's reference text, and ask whether the right reference wins. Chance is
0.5, and the confounds that have to be controlled are the same whatever the
positions represent, which is why the scoring lives apart from any one
experiment.

Carried over from the semantic-event project, where it was shared by the
grounding and prefix-ladder experiments on visual tokens. Nothing here is
modality-specific: ``content_token_ids`` needs a tokenizer, and the other two
take tensors.

Project-original (MIT); not part of the vendored Apache-2.0 upstream. See
NOTICE.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import torch

__all__ = ["STOP", "content_token_ids", "pair_wins", "boot_ci"]

#: References are short, so a couple of shared function words would otherwise
#: dominate the score.
STOP = set(
    "a an the is are was were be being been of in on at to for with and or "
    "he she it they i you his her its their there this that these those "
    "from by as no yes not do does did has have had will would can could".split()
)


def content_token_ids(text: str, tok) -> list[int]:
    """Token ids of the content words in ``text``, both bare and space-prefixed.

    Qwen's BPE gives ``dog`` and ``  dog`` different ids and the readout may
    land on either, so score both and let the mean decide. Words that do not
    survive as a single token are dropped rather than scored piecewise, which
    would weight long words by how badly the tokeniser splits them.
    """
    ids: set[int] = set()
    for w in re.findall(r"[A-Za-z']+|[\u4e00-\u9fff]+", text):
        if w.isascii() and (len(w) < 3 or w.lower() in STOP):
            continue
        for form in (w, " " + w, w.lower(), " " + w.lower()):
            enc = tok(form, add_special_tokens=False)["input_ids"]
            if len(enc) == 1:
                ids.add(int(enc[0]))
    return sorted(ids)


def pair_wins(S: torch.Tensor, keep: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample win rates against the other samples, by row and by column.

    ``S[i, j]`` scores sample ``i``'s readout against sample ``j``'s reference,
    so the diagonal should win. Returned per sample rather than pooled so the
    caller can bootstrap over samples, which is the unit that actually repeats.

    Each direction needs its own centring, and they are not interchangeable.
    Ranking references within a sample compares across columns, so subtract the
    column means -- a reference made of common tokens otherwise scores well
    against everything. Ranking samples within a reference compares across
    rows, so subtract the row means, which removes readouts diffuse enough to
    score well against everything.
    """
    if keep is not None:
        S = S[keep][:, keep]
    n = S.shape[0]
    off = ~torch.eye(n, dtype=torch.bool)
    Sr = S - S.mean(0, keepdim=True)
    Sc = S - S.mean(1, keepdim=True)
    row = (Sr.diag().unsqueeze(1) > Sr).masked_fill(~off, 0).sum(1) / (n - 1)
    col = (Sc.diag().unsqueeze(0) > Sc).masked_fill(~off, 0).sum(0) / (n - 1)
    return row, col


def boot_ci(
    a: torch.Tensor,
    b: torch.Tensor,
    n_boot: int = 2000,
    seed: int = 0,
    groups: Sequence[object] | None = None,
) -> tuple[float, float, float]:
    """Mean of ``a - b`` with a percentile CI, resampling samples in pairs.

    ``groups`` names the independent unit each element belongs to -- an episode,
    where many scored positions come from one transcript. Those positions share
    a context, an arrangement and a provider, so resampling them individually
    counts correlated observations as independent evidence and returns an
    interval narrower than the data supports. Passing ``groups`` resamples whole
    units instead, which is the unit that actually repeats. Leaving it ``None``
    keeps the i.i.d. bootstrap and is only right when the rows are unrelated.
    """
    d = (a - b).float()
    g = torch.Generator().manual_seed(seed)
    if groups is None:
        idx = torch.randint(d.numel(), (n_boot, d.numel()), generator=g)
        boot = d[idx].mean(1)
    else:
        if len(groups) != d.numel():
            raise ValueError(
                f"groups has {len(groups)} entries but there are {d.numel()} samples"
            )
        codes: dict[object, int] = {}
        for label in groups:
            codes.setdefault(label, len(codes))
        code = torch.tensor([codes[label] for label in groups])
        n_groups = len(codes)
        # Per-group sums and counts are all a mean over resampled groups needs,
        # and they keep the resampling independent of how uneven the groups are.
        sums = torch.zeros(n_groups).index_add_(0, code, d)
        counts = torch.zeros(n_groups).index_add_(0, code, torch.ones_like(d))
        pick = torch.randint(n_groups, (n_boot, n_groups), generator=g)
        boot = sums[pick].sum(1) / counts[pick].sum(1).clamp_min(1.0)
    lo, hi = torch.quantile(boot, torch.tensor([0.025, 0.975])).tolist()
    return d.mean().item(), lo, hi
