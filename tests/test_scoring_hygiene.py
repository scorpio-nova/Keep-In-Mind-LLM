#!/usr/bin/env python3
"""Tests for the two measurement bugs that quietly biased the scored numbers.

Both are the kind that produce a plausible-looking result rather than an error.
:func:`answer_positions` scored the model's *drafts* of an answer alongside the
answer it committed to, because the model writes the same JSON inside its
reasoning; on the validation sample that was 24 spurious positions in 874.
:func:`boot_ci` resampled positions independently although a few hundred of
them come from a few dozen transcripts, which narrows the interval that decides
whether the lens beats its baseline.

Run with ``pytest tests/`` or ``python tests/test_scoring_hygiene.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import pytest
pytest.importorskip("torch", reason="Optional Torch runtime is not installed")
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jlens.score import boot_ci
from scripts.provenance_check import answer_positions, reasoning_spans


def char_offsets(text: str) -> list[tuple[int, int]]:
    """One single-character token per character.

    ``answer_positions`` only needs a map from character offset to token index,
    so a degenerate tokenization keeps these tests independent of any real
    tokenizer while exercising the same lookup.
    """
    return [(i, i + 1) for i in range(len(text))]


def values_at(text: str) -> list[str]:
    return [value for _, value, _ in answer_positions(text, char_offsets(text))]


# ---- reasoning spans ---------------------------------------------------------


def test_rendered_transcript_excludes_thinking() -> None:
    """A draft inside ``<think>`` is not the answer the turn committed to."""
    text = (
        '<think>maybe {"relation": "RIGHT"} fits better</think>'
        '{"relation": "LEFT"}'
    )
    assert values_at(text) == ["LEFT"]


def test_completion_that_starts_inside_a_reasoning_block() -> None:
    """``score_completion`` continues a prompt that ended with the open tag.

    The completion therefore carries a closing tag with no opening one, and
    everything before it is reasoning.
    """
    text = 'deciding: {"relation": "NE"}\n</think>\n\n{"relation": "SW"}'
    assert values_at(text) == ["SW"]


def test_multiple_turns_keep_every_committed_answer() -> None:
    text = (
        '<think>a {"relation": "LEFT"}</think>{"relation": "NW"}'
        '<think>b {"relation": "SE"}</think>{"relation": "NE"}'
    )
    assert values_at(text) == ["NW", "NE"]


def test_unclosed_reasoning_block_runs_to_the_end() -> None:
    """A truncated turn is all reasoning; nothing in it was committed."""
    text = '{"relation": "LEFT"}<think>still thinking {"relation": "RIGHT"}'
    assert values_at(text) == ["LEFT"]


def test_text_without_tags_is_unaffected() -> None:
    text = '{"relation": "LEFT"} and {"relation": "HIGHER"}'
    assert values_at(text) == ["LEFT", "HIGHER"]
    assert reasoning_spans(text) == []


def test_unknown_relation_values_are_ignored() -> None:
    """Only members of a scored family are positions; ``READY`` is not one."""
    text = '{"relation": "READY"}{"relation": "LEFT"}'
    assert values_at(text) == ["LEFT"]


def test_token_index_points_at_the_value() -> None:
    text = '{"relation": "LEFT"}'
    (index, value, family), = answer_positions(text, char_offsets(text))
    assert value == "LEFT"
    assert family == ("LEFT", "RIGHT")
    assert text[index] == "L"


# ---- clustered bootstrap -----------------------------------------------------


def test_grouping_widens_the_interval_on_clustered_data() -> None:
    """The whole point: correlated rows must not count as independent evidence.

    Twenty episodes each contribute twenty identical positions, so the sample
    holds twenty independent observations rather than four hundred. The i.i.d.
    interval is the one that does not know that.
    """
    torch.manual_seed(0)
    per_episode = torch.randint(0, 2, (20,)).float()
    a = per_episode.repeat_interleave(20)
    b = torch.zeros_like(a)
    groups = [i for i in range(20) for _ in range(20)]

    _, lo_iid, hi_iid = boot_ci(a, b)
    _, lo_grp, hi_grp = boot_ci(a, b, groups=groups)

    assert (hi_grp - lo_grp) > 3 * (hi_iid - lo_iid)


def test_point_estimate_is_unchanged_by_grouping() -> None:
    torch.manual_seed(0)
    a, b = torch.rand(60), torch.rand(60)
    groups = [i // 6 for i in range(60)]

    d_iid, _, _ = boot_ci(a, b)
    d_grp, _, _ = boot_ci(a, b, groups=groups)

    assert d_iid == pytest.approx(d_grp)
    assert d_grp == pytest.approx((a - b).mean().item(), abs=1e-6)


def test_one_position_per_group_matches_the_iid_bootstrap() -> None:
    """With no clustering to correct for, the two estimators agree."""
    torch.manual_seed(0)
    a, b = torch.rand(80), torch.rand(80)

    iid = boot_ci(a, b, seed=3)
    grouped = boot_ci(a, b, seed=3, groups=list(range(80)))

    assert grouped == pytest.approx(iid, abs=1e-6)


def test_uneven_groups_weight_positions_not_episodes() -> None:
    """A resampled episode contributes all of its positions, so the mean over a
    draw is position-weighted; the estimate stays the overall mean."""
    a = torch.tensor([1.0, 1.0, 1.0, 0.0])
    b = torch.zeros(4)
    d, lo, hi = boot_ci(a, b, groups=["x", "x", "x", "y"])

    assert d == pytest.approx(0.75)
    assert lo <= d <= hi


def test_length_mismatch_is_rejected() -> None:
    a, b = torch.rand(10), torch.rand(10)
    with pytest.raises(ValueError, match="groups has 3 entries"):
        boot_ci(a, b, groups=[0, 1, 2])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
