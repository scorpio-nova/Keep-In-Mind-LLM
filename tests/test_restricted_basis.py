#!/usr/bin/env python3
"""Tests for restricted-basis fitting.

The central claim is an exact identity, not an approximation. The estimator
backpropagates a cotangent, and the backward pass is linear in it, so fitting
with cotangent rows ``B`` must give exactly ``B @ J_full`` -- the same thing you
would get by fitting the full transport and projecting afterwards, at
``len(B)/d_model`` of the cost. :func:`test_restricted_equals_projected_full`
pins that down; everything the restricted path claims rests on it.

Run with ``pytest tests/`` or ``python tests/test_restricted_basis.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import pytest
pytest.importorskip("torch", reason="Optional Torch runtime is not installed")
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jlens.basis import first_token_ids, single_token_ids, vocab_basis
from jlens.fitting import fit, jacobian_for_prompt
from jlens.lens import JacobianLens
from tests.tiny import TinyLensModel

PROMPTS = [f"a fitting corpus needs several distinct prompts, number {i}" for i in range(4)]
SKIP_FIRST = 2
LAYERS = [0, 1, 2]


@pytest.fixture(scope="module")
def model() -> TinyLensModel:
    return TinyLensModel()


def test_restricted_equals_projected_full(model: TinyLensModel) -> None:
    """``J_restricted == basis @ J_full``, to floating-point tolerance."""
    torch.manual_seed(0)
    basis = torch.randn(5, model.d_model)

    full, _, _ = jacobian_for_prompt(
        model, PROMPTS[0], LAYERS, skip_first=SKIP_FIRST, dim_batch=4
    )
    restricted, _, _ = jacobian_for_prompt(
        model, PROMPTS[0], LAYERS, skip_first=SKIP_FIRST, dim_batch=4, basis=basis
    )

    for layer in LAYERS:
        assert restricted[layer].shape == (5, model.d_model)
        expected = basis @ full[layer]
        torch.testing.assert_close(restricted[layer], expected, rtol=2e-4, atol=2e-5)


def test_identity_basis_reproduces_full(model: TinyLensModel) -> None:
    """An explicit identity basis is the same fit as ``basis=None``.

    Guards the branch: the ``basis`` code path and the one-hot path must not
    have drifted apart.
    """
    eye = torch.eye(model.d_model)
    full, _, _ = jacobian_for_prompt(
        model, PROMPTS[1], [1], skip_first=SKIP_FIRST, dim_batch=4
    )
    via_basis, _, _ = jacobian_for_prompt(
        model, PROMPTS[1], [1], skip_first=SKIP_FIRST, dim_batch=4, basis=eye
    )
    torch.testing.assert_close(via_basis[1], full[1], rtol=2e-4, atol=2e-5)


def test_dim_batch_does_not_change_the_estimate(model: TinyLensModel) -> None:
    """Batching is a compute detail; it must not move the numbers.

    Also covers ``dim_batch`` being clamped to the row count, which is what
    stops a 4-row basis from replicating the prompt 8 times.
    """
    torch.manual_seed(1)
    basis = torch.randn(3, model.d_model)
    a, _, _ = jacobian_for_prompt(
        model, PROMPTS[2], [0], skip_first=SKIP_FIRST, dim_batch=1, basis=basis
    )
    b, _, _ = jacobian_for_prompt(
        model, PROMPTS[2], [0], skip_first=SKIP_FIRST, dim_batch=64, basis=basis
    )
    torch.testing.assert_close(a[0], b[0], rtol=2e-4, atol=2e-5)


def test_vocab_basis_is_gamma_times_unembed(model: TinyLensModel) -> None:
    ids = [3, 11, 29]
    basis = vocab_basis(model, ids)
    assert basis.shape == (3, model.d_model)
    expected = model.lm_head.weight[ids].float() * model.final_norm.weight.float()
    torch.testing.assert_close(basis, expected)


def test_vocab_basis_rejects_bad_input(model: TinyLensModel) -> None:
    with pytest.raises(ValueError, match="empty"):
        vocab_basis(model, [])
    with pytest.raises(ValueError, match="duplicates"):
        vocab_basis(model, [4, 4])
    with pytest.raises(ValueError, match="out of range"):
        vocab_basis(model, [model.vocab_size])


def test_fit_carries_row_tokens(model: TinyLensModel) -> None:
    ids = [2, 5, 7, 13]
    basis = vocab_basis(model, ids)
    lens = fit(
        model,
        PROMPTS,
        source_layers=LAYERS,
        skip_first=SKIP_FIRST,
        dim_batch=4,
        basis=basis,
        row_tokens=ids,
        checkpoint_path=None,
    )
    assert lens.is_restricted
    assert lens.row_tokens == ids
    assert lens.n_rows == len(ids)
    assert lens.jacobians[0].shape == (len(ids), model.d_model)


def test_fit_rejects_inconsistent_row_tokens(model: TinyLensModel) -> None:
    basis = vocab_basis(model, [1, 2, 3])
    with pytest.raises(ValueError, match="row_tokens has 2 entries"):
        fit(
            model,
            PROMPTS[:1],
            source_layers=[0],
            skip_first=SKIP_FIRST,
            basis=basis,
            row_tokens=[1, 2],
            checkpoint_path=None,
        )
    with pytest.raises(ValueError, match="only means something alongside a basis"):
        fit(
            model,
            PROMPTS[:1],
            source_layers=[0],
            skip_first=SKIP_FIRST,
            row_tokens=[1, 2],
            checkpoint_path=None,
        )


def test_restricted_lens_apply_matches_manual_transport(model: TinyLensModel) -> None:
    """``apply`` on a restricted lens must not unembed twice.

    The rows already carry ``gamma * W_U[v]``, so the readout is the bare
    transport. Getting this wrong would still produce plausible-looking numbers,
    which is why it is asserted against an explicit computation.
    """
    ids = [1, 6, 9]
    lens = fit(
        model,
        PROMPTS[:2],
        source_layers=[0, 1],
        skip_first=SKIP_FIRST,
        dim_batch=4,
        basis=vocab_basis(model, ids),
        row_tokens=ids,
        checkpoint_path=None,
    )
    readout, model_logits, input_ids = lens.apply(
        model, PROMPTS[0], layers=[1], positions=[-1]
    )
    assert readout[1].shape == (1, len(ids))
    # model_logits is sliced to the same columns so the two are comparable.
    assert model_logits.shape == (1, len(ids))

    from jlens.hooks import ActivationRecorder

    with ActivationRecorder(model.layers, at=[1]) as rec, torch.no_grad():
        model.forward(input_ids)
        h = rec.activations[1][0, -1].float()
    torch.testing.assert_close(readout[1][0], h @ lens.jacobians[1].T, rtol=1e-5, atol=1e-6)


def test_restricted_lens_refuses_logit_lens_baseline(model: TinyLensModel) -> None:
    ids = [1, 2]
    lens = fit(
        model,
        PROMPTS[:1],
        source_layers=[0],
        skip_first=SKIP_FIRST,
        basis=vocab_basis(model, ids),
        row_tokens=ids,
        checkpoint_path=None,
    )
    with pytest.raises(ValueError, match="no transport to skip"):
        lens.apply(model, PROMPTS[0], layers=[0], use_jacobian=False)


def test_save_load_roundtrip_preserves_row_tokens(
    model: TinyLensModel, tmp_path: Path
) -> None:
    ids = [4, 8, 12]
    lens = fit(
        model,
        PROMPTS[:1],
        source_layers=[0],
        skip_first=SKIP_FIRST,
        basis=vocab_basis(model, ids),
        row_tokens=ids,
        checkpoint_path=None,
    )
    path = tmp_path / "lens.pt"
    lens.save(str(path), dtype=torch.float32)
    reloaded = JacobianLens.load(str(path))
    assert reloaded.row_tokens == ids
    assert reloaded.is_restricted
    torch.testing.assert_close(reloaded.jacobians[0], lens.jacobians[0])


def test_merge_refuses_mismatched_row_tokens(model: TinyLensModel) -> None:
    def make(ids):
        return fit(
            model,
            PROMPTS[:1],
            source_layers=[0],
            skip_first=SKIP_FIRST,
            basis=vocab_basis(model, ids),
            row_tokens=ids,
            checkpoint_path=None,
        )

    with pytest.raises(ValueError, match="row_tokens"):
        JacobianLens.merge([make([1, 2]), make([3, 4])])
    merged = JacobianLens.merge([make([1, 2]), make([1, 2])])
    assert merged.row_tokens == [1, 2]
    assert merged.n_prompts == 2


def test_lens_rejects_ragged_jacobians() -> None:
    with pytest.raises(ValueError, match="disagree on shape"):
        JacobianLens(
            jacobians={0: torch.zeros(3, 8), 1: torch.zeros(4, 8)},
            n_prompts=1,
            d_model=8,
        )
    with pytest.raises(ValueError, match="width"):
        JacobianLens(jacobians={0: torch.zeros(3, 7)}, n_prompts=1, d_model=8)


class _FakeTokenizer:
    """`HIGHER`/`LOWER` is the real asymmetry this guards against."""

    TABLE = {
        "LEFT": [1],
        "RIGHT": [2],
        "LOWER": [3],
        "HIGHER": [4, 5, 6],
        "HIGH": [4, 7],
    }

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self.TABLE[text]}

    def decode(self, ids):
        return "".join(str(i) for i in ids)


def test_single_token_ids_rejects_multi_token_words() -> None:
    tok = _FakeTokenizer()
    assert single_token_ids(tok, ["LEFT", "RIGHT"]) == [1, 2]
    with pytest.raises(ValueError, match="not single tokens"):
        single_token_ids(tok, ["LOWER", "HIGHER"])


def test_first_token_ids_reports_collisions() -> None:
    tok = _FakeTokenizer()
    ids, collisions = first_token_ids(tok, ["LOWER", "HIGHER"])
    assert ids == [3, 4]
    assert collisions == {}
    # HIGHER and HIGH share a first piece, so no basis can separate them.
    _, collisions = first_token_ids(tok, ["HIGHER", "HIGH"])
    assert collisions == {4: ["HIGHER", "HIGH"]}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
