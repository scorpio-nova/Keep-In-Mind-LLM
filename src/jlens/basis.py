#!/usr/bin/env python3
"""Cotangent bases for restricted Jacobian fits.

:func:`jlens.fitting.fit` normally estimates the full ``[d_model, d_model]``
transport, one backward pass per output dimension. That is 5120 passes per
prompt on Qwen3.8-27B, and almost all of it is thrown away if the question only
concerns a handful of tokens.

Passing a basis instead fits the lens *rows* for those tokens directly, in
``len(V)`` passes. The readout we ultimately want is

.. math:: \\mathrm{logit}_v(h) = \\langle \\gamma \\odot W_U[v],\\;
          \\mathrm{RMSNorm}(\\bar{J}_l h) \\rangle

so setting the cotangent to :math:`\\gamma \\odot W_U[v]` -- the gradient of the
pre-norm linear part -- yields exactly the composed readout for token ``v``.
RMSNorm is dropped in the process, but it rescales by a positive scalar that is
shared across the whole vocabulary, so the *ranking* among the fitted tokens is
identical to what the full fit would give. Only the absolute logit scale is
lost, which matters for comparing against raw model logits and not for
comparing tokens with each other.

Worth doing whenever ``len(V) < d_model``, which for a binary or four-way
answer set is a reduction of three orders of magnitude.

Project-original (MIT); the pluggable-basis idea comes from the semantic-event
fitting pipeline rather than the vendored upstream. See NOTICE.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

__all__ = ["first_token_ids", "single_token_ids", "vocab_basis"]


def single_token_ids(tokenizer, words: Sequence[str], *, prefix: str = "") -> list[int]:
    """Token ids for ``words``, requiring each to be exactly one token.

    A restricted basis is only a faithful readout of a word if that word *is* a
    token; otherwise the fitted row scores the word's first piece, which it may
    share with unrelated words. This raises rather than letting that pass
    silently, because the failure is invisible downstream -- it looks like a
    weak effect, not a broken measurement.

    Args:
        tokenizer: A HuggingFace tokenizer.
        words: Surface forms to look up.
        prefix: Prepended to each word before tokenizing. Use ``" "`` for
            mid-sentence forms; the default suits words that follow a JSON
            quote or a newline.

    Returns:
        One token id per word, in order.

    Raises:
        ValueError: If any word is not a single token, naming the offenders and
            how they split.
    """
    ids, bad = [], []
    for word in words:
        pieces = tokenizer(prefix + word, add_special_tokens=False)["input_ids"]
        if len(pieces) != 1:
            bad.append(f"{prefix + word!r} -> {[tokenizer.decode([p]) for p in pieces]}")
        else:
            ids.append(int(pieces[0]))
    if bad:
        raise ValueError(
            "these are not single tokens, so a per-token basis row would not "
            "mean what it appears to: " + "; ".join(bad) + ". Use first_token_ids "
            "if a first-piece contrast is genuinely what you want."
        )
    return ids


def first_token_ids(tokenizer, words: Sequence[str], *, prefix: str = "") -> list[int]:
    """First token id of each word, and whether the set stays distinguishable.

    The documented fallback for answer sets that are not uniformly single
    tokens -- ``HIGHER`` is three tokens while its own alternative ``LOWER`` is
    one, so no single position carries a whole-word contrast between them. A
    first-piece contrast is still well defined *provided* the first pieces
    differ across the set, which is what the second return value reports.

    Returns:
        ``(ids, collisions)`` where ``collisions`` maps a shared first token to
        the words that share it. A non-empty ``collisions`` means those words
        cannot be told apart by this basis.
    """
    ids = [
        int(tokenizer(prefix + w, add_special_tokens=False)["input_ids"][0])
        for w in words
    ]
    seen: dict[int, list[str]] = {}
    for word, tid in zip(words, ids, strict=True):
        seen.setdefault(tid, []).append(word)
    return ids, {tid: ws for tid, ws in seen.items() if len(ws) > 1}


def vocab_basis(model, token_ids: Sequence[int]) -> torch.Tensor:
    """Cotangent rows for ``token_ids``: ``gamma * W_U[token_ids]``.

    Args:
        model: A :class:`~jlens.protocol.LensModel` that also exposes
            ``lm_head`` and ``final_norm``. The plain protocol only promises
            :meth:`unembed`, which is not enough here: we need the *linear*
            part of the unembedding, and ``unembed`` folds in a nonlinearity
            whose linearisation would depend on the residual it is evaluated at.
        token_ids: Vocabulary subset to fit rows for.

    Returns:
        ``[len(token_ids), d_model]`` float32 tensor on the CPU. Row ``i``
        corresponds to ``token_ids[i]``; keep that mapping, since
        :class:`~jlens.lens.JacobianLens` stores it as ``row_tokens``.

    Raises:
        ValueError: If ``token_ids`` is empty or contains duplicates or ids
            outside the vocabulary.
        AttributeError: If ``model`` lacks ``lm_head`` or ``final_norm``.
    """
    ids = list(token_ids)
    if not ids:
        raise ValueError("token_ids is empty")
    if len(set(ids)) != len(ids):
        raise ValueError("token_ids contains duplicates; rows would be degenerate")

    for attr in ("lm_head", "final_norm"):
        if getattr(model, attr, None) is None:
            raise AttributeError(
                f"model has no {attr}; a restricted basis needs the linear part "
                "of the unembedding, not just unembed()"
            )

    unembed_weight = model.lm_head.weight  # [vocab, d_model]
    vocab_size = unembed_weight.shape[0]
    out_of_range = [i for i in ids if not 0 <= i < vocab_size]
    if out_of_range:
        raise ValueError(f"token ids {out_of_range} out of range for vocab {vocab_size}")

    index = torch.tensor(ids, device=unembed_weight.device)
    rows = unembed_weight.index_select(0, index).float()
    gamma = model.final_norm.weight.detach().float().to(rows.device)
    return (rows * gamma).cpu()
