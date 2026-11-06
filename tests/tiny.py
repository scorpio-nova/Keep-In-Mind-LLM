#!/usr/bin/env python3
"""A minimal :class:`~jlens.protocol.LensModel` for testing.

Small enough that a *full* ``[d_model, d_model]`` fit runs in under a second,
which is what makes it possible to check a restricted fit against the full one
directly. Blocks return a bare tensor and are plain residual maps, matching the
convention :class:`~jlens.hooks.ActivationRecorder` assumes: layer ``l`` is the
output of block ``l``.

Project-original (MIT). See jlens/NOTICE.
"""

from __future__ import annotations

import hashlib

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * scale).to(x.dtype) * self.weight


class TinyBlock(nn.Module):
    """``x + W2 @ gelu(W1 @ norm(x))``, plus a token-mixing term.

    The mixing is a causal cumulative mean rather than attention: it makes the
    Jacobian depend on position, which is what the estimator averages over, but
    keeps the block cheap and free of masking bugs.
    """

    def __init__(self, d_model: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.norm = RMSNorm(d_model)
        self.up = nn.Linear(d_model, 2 * d_model, bias=False)
        self.down = nn.Linear(2 * d_model, d_model, bias=False)
        self.mix = nn.Linear(d_model, d_model, bias=False)
        for lin in (self.up, self.down, self.mix):
            with torch.no_grad():
                lin.weight.copy_(
                    torch.randn(lin.weight.shape, generator=gen) / d_model**0.5
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        causal_mean = h.cumsum(dim=1) / torch.arange(
            1, h.shape[1] + 1, device=h.device, dtype=h.dtype
        ).view(1, -1, 1)
        x = x + self.mix(causal_mean)
        return x + self.down(torch.nn.functional.gelu(self.up(self.norm(x))))


class TinyLensModel(nn.Module):
    """Implements the ``LensModel`` protocol, plus the ``lm_head`` and
    ``final_norm`` that :func:`jlens.basis.vocab_basis` needs."""

    def __init__(
        self,
        *,
        n_layers: int = 4,
        d_model: int = 16,
        vocab_size: int = 37,
        seed: int = 0,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.n_layers = n_layers
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            TinyBlock(d_model, seed=seed + i + 1) for i in range(n_layers)
        )
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        with torch.no_grad():
            self.embed_tokens.weight.copy_(
                torch.randn(self.embed_tokens.weight.shape, generator=gen)
            )
            self.lm_head.weight.copy_(
                torch.randn(self.lm_head.weight.shape, generator=gen)
                / d_model**0.5
            )
            self.final_norm.weight.copy_(
                1.0 + 0.1 * torch.randn(d_model, generator=gen)
            )
        self.tokenizer = None
        self.eval()
        # The recorder's start_graph_at marks a captured activation as the graph
        # root, which requires that no parameter upstream of it already built a
        # graph. Same reason the real adapter freezes everything.
        for p in self.parameters():
            p.requires_grad_(False)

    def encode(self, text: str, *, max_length: int = 512) -> torch.Tensor:
        """Deterministic pseudo-tokenization: hash the text, take bytes mod vocab."""
        digest = hashlib.sha256(text.encode()).digest()
        n = min(max_length, max(8, len(text) % 24 + 8))
        ids = [digest[i % len(digest)] % self.vocab_size for i in range(n)]
        return torch.tensor([ids], dtype=torch.long)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for block in self.layers:
            x = block(x)
        return x

    def unembed(self, residual: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.final_norm(residual))
