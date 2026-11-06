# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
#
# Modified from the upstream jacobian-lens release: ``JacobianLens`` gained an
# optional ``row_tokens``, making it able to hold a restricted fit whose rows
# are token readouts rather than a full transport, plus the shape validation and
# the ``apply``/``merge``/``save`` handling that distinction requires. A lens
# with ``row_tokens=None`` behaves exactly as upstream. See ./NOTICE and
# jlens/basis.py.
"""Applying a fitted Jacobian lens.

A :class:`JacobianLens` holds the per-layer ``J_l`` matrices produced by
:func:`jlens.fitting.fit`. :meth:`JacobianLens.apply` runs a forward pass and
reads out the requested layers; :meth:`JacobianLens.transport` is the bare
``J_l @ h`` for callers that already have residuals.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch

from jlens.hooks import ActivationRecorder
from jlens.protocol import LensModel


class JacobianLens:
    """A fitted Jacobian lens: per-layer ``J_l`` matrices and the readout method.

    A lens is either *full*, with ``[d_model, d_model]`` transports that still
    have to be unembedded, or *restricted*, with ``[len(row_tokens), d_model]``
    rows that already are the readout for specific tokens. The two are not
    interchangeable and :attr:`row_tokens` is what distinguishes them.

    Attributes:
        jacobians: ``{layer_index: Tensor[n_rows, d_model]}``. Each ``J_l``
            maps the residual at layer ``l`` into the final-layer basis, or
            directly onto :attr:`row_tokens` when restricted.
        source_layers: Sorted list of fitted layer indices.
        n_prompts: Number of prompts the lens was averaged over.
        d_model: Residual-stream width.
        row_tokens: Vocabulary ids the rows score, in row order, or ``None``
            for a full lens.
    """

    def __init__(
        self,
        jacobians: dict[int, torch.Tensor],
        *,
        n_prompts: int,
        d_model: int,
        row_tokens: Sequence[int] | None = None,
    ) -> None:
        self.jacobians = {layer: J.float() for layer, J in jacobians.items()}
        self.source_layers = sorted(self.jacobians)
        self.n_prompts = n_prompts
        self.d_model = d_model
        self.row_tokens = None if row_tokens is None else [int(t) for t in row_tokens]

        widths = {tuple(J.shape) for J in self.jacobians.values()}
        if len(widths) != 1:
            raise ValueError(f"jacobians disagree on shape: {sorted(widths)}")
        n_rows, width = widths.pop()
        if width != d_model:
            raise ValueError(f"jacobians have width {width}, expected {d_model}")
        if self.row_tokens is not None and len(self.row_tokens) != n_rows:
            raise ValueError(
                f"row_tokens has {len(self.row_tokens)} entries but the "
                f"jacobians have {n_rows} rows"
            )
        self.n_rows = n_rows

    @property
    def is_restricted(self) -> bool:
        """Whether the rows are token readouts rather than a full transport."""
        return self.row_tokens is not None

    def __repr__(self) -> str:
        kind = (
            f"row_tokens={len(self.row_tokens)}"
            if self.is_restricted
            else f"n_rows={self.n_rows}"
        )
        return (
            f"JacobianLens(d_model={self.d_model}, {kind}, "
            f"n_prompts={self.n_prompts}, "
            f"source_layers=[{self.source_layers[0]}..{self.source_layers[-1]}] "
            f"({len(self.source_layers)} layers))"
        )

    def save(self, path: str, *, dtype: torch.dtype = torch.float16) -> None:
        """Save to ``path``. Jacobians are stored as ``dtype`` (default fp16:
        halves file size; entries are O(1) so the range is not a constraint
        and fp16's extra mantissa bits beat bf16 here)."""
        torch.save(
            {
                "J": {layer: J.to(dtype) for layer, J in self.jacobians.items()},
                "n_prompts": self.n_prompts,
                "source_layers": self.source_layers,
                "d_model": self.d_model,
                "row_tokens": self.row_tokens,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> JacobianLens:
        """Load a lens previously written by :meth:`save`."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if "J" not in checkpoint:
            raise ValueError(
                f"{path} is not a JacobianLens file "
                f"(found keys {sorted(checkpoint)!r}; a fit() checkpoint?)"
            )
        return cls(
            jacobians=checkpoint["J"],
            n_prompts=checkpoint["n_prompts"],
            d_model=checkpoint["d_model"],
            row_tokens=checkpoint.get("row_tokens"),
        )

    @classmethod
    def from_pretrained(
        cls,
        name_or_path: str,
        *,
        filename: str = "lens.pt",
        revision: str | None = None,
    ) -> JacobianLens:
        """Load a lens from a local file, a local directory, or a HuggingFace
        Hub ``repo_id``. ``filename`` is the path inside the directory or repo
        (so one Hub repo can host lenses for many models); ignored when
        ``name_or_path`` is itself a file. ``revision`` selects a Hub branch,
        tag, or commit. Deserialisation goes through :meth:`load`
        (``weights_only=True``)."""
        if os.path.isfile(name_or_path):
            return cls.load(name_or_path)
        if not os.path.isdir(name_or_path):
            from huggingface_hub import snapshot_download

            name_or_path = snapshot_download(
                name_or_path, allow_patterns=[filename], revision=revision
            )
        return cls.load(os.path.join(name_or_path, filename))

    @classmethod
    def merge(cls, lenses: Sequence[JacobianLens]) -> JacobianLens:
        """Combine lenses fitted on disjoint prompt subsets into one
        (``n_prompts``-weighted mean of the inputs).

        Args:
            lenses: Lenses to merge. Must agree on ``source_layers`` and
                ``d_model``.

        Raises:
            ValueError: If ``lenses`` is empty or the inputs disagree on shape.
        """
        if not lenses:
            raise ValueError("merge() needs at least one lens")
        first = lenses[0]
        for other in lenses[1:]:
            if (
                other.source_layers != first.source_layers
                or other.d_model != first.d_model
            ):
                raise ValueError("lenses disagree on source_layers / d_model")
            # Rows are only commensurable if they score the same tokens in the
            # same order; averaging across vocabularies would be meaningless.
            if other.row_tokens != first.row_tokens:
                raise ValueError("lenses disagree on row_tokens")
        n_total = sum(lens.n_prompts for lens in lenses)
        merged: dict[int, torch.Tensor] = {}
        for layer in first.source_layers:
            weighted_sum = sum(
                lens.jacobians[layer] * lens.n_prompts for lens in lenses
            )
            merged[layer] = weighted_sum / n_total
        return cls(
            jacobians=merged,
            n_prompts=n_total,
            d_model=first.d_model,
            row_tokens=first.row_tokens,
        )

    def transport(self, residual: torch.Tensor, layer: int) -> torch.Tensor:
        """Map a residual at ``layer`` into the final-layer basis: ``J_l @ h``.

        Args:
            residual: Tensor of shape ``[..., d_model]``.
            layer: Source layer index (must be in :attr:`source_layers`).
        """
        J_bar = self.jacobians[layer].to(residual.device)
        return residual @ J_bar.T

    @torch.no_grad()
    def apply(
        self,
        model: LensModel,
        prompt: str,
        *,
        layers: Sequence[int] | None = None,
        positions: Sequence[int] | None = None,
        max_seq_len: int = 512,
        use_jacobian: bool = True,
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Run ``model`` on ``prompt`` and return lens logits at ``positions``.

        Args:
            model: The model to read out from.
            prompt: Input text.
            layers: Layers to read out at. Defaults to all of
                :attr:`source_layers`. Must be a subset of
                :attr:`source_layers` when ``use_jacobian`` is ``True``.
            positions: Token positions to read out (Python indexing into the
                sequence; negative indices count from the end). ``None`` returns
                every position.
            max_seq_len: Truncate the prompt to this many tokens.
            use_jacobian: If ``False``, skip the ``J_l`` transport (vanilla
                logit-lens baseline).

        Returns:
            A triple ``(lens_logits, model_logits, input_ids)``. ``lens_logits``
            maps each requested layer to a ``[n_positions, vocab_size]`` tensor,
            or ``[n_positions, len(row_tokens)]`` for a restricted lens;
            ``model_logits`` is the model's actual final-layer logits at the
            same positions, sliced to :attr:`row_tokens` in the restricted case
            so the two stay comparable. ``n_positions`` is ``len(positions)``,
            or the full sequence length when ``positions`` is ``None``.

            For a restricted lens the values are *unnormalised* readouts: the
            final RMSNorm is not applied, so they are not on the same scale as
            ``model_logits`` even though they are aligned with it column-wise.
            Compare tokens within a position, not readouts against logits.

        Raises:
            ValueError: If any requested layer is out of range for the model,
                or (with ``use_jacobian``) not in :attr:`source_layers`, or if
                ``use_jacobian`` is ``False`` on a restricted lens.
        """
        if self.is_restricted and not use_jacobian:
            raise ValueError(
                "use_jacobian=False asks for a logit-lens baseline, but a "
                "restricted lens has no transport to skip -- its rows *are* "
                "the readout. Build the baseline from model.unembed directly."
            )
        if layers is None:
            layers = self.source_layers
        out_of_range = sorted(l for l in set(layers) if not 0 <= l < model.n_layers)
        if out_of_range:
            raise ValueError(
                f"layers {out_of_range} out of range for a {model.n_layers}-layer model"
            )
        unknown = set(layers) - set(self.source_layers)
        if use_jacobian and unknown:
            raise ValueError(
                f"layers {sorted(unknown)} not in source_layers; "
                f"fitted layers are {self.source_layers}"
            )
        final_layer = model.n_layers - 1
        record_at = sorted(set(layers) | {final_layer})

        input_ids = model.encode(prompt, max_length=max_seq_len)
        with ActivationRecorder(model.layers, at=record_at) as recorder:
            model.forward(input_ids)
            activations = {i: recorder.activations[i].detach() for i in record_at}

        def select(layer: int) -> torch.Tensor:
            """Residuals at the requested positions: ``[n_positions, d_model]``."""
            full = activations[layer][0]  # [seq_len, d_model]
            return (full if positions is None else full[list(positions)]).float()

        lens_logits: dict[int, torch.Tensor] = {}
        for layer in layers:
            residual = select(layer)
            if not use_jacobian:
                lens_logits[layer] = model.unembed(residual).float().cpu()
            elif self.is_restricted:
                # Rows already carry gamma * W_U[v], so the transport lands on
                # the tokens; unembedding again would be a second projection.
                lens_logits[layer] = self.transport(residual, layer).float().cpu()
            else:
                lens_logits[layer] = (
                    model.unembed(self.transport(residual, layer)).float().cpu()
                )

        model_logits = model.unembed(select(final_layer)).float().cpu()
        if self.is_restricted:
            model_logits = model_logits[:, self.row_tokens]
        return lens_logits, model_logits, input_ids
