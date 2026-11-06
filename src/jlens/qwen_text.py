#!/usr/bin/env python3
"""Text-only ``LensModel`` for Qwen decoder checkpoints.

Several families are used here and the adapter is deliberately one piece of
code for all of them, because everything that differs is either irrelevant to a
text-only fit or discovered at load time:

* ``qwen3`` -- Qwen3-4B-Instruct-2507/Thinking-2507, and the rest of the
  text-only Qwen3 line: 36 layers, ``d_model`` 2560, uniform full attention,
  ordinary 1-D RoPE, tied embeddings, and no vision tower at all;
* ``qwen3_5`` -- Qwen3.5/3.6/3.8, e.g. Qwen3.8-27B: 64 layers, ``d_model``
  5120, a *hybrid* stack of gated-DeltaNet and full-attention blocks, 4-row
  M-RoPE;
* ``qwen3_vl`` -- Qwen3-VL-4B-Instruct/Thinking: 36 layers, ``d_model`` 2560,
  uniform full attention, 3-row M-RoPE.

The one load-time branch is which ``Auto`` class to use: a text-only checkpoint
is a ``...ForCausalLM`` and a multimodal one a ``...ForConditionalGeneration``,
detected by whether the config carries a ``vision_config``.

This is the piece upstream's dropped ``hf.py`` used to supply. It is small
because text asks nothing of the model that the protocol does not already
express:

* the text model's ``forward`` accepts ``input_ids`` directly and derives its
  own position tensor from ``torch.arange`` when ``position_ids`` is ``None``.
  Text-only input therefore needs no position bookkeeping at all -- unlike
  video, where the temporal row has to be constructed by hand. The rope layout
  differs across these families (1-D, 3-row, 4-row) and that is precisely why
  nothing here constructs positions: :meth:`self_check` verifies the assumption
  end-to-end instead, by requiring this adapter's readout to reproduce the
  checkpoint's own logits;
* the decoder layer's ``forward`` returns a bare tensor that is the full
  residual stream (``residual + attn``, then ``residual + mlp``), which is
  exactly the convention ``ActivationRecorder`` and the fitting estimator
  assume: layer ``l`` is the *output* of block ``l``, and ``target_layer =
  n_layers - 1`` is the pre-final-norm residual.

On the multimodal checkpoints the vision tower is loaded and then never used.
Splitting it out would mean re-deriving which checkpoint shards belong to the
text stack, and the tower is a small fraction of the weights either way, so it
is not worth the fragility. The ``qwen3`` checkpoints have no tower to skip.

Heterogeneous stacks
--------------------

Where a stack interleaves block types -- ``linear_attention`` (gated DeltaNet)
and ``full_attention``, 48 and 16 of 64 on Qwen3.8-27B at
``full_attention_interval`` 4 -- two consequences matter. Uniform stacks such
as Qwen3-VL report a single block type and neither applies.

* the estimator needs a backward pass through every kind. When ``fla`` and
  ``causal_conv1d`` are absent Transformers falls back to pure-torch DeltaNet
  kernels, which are differentiable; when they are present the Triton kernels
  run instead. Which path is live is therefore an installation detail that
  changes what has to be trusted, so :meth:`self_check` tests the one actually
  in use rather than assuming;
* ``J_l`` is fitted per layer and never pooled across layers, so block-type
  heterogeneity is absorbed by the parameterisation. It does mean the *depth
  profile* of any statistic may step with period 4, because the composition
  ``l+1 .. target`` contains a different number of full-attention blocks
  depending on ``l``. :attr:`block_types` is exposed so downstream analysis can
  group by type instead of reading such a step as a finding.

Project-original (MIT); not part of the vendored Apache-2.0 upstream. See
NOTICE.
"""

from __future__ import annotations

import argparse
from typing import Any, Optional, Sequence

import torch

from jlens.hooks import ActivationRecorder

__all__ = ["QwenTextLensModel"]

#: Families this adapter is known to handle. Anything else loads with a warning
#: rather than a refusal -- the layout probing below is generic, and
#: :meth:`QwenTextLensModel.self_check` is the real gate.
KNOWN_MODEL_TYPES = frozenset(
    {"qwen3_5", "qwen3_5_text", "qwen3_vl", "qwen3_vl_text", "qwen3", "qwen2_5_vl"}
)

#: Where the decoder stack sits, most specific first. The VLM wrappers build
#: their text side with ``AutoModel.from_config``, so the attribute is
#: ``language_model``; the plain-text ``...ForCausalLM`` layout is checked too,
#: since the same adapter should serve a text-only release.
_TEXT_MODEL_PATHS = (
    ("model", "language_model"),
    ("language_model", "model"),
    ("language_model",),
    ("model",),
)


def _resolve(root: Any, path: Sequence[str]) -> Any:
    obj = root
    for name in path:
        obj = getattr(obj, name, None)
        if obj is None:
            return None
    return obj


def _text_model_of(model: Any) -> torch.nn.Module:
    """The decoder stack, wherever this layout keeps it."""
    for path in _TEXT_MODEL_PATHS:
        obj = _resolve(model, path)
        layers = getattr(obj, "layers", None)
        if isinstance(layers, torch.nn.ModuleList) and len(layers):
            return obj
    raise RuntimeError(
        "cannot locate the decoder stack; tried "
        + ", ".join(".".join(p) for p in _TEXT_MODEL_PATHS)
    )


def _lm_head_of(model: Any) -> torch.nn.Module:
    """The unembedding, wherever this layout keeps it."""
    for obj in (
        model,
        getattr(model, "model", None),
        getattr(model, "language_model", None),
        _resolve(model, ("model", "language_model")),
    ):
        head = getattr(obj, "lm_head", None) if obj is not None else None
        if head is not None and hasattr(head, "weight"):
            return head
    getter = getattr(model, "get_output_embeddings", None)
    head = getter() if getter is not None else None
    if head is not None and hasattr(head, "weight"):
        return head
    raise RuntimeError("cannot locate lm_head; residuals cannot be unembedded")


class QwenTextLensModel:
    """A ``LensModel`` view of a Qwen decoder checkpoint, text input only.

    Attributes:
        n_layers: Number of decoder blocks.
        d_model: Residual-stream width.
        layers: The decoder blocks, what :class:`ActivationRecorder` hooks.
        tokenizer: The HuggingFace tokenizer, as the visualisation helpers want.
        block_types: ``block_type`` of each layer, e.g. ``"linear_attention"``.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        add_special_tokens: bool = False,
        check: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.add_special_tokens = add_special_tokens

        self.text_model = _text_model_of(model)
        self.layers = self.text_model.layers
        self.lm_head = _lm_head_of(model)
        self.final_norm = getattr(self.text_model, "norm", None)
        if self.final_norm is None:
            raise RuntimeError("decoder stack has no final norm; cannot unembed")

        self.model_type = str(getattr(model.config, "model_type", "unknown"))
        if self.model_type not in KNOWN_MODEL_TYPES:
            print(
                f"[jlens] model_type {self.model_type!r} is not one this adapter "
                "has been checked against; self_check decides whether it works"
            )

        text_cfg = model.config.get_text_config()
        self.n_layers = int(text_cfg.num_hidden_layers)
        self.d_model = int(text_cfg.hidden_size)
        if len(self.layers) != self.n_layers:
            raise ValueError(
                f"config says {self.n_layers} layers but found {len(self.layers)} blocks"
            )
        # ``layer_types`` is the config's own account and covers both families;
        # the per-block attribute exists on hybrid stacks only. Transformers
        # emits neither for a uniform full-attention stack such as Qwen3-VL,
        # which is what the final fallback names.
        layer_types = getattr(text_cfg, "layer_types", None)
        if layer_types and len(layer_types) == self.n_layers:
            self.block_types = [str(t) for t in layer_types]
        else:
            self.block_types = [
                str(getattr(b, "block_type", "full_attention")) for b in self.layers
            ]

        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

        if check:
            self.self_check()

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        *,
        device: str = "cuda:0",
        device_map: Optional[str] = None,
        dtype: str = "bfloat16",
        add_special_tokens: bool = False,
        check: bool = True,
    ) -> QwenTextLensModel:
        """Load ``model_path`` and wrap it.

        ``device_map="auto"`` shards the weights, which a 27B backbone plus a
        grad-enabled forward needs; a 4B one fits on a single device and is
        faster left there, since sharding serialises the backward across GPUs.
        Attention falls back to the checkpoint's own kernel if ``sdpa`` is
        refused: a hybrid stack may implement only some of its layer types that
        way, and refusing to load would be worse.

        The ``Auto`` class is chosen from the config rather than fixed, since a
        text-only Qwen3 is a ``ForCausalLM`` and the multimodal checkpoints are
        ``ForConditionalGeneration``; the wrong class refuses to load outright.
        """
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
        )

        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        multimodal = getattr(config, "vision_config", None) is not None
        auto_cls = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        load = dict(
            dtype=getattr(torch, dtype),
            trust_remote_code=True,
            device_map=device_map or device,
        )
        try:
            model = auto_cls.from_pretrained(
                model_path, attn_implementation="sdpa", **load
            )
        except (ValueError, RuntimeError) as exc:
            print(f"[jlens] sdpa unavailable ({exc}); using the default kernel")
            model = auto_cls.from_pretrained(model_path, **load)
        return cls(
            model,
            tokenizer,
            add_special_tokens=add_special_tokens,
            check=check,
        )

    def __repr__(self) -> str:
        kinds = {t: self.block_types.count(t) for t in sorted(set(self.block_types))}
        return (
            f"QwenTextLensModel({self.model_type}, n_layers={self.n_layers}, "
            f"d_model={self.d_model}, blocks={kinds})"
        )

    @property
    def input_device(self) -> torch.device:
        return self.text_model.embed_tokens.weight.device

    def layers_of_type(self, block_type: str) -> list[int]:
        """Indices of the layers whose block is ``block_type``.

        The unit to compare within, when a depth profile has to be read on a
        stack whose blocks are not all alike.
        """
        return [i for i, t in enumerate(self.block_types) if t == block_type]

    # ---- the LensModel protocol -----------------------------------------------

    def encode(self, text: str, *, max_length: int = 512) -> torch.Tensor:
        """Tokenize raw ``text`` to ``[1, seq_len]`` on the input device.

        No chat template: a fitting corpus should look like what the model
        reads, not like a turn, and the averaging is supposed to remove
        context-specific structure rather than bake a turn boundary into it.
        Special tokens are off by default for the same reason -- it keeps
        ``seq_len`` equal to the corpus text and the ``skip_first`` window
        interpretable. Pass ``add_special_tokens=True`` at construction to
        restore them.
        """
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            add_special_tokens=self.add_special_tokens,
        )
        return enc["input_ids"].to(self.input_device)

    def forward(self, input_ids: torch.Tensor) -> Any:
        """Run the decoder stack on ``input_ids``; no LM head.

        ``position_ids`` is left unset so the stack derives the M-RoPE tensor
        itself, whether that is 4 rows (Qwen3.5) or 3 (Qwen3-VL). That is
        correct for text, is what makes this adapter short, and is checked
        rather than assumed -- see :meth:`self_check`.
        """
        return self.text_model(input_ids=input_ids, use_cache=False)

    def unembed(self, residual: torch.Tensor) -> torch.Tensor:
        """Map ``[..., d_model]`` residuals to logits: final norm, then head."""
        weight = self.lm_head.weight
        normed = self.final_norm(residual.to(weight.dtype).to(weight.device))
        return self.lm_head(normed)

    def decode(self, token_ids: Sequence[int]) -> list[str]:
        return [self.tokenizer.decode([int(t)]) for t in token_ids]

    # ---- acceptance check ------------------------------------------------------

    def check_readout(self, *, seq_len: int = 32, rtol: float = 0.02) -> float:
        """Require this adapter's readout to reproduce the checkpoint's logits.

        Everything the lens reads is built from two assumptions that the
        ``LensModel`` protocol cannot enforce: that ``self.forward`` drives the
        stack the way the checkpoint itself would -- above all that leaving
        ``position_ids`` unset yields the right M-RoPE, whose row count differs
        between the families this adapter serves -- and that ``final_norm``
        followed by ``lm_head`` is the whole of the unembedding. If either is
        wrong the fit still runs and still produces plausible numbers, so this
        compares against the one reference available: the model's own forward.

        Correlation rather than allclose, because the two paths differ in
        reduction order and run in bf16; a wrong rope or a missing norm moves
        the correlation far more than arithmetic noise does.

        Returns:
            The worst per-position correlation between the two logit vectors.

        Raises:
            RuntimeError: If the readout does not track the model's own logits.
        """
        ids = torch.randint(
            0,
            int(self.text_model.embed_tokens.weight.shape[0]),
            (1, seq_len),
            device=self.input_device,
        )
        with torch.inference_mode():
            reference = self.model(input_ids=ids, use_cache=False).logits[0].float()
            with ActivationRecorder(self.layers, at=[self.n_layers - 1]) as rec:
                self.forward(ids)
                residual = rec.activations[self.n_layers - 1][0]
            ours = self.unembed(residual).float().to(reference.device)

        if ours.shape != reference.shape:
            raise RuntimeError(
                f"readout shape {tuple(ours.shape)} != model logits "
                f"{tuple(reference.shape)}; lm_head or final norm is wrong"
            )
        a = ours - ours.mean(dim=-1, keepdim=True)
        b = reference - reference.mean(dim=-1, keepdim=True)
        corr = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-6)
        worst = float(corr.min())
        if worst < 1.0 - rtol:
            raise RuntimeError(
                f"readout does not match the checkpoint's own logits (worst "
                f"per-position correlation {worst:.4f}). Likely causes: this "
                f"stack needs explicit position_ids (model_type "
                f"{self.model_type!r}), or the unembedding is not "
                "final_norm -> lm_head."
            )
        return worst

    def self_check(self, *, seq_len: int = 48, skip_first: int = 16) -> None:
        """Fail now if the estimator could not run on this stack.

        Four things have to hold, and none of them is guaranteed by the
        protocol being implemented. Each block must hand the recorder a tensor;
        the target residual must carry an autograd graph back to the shallowest
        source; the gradient must be finite through *every* block type, which is
        the part that depends on which DeltaNet kernel is installed; and the
        readout has to agree with the checkpoint's own logits
        (:meth:`check_readout`). A lens silently fitted on 16 of 64 layers, or
        on a stack driven with the wrong positions, would look like a result.

        Costs two short forwards and two backwards, so it is cheap next to a
        fit.

        Raises:
            RuntimeError: If any block type fails to produce a finite gradient,
                or the readout does not track the model's logits.
        """
        if self.n_layers < 2:
            raise RuntimeError(f"need at least 2 layers, found {self.n_layers}")

        first_of_type = {}
        for i, t in enumerate(self.block_types):
            first_of_type.setdefault(t, i)
        target = self.n_layers - 1
        sources = sorted(i for i in first_of_type.values() if i < target)
        if not sources:
            raise RuntimeError("no source layer below the target layer")

        # Bound the probe ids by the embedding matrix, not the tokenizer: Qwen
        # pads the embedding past the tokenizer's vocabulary, so the two differ.
        n_embeddings = int(self.text_model.embed_tokens.weight.shape[0])
        ids = torch.randint(
            0, max(n_embeddings, 1), (1, seq_len), device=self.input_device
        )

        with (
            ActivationRecorder(
                self.layers, at=[*sources, target], start_graph_at=min(sources)
            ) as rec,
            torch.enable_grad(),
        ):
            self.forward(ids)
            captured = {i: rec.activations[i] for i in [*sources, target]}
            not_tensors = [i for i, a in captured.items() if not torch.is_tensor(a)]
            if not_tensors:
                raise RuntimeError(
                    f"blocks {not_tensors} did not hand the recorder a tensor; "
                    "ActivationRecorder's tuple fallback may need revising"
                )
            act_target = captured[target]
            if not act_target.requires_grad:
                raise RuntimeError(
                    f"layer {target} carries no autograd graph; the forward ran "
                    "under inference_mode or the graph root was not reached"
                )

            cotangent = torch.zeros_like(act_target)
            cotangent[:, skip_first : seq_len - 1, 0] = 1.0
            grads = torch.autograd.grad(
                act_target,
                [captured[i] for i in sources],
                grad_outputs=cotangent,
                retain_graph=True,
                allow_unused=True,
            )
            bad = []
            for i, g in zip(sources, grads):
                if g is None or not bool(torch.isfinite(g).all()) or g.norm() == 0:
                    bad.append(f"L{i} ({self.block_types[i]})")
            if bad:
                raise RuntimeError(
                    "no usable gradient through " + ", ".join(bad) + ". A hybrid "
                    "stack reaches DeltaNet blocks through either the fla/Triton "
                    "kernels or a pure-torch fallback; check which is installed."
                )
            # fit() reuses one graph for ceil(d_model / dim_batch) backwards.
            torch.autograd.grad(
                act_target,
                [captured[min(sources)]],
                grad_outputs=cotangent,
                retain_graph=False,
            )
        self.check_readout()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Load a Qwen decoder checkpoint and run the lens acceptance check."
    )
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--device_map", default=None, help='"auto" for 27B+; leave unset for 4B')
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument(
        "--text",
        default=(
            "The Jacobian lens reads a residual stream by transporting it into "
            "the final-layer basis before decoding. The capital of France is"
        ),
    )
    args = ap.parse_args()

    model = QwenTextLensModel.from_pretrained(
        args.model_path,
        device=args.device,
        device_map=args.device_map,
        dtype=args.dtype,
    )
    print(f"[jlens] {model}")
    print(
        "[jlens] self_check passed: autograd reaches every block type, and the "
        f"readout tracks the model's own logits (worst corr {model.check_readout():.5f})"
    )
    for t in sorted(set(model.block_types)):
        idx = model.layers_of_type(t)
        print(f"[jlens]   {t:<17} {len(idx):>3} layers, e.g. {idx[:6]}")

    ids = model.encode(args.text, max_length=128)
    with ActivationRecorder(model.layers, at=[model.n_layers - 1]) as rec, torch.inference_mode():
        model.forward(ids)
        h = rec.activations[model.n_layers - 1][0, -1]
    logits = model.unembed(h.unsqueeze(0).float()).float().squeeze(0)
    top = torch.topk(logits, args.topk).indices.tolist()
    print(f"[jlens] seq_len={ids.shape[1]} top-{args.topk} at the last position: "
          f"{model.decode(top)}")


if __name__ == "__main__":
    main()
