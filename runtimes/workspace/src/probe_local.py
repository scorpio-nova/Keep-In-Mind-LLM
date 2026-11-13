"""
Local model probing for J-space analysis.

Two modes:
  A) sequence_logprob: compute P(continuation | context) for competing arrangements
  B) logit_lens: extract per-layer token probabilities at specified positions

Designed for Qwen3.8-27B on local GPU (BF16, single H20).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

# Relational tokens to watch in logit lens
POSITIVE_TOKENS_1D = [
    "left", "right", "Left", "Right", "LEFT", "RIGHT",
    "first", "last", "First", "Last",
    "before", "after", "Before", "After",
    "leftmost", "rightmost",
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12",
]

POSITIVE_TOKENS_MARKET = POSITIVE_TOKENS_1D + [
    "cheap", "expensive", "Cheap", "Expensive",
    "lower", "higher", "Lower", "Higher", "LOWER", "HIGHER",
    "price", "Price", "cost", "Cost",
]

# High-frequency function words to suppress
NEGATIVE_TOKENS_STATIC = {
    "the", "a", "an", "is", "of", "to", "and", "in", "that", "it",
    "for", "on", "are", "was", "with", "as", "at", "be", "this",
    "have", "from", "or", "had", "by", "not", "but", "what", "all",
    "were", "we", "when", "your", "can", "said", "there", "each",
    "which", "do", "how", "their", "if", "will", "up", "other",
    "\n", "\n\n", " ", "  ",
}


@dataclass
class ProbeResult:
    episode_id: str
    mode: str  # "logprob" or "logit_lens"
    data: dict[str, Any] = field(default_factory=dict)


class LocalProber:
    def __init__(self, model_path: str, device: str = "cuda:0"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True,
        )
        self.model.eval()
        self.n_layers = self.model.config.num_hidden_layers

    @torch.no_grad()
    def sequence_logprob(self, context: str, continuation: str) -> float:
        """Compute log P(continuation | context) token-by-token."""
        ctx_ids = self.tokenizer.encode(context, return_tensors="pt").to(self.device)
        cont_ids = self.tokenizer.encode(continuation, add_special_tokens=False)
        full_ids = torch.cat(
            [ctx_ids, torch.tensor([cont_ids], device=self.device)], dim=1
        )

        outputs = self.model(full_ids)
        logits = outputs.logits  # [1, seq_len, vocab_size]

        ctx_len = ctx_ids.shape[1]
        log_probs = F.log_softmax(logits[0, ctx_len - 1 : -1, :], dim=-1)

        total = 0.0
        for i, token_id in enumerate(cont_ids):
            total += log_probs[i, token_id].item()
        return total

    @torch.no_grad()
    def sequence_logprobs_batch(
        self, context: str, continuations: list[str]
    ) -> list[float]:
        """Compute log P(continuation | context) for multiple continuations sharing
        the same context prefix. More efficient than calling sequence_logprob N times."""
        ctx_ids = self.tokenizer.encode(context, return_tensors="pt").to(self.device)

        # Forward pass on context, get KV cache + logits for last context position
        ctx_out = self.model(ctx_ids, use_cache=True)
        past = ctx_out.past_key_values
        last_logits = ctx_out.logits[0, -1, :]  # logits predicting first continuation token

        results = []
        for cont_text in continuations:
            cont_ids = self.tokenizer.encode(cont_text, add_special_tokens=False)

            # Score first continuation token using last context logits
            log_probs_first = F.log_softmax(last_logits, dim=-1)
            total = log_probs_first[cont_ids[0]].item()

            # Score remaining tokens using KV cache
            if len(cont_ids) > 1:
                cont_tensor = torch.tensor([cont_ids[:-1]], device=self.device)
                outputs = self.model(
                    cont_tensor, past_key_values=past, use_cache=False
                )
                logits = outputs.logits[0]  # [cont_len-1, vocab_size]
                log_probs = F.log_softmax(logits, dim=-1)
                for i, token_id in enumerate(cont_ids[1:]):
                    total += log_probs[i, token_id].item()

            results.append(total)
        return results

    @torch.no_grad()
    def logit_lens(
        self,
        text: str,
        target_positions: list[int] | None = None,
        top_k: int = 20,
        positive_tokens: list[str] | None = None,
    ) -> dict[str, Any]:
        """Apply logit lens at each layer, returning top-K tokens at target positions.

        Args:
            text: full input text
            target_positions: token positions to probe (None = last position)
            top_k: number of top tokens per layer per position
            positive_tokens: if provided, also report probabilities of these tokens

        Returns:
            dict with 'layers' key containing per-layer, per-position readouts
        """
        input_ids = self.tokenizer.encode(text, return_tensors="pt").to(self.device)
        seq_len = input_ids.shape[1]

        if target_positions is None:
            target_positions = [seq_len - 1]

        # Collect hidden states from all layers
        outputs = self.model(
            input_ids, output_hidden_states=True, use_cache=False
        )
        hidden_states = outputs.hidden_states  # tuple of (n_layers+1) tensors

        # Get the model's final layernorm and lm_head
        ln_f = self.model.model.norm
        lm_head = self.model.lm_head

        # Build positive token ids if provided
        pos_token_ids = {}
        if positive_tokens:
            for tok in positive_tokens:
                ids = self.tokenizer.encode(tok, add_special_tokens=False)
                if len(ids) == 1:
                    pos_token_ids[tok] = ids[0]

        # Context token ids for filtering
        context_token_set = set(input_ids[0].tolist())

        result_layers = []
        # Skip layer 0 (embedding), probe layers 1..n_layers
        for layer_idx in range(1, len(hidden_states)):
            h = hidden_states[layer_idx][0]  # [seq_len, hidden_dim]
            # Apply final layernorm then project to vocab
            normed = ln_f(h)
            logits = lm_head(normed)  # [seq_len, vocab_size]

            layer_data = {"layer": layer_idx}
            positions_data = []

            for pos in target_positions:
                if pos >= seq_len:
                    continue
                probs = F.softmax(logits[pos], dim=-1)

                # Top-K (filtered)
                top_vals, top_ids = torch.topk(probs, top_k * 3)
                filtered_top = []
                for val, tid in zip(top_vals.tolist(), top_ids.tolist()):
                    token_str = self.tokenizer.decode([tid])
                    if token_str.strip().lower() in NEGATIVE_TOKENS_STATIC:
                        continue
                    filtered_top.append({
                        "token": token_str,
                        "prob": round(val, 6),
                        "in_context": tid in context_token_set,
                    })
                    if len(filtered_top) >= top_k:
                        break

                # Positive token probabilities
                pos_probs = {}
                for tok, tid in pos_token_ids.items():
                    pos_probs[tok] = round(probs[tid].item(), 6)

                positions_data.append({
                    "position": pos,
                    "top_k": filtered_top,
                    "positive_token_probs": pos_probs,
                })

            layer_data["positions"] = positions_data
            result_layers.append(layer_data)

        return {"n_layers": self.n_layers, "layers": result_layers}

    @torch.no_grad()
    def probe_relational_pairs(
        self,
        context: str,
        objects: list[str],
        ground_truth_order: list[str],
        scenario: str = "abstract",
    ) -> dict[str, Any]:
        """For each pair of objects, compute P("A is left of B") vs P("A is right of B")
        given the context. Returns accuracy of logprob alignment with ground truth.

        Uses KV-cache sharing: one context forward pass, then score all continuations."""
        # Build all continuation pairs
        pairs_info = []
        continuations_left = []
        continuations_right = []

        for i, obj_a in enumerate(ground_truth_order):
            for j, obj_b in enumerate(ground_truth_order):
                if i == j:
                    continue
                true_relation = "left" if i < j else "right"
                seq_left = f" {obj_a} is to the left of {obj_b}."
                seq_right = f" {obj_a} is to the right of {obj_b}."
                pairs_info.append((obj_a, obj_b, true_relation))
                continuations_left.append(seq_left)
                continuations_right.append(seq_right)

        # Batch compute logprobs
        lps_left = self.sequence_logprobs_batch(context, continuations_left)
        lps_right = self.sequence_logprobs_batch(context, continuations_right)

        results = []
        correct = 0
        for idx, (obj_a, obj_b, true_relation) in enumerate(pairs_info):
            lp_left = lps_left[idx]
            lp_right = lps_right[idx]
            predicted = "left" if lp_left > lp_right else "right"
            is_correct = predicted == true_relation

            if is_correct:
                correct += 1
            results.append({
                "obj_a": obj_a,
                "obj_b": obj_b,
                "true_relation": true_relation,
                "logprob_left": round(lp_left, 4),
                "logprob_right": round(lp_right, 4),
                "predicted": predicted,
                "correct": is_correct,
            })

        total = len(results)
        return {
            "accuracy": correct / total if total > 0 else 0.0,
            "correct": correct,
            "total": total,
            "pairs": results,
        }
