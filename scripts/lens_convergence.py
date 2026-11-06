#!/usr/bin/env python3
"""Has the averaged Jacobian converged, and is it corpus-independent?

``fit`` returns a running mean over prompts. Whether that mean has settled is
an empirical question, and it is the one that decides whether a fitted lens can
be trusted at all -- an unconverged ``J_bar`` is a sample of one corpus draw
dressed up as a property of the model. Two things are asked here.

**Convergence.** Per-prompt Jacobians are saved individually, so any subsample
average can be formed offline without touching the GPU again. Split-half
agreement is the primary measure: fit two disjoint halves of the same corpus and
compare. If independent halves disagree, no amount of interpretation of the full
fit is safe. A subsample curve then shows how many prompts the agreement needed.

**Genericity.** The method's claim is that ``J_bar`` describes the *model*, not
the corpus. That is an empirical claim, not a theorem, and it is testable by
fitting two corpora that share nothing -- here the task's own setup text and
WikiText -- and comparing the results. If they disagree, corpus choice is a free
parameter that any finding rests on, and "average over a corpus to remove
context-specific structure" has not done its job.

Both are reported two ways: geometrically, as agreement between the matrices,
and operationally, as whether the *decision* changes on held-out residuals. The
second is what matters -- ``J_bar`` can be numerically unsettled while the token
ranking it induces is stable, and the ranking is all a readout uses.

Usage::

    python scripts/lens_convergence.py --corpus prism    --n_prompts 160
    python scripts/lens_convergence.py --corpus wikitext --n_prompts 160
    python scripts/lens_convergence.py --analyze outputs/conv_prism.pt outputs/conv_wikitext.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
# Running a script puts *its own* directory on the path, not the repository
# root, which the deferred ``jlens`` and ``scripts`` imports below need.
sys.path.insert(0, str(ROOT))

PROBE_LAYERS = [8, 16, 24, 32, 40, 48, 56, 60, 62]


def build_corpus(kind: str, n_prompts: int, data_dir: Path, seed: int) -> list[str]:
    """Prompts to average over.

    ``prism`` is the task's own opening turn -- the corpus the earlier fit used,
    and deliberately included here because the question is whether *that* fit
    was trustworthy. It is task text: it names the object labels and states the
    framing, though it contains no LEFT/RIGHT answer.

    ``wikitext`` shares nothing with the task and is the control for genericity.
    """
    if kind == "wikitext":
        from jlens.examples import load_wikitext_prompts

        return load_wikitext_prompts(n_prompts)
    if kind == "prism":
        from scripts.provenance_check import episode_dirs, stratified_sample

        dirs = stratified_sample(episode_dirs(data_dir), n_prompts, seed)
        return [
            (json.loads((d / "turns.json").read_text())[0].get("content") or "")[:1500]
            for d in dirs
        ]
    raise ValueError(f"unknown corpus {kind!r}")


def collect(args) -> None:
    """Per-prompt Jacobians plus held-out eval residuals, saved for offline use."""
    from jlens.basis import single_token_ids, vocab_basis
    from jlens.fitting import jacobian_for_prompt
    from jlens.hooks import ActivationRecorder
    from jlens.qwen3_5 import Qwen35TextLensModel
    from scripts.lens_validate import BASIS_WORDS, SCORED_FAMILIES
    from scripts.provenance_check import (
        REASONING_EFFORT,
        answer_positions,
        build_messages,
        episode_dirs,
        stratified_sample,
    )

    model = Qwen35TextLensModel.from_pretrained(
        args.model_path, device_map=args.device_map, check=not args.no_self_check
    )
    print(f"[conv] {model}")
    token_ids = single_token_ids(model.tokenizer, BASIS_WORDS)
    basis = vocab_basis(model, token_ids)
    source_layers = list(range(model.n_layers - 1))

    prompts = build_corpus(args.corpus, args.n_prompts, Path(args.data_dir), args.seed)
    print(f"[conv] corpus={args.corpus} n={len(prompts)}")

    per_prompt, kept = [], []
    for i, prompt in enumerate(prompts):
        try:
            J, seq_len, _ = jacobian_for_prompt(
                model,
                prompt,
                source_layers,
                dim_batch=len(token_ids),
                max_seq_len=args.max_seq_len,
                basis=basis,
            )
        except ValueError as exc:
            print(f"[conv]   skip {i}: {exc}")
            continue
        per_prompt.append(torch.stack([J[l] for l in source_layers]).to(torch.float16))
        kept.append(i)
        if (i + 1) % 20 == 0 or i == 0:
            print(f"[conv]   {i + 1}/{len(prompts)} seq_len={seq_len}", flush=True)
    stacked = torch.stack(per_prompt)  # [n, n_layers, n_rows, d_model]
    print(f"[conv] per-prompt J: {tuple(stacked.shape)} ({stacked.numel() * 2 / 1e9:.2f} GB)")

    # Held-out positions to measure whether the *decision* moves. Corpus-
    # independent, so both runs collect the same thing and either can be used.
    fam_by_word = {w: fam for fam in SCORED_FAMILIES for w in fam}
    row_of = {w: i for i, w in enumerate(BASIS_WORDS)}
    episodes = stratified_sample(
        episode_dirs(Path(args.data_dir)), args.n_eval_episodes, args.seed + 7
    )
    residuals, truths, fams = [], [], []
    last = model.n_layers - 1
    for ep in episodes:
        turns = json.loads((ep / "turns.json").read_text(encoding="utf-8"))
        text = model.tokenizer.apply_chat_template(
            build_messages(turns),
            add_generation_prompt=False,
            tokenize=False,
            reasoning_effort=REASONING_EFFORT,
        )
        enc = model.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        answers = [
            (p, v, fam_by_word[v])
            for p, v, _ in answer_positions(text, enc["offset_mapping"])
            if v in fam_by_word
        ]
        if not answers or len(ids) > args.max_tokens:
            continue
        with (
            ActivationRecorder(model.layers, at=[*PROBE_LAYERS, last]) as rec,
            torch.inference_mode(),
        ):
            model.forward(torch.tensor([ids], device=model.input_device))
            acts = {i: rec.activations[i][0].detach() for i in [*PROBE_LAYERS, last]}
        pos = torch.tensor([p - 1 for p, _, _ in answers])
        final = model.unembed(acts[last][pos.to(acts[last].device)].float()).float().cpu()
        residuals.append(
            torch.stack(
                [acts[l][pos.to(acts[l].device)].float().cpu() for l in PROBE_LAYERS],
                dim=1,
            ).to(torch.float16)
        )
        for j, (_, _, fam) in enumerate(answers):
            rows = [row_of[w] for w in fam]
            truths.append(int(final[j, [token_ids[r] for r in rows]].argmax()))
            fams.append("/".join(fam))
    residual_tensor = torch.cat(residuals)  # [n_pos, n_probe, d_model]
    print(f"[conv] eval residuals: {tuple(residual_tensor.shape)}")

    out = Path(args.out or ROOT / f"outputs/conv_{args.corpus}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "corpus": args.corpus,
            "J": stacked,
            "kept": kept,
            "source_layers": source_layers,
            "row_tokens": token_ids,
            "basis_words": BASIS_WORDS,
            "probe_layers": PROBE_LAYERS,
            "residuals": residual_tensor,
            "truth": truths,
            "family": fams,
        },
        out,
    )
    print(f"[conv] -> {out}")


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine between two matrices, flattened."""
    return float(
        torch.dot(a.flatten(), b.flatten())
        / (a.norm() * b.norm()).clamp_min(torch.finfo(torch.float32).tiny)
    )


def _decisions(J: torch.Tensor, blob: dict, row_of: dict) -> torch.Tensor:
    """Predicted label per eval position, per probe layer, under ``J``.

    ``J`` is ``[n_layers, n_rows, d_model]``; returns ``[n_probe, n_pos]``.
    """
    probe_idx = [blob["source_layers"].index(l) for l in blob["probe_layers"]]
    residuals = blob["residuals"].float()
    fams = blob["family"]
    out = []
    for pi, li in enumerate(probe_idx):
        readout = residuals[:, pi, :] @ J[li].float().T  # [n_pos, n_rows]
        preds = []
        for j, fam in enumerate(fams):
            rows = [row_of[w] for w in fam.split("/")]
            preds.append(int(readout[j, rows].argmax()))
        out.append(torch.tensor(preds))
    return torch.stack(out)


def analyze(paths: list[str], n_splits: int, seed: int) -> None:
    blobs = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    ref = blobs[0]
    row_of = {w: i for i, w in enumerate(ref["basis_words"])}
    truth = torch.tensor(ref["truth"])
    gen = torch.Generator().manual_seed(seed)

    for blob in blobs:
        J = blob["J"].float()
        n = J.shape[0]
        full = J.mean(0)
        print(f"\n=== {blob['corpus']}: {n} prompts ===")

        norms = J.flatten(1).norm(dim=1)
        print(
            f"  per-prompt ||J||: median {norms.median():.1f}  "
            f"max/median {norms.max() / norms.median():.2f}  "
            f"top prompt is {100 * norms.max() / norms.sum():.1f}% of the sum"
        )

        # Split-half: the primary convergence measure.
        half_cos, half_dec = [], []
        for _ in range(n_splits):
            perm = torch.randperm(n, generator=gen)
            a, b = J[perm[: n // 2]].mean(0), J[perm[n // 2 :]].mean(0)
            half_cos.append(
                torch.tensor([_cos(a[i], b[i]) for i in range(a.shape[0])])
            )
            da, db = (
                _decisions(a, ref, row_of),
                _decisions(b, ref, row_of),
            )
            half_dec.append((da == db).float().mean(1))
        half_cos_t = torch.stack(half_cos)
        half_dec_t = torch.stack(half_dec)

        print(f"  split-half cosine of J_bar, by depth ({n_splits} splits):")
        for l in (0, 8, 16, 32, 48, 56, 60, 62):
            i = blob["source_layers"].index(l)
            v = half_cos_t[:, i]
            print(f"    L{l:>2}  {v.mean():.4f} +- {v.std():.4f}")
        print("  split-half decision agreement on held-out positions:")
        for pi, l in enumerate(blob["probe_layers"]):
            v = half_dec_t[:, pi]
            print(f"    L{l:>2}  {v.mean():.3f} +- {v.std():.3f}")

        # How many prompts did that agreement need?
        print(f"  cosine to the {n}-prompt mean, by subsample size (mean over layers):")
        for m in (5, 10, 20, 40, 80, n // 2):
            if m >= n:
                continue
            reps = []
            for _ in range(n_splits):
                idx = torch.randperm(n, generator=gen)[:m]
                sub = J[idx].mean(0)
                reps.append(
                    torch.tensor(
                        [_cos(sub[i], full[i]) for i in range(full.shape[0])]
                    ).mean()
                )
            r = torch.stack(reps)
            print(f"    n={m:<4} {r.mean():.4f} +- {r.std():.4f}")

        acc = (_decisions(full, ref, row_of) == truth).float().mean(1)
        print("  accuracy of the full fit on held-out positions:")
        print(
            "    "
            + "  ".join(
                f"L{l}={a:.3f}" for l, a in zip(blob["probe_layers"], acc.tolist())
            )
        )

    if len(blobs) > 1:
        print("\n=== genericity: do different corpora give the same operator? ===")
        a, b = blobs[0]["J"].float().mean(0), blobs[1]["J"].float().mean(0)
        print(f"  {blobs[0]['corpus']} vs {blobs[1]['corpus']}")
        for l in (0, 8, 16, 32, 48, 56, 60, 62):
            i = ref["source_layers"].index(l)
            print(f"    L{l:>2}  cosine {_cos(a[i], b[i]):.4f}")
        da, db = _decisions(a, ref, row_of), _decisions(b, ref, row_of)
        print("  decision agreement between the two fits, and accuracy of each:")
        for pi, l in enumerate(ref["probe_layers"]):
            agree = (da[pi] == db[pi]).float().mean()
            acc_a = (da[pi] == truth).float().mean()
            acc_b = (db[pi] == truth).float().mean()
            print(
                f"    L{l:>2}  agree {agree:.3f}   "
                f"{blobs[0]['corpus']}={acc_a:.3f}  {blobs[1]['corpus']}={acc_b:.3f}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="/mnt/vlm-ks3/FoundationModel/mllm/Qwen3.8-27B")
    ap.add_argument("--data_dir", default=str(ROOT / "data/qwen_qwen3.8-27b"))
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--corpus", choices=["prism", "wikitext"], default=None)
    ap.add_argument("--n_prompts", type=int, default=160)
    ap.add_argument("--max_seq_len", type=int, default=256)
    ap.add_argument("--n_eval_episodes", type=int, default=40)
    ap.add_argument("--max_tokens", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--no_self_check",
        action="store_true",
        help="skip the adapter's autograd acceptance check (it is cheap; a "
        "hybrid stack can silently lose gradients through DeltaNet blocks)",
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("--analyze", nargs="+", default=None)
    ap.add_argument("--n_splits", type=int, default=24)
    args = ap.parse_args()

    if args.analyze:
        analyze(args.analyze, args.n_splits, args.seed)
    elif args.corpus:
        collect(args)
    else:
        ap.error("pass --corpus to collect or --analyze to report")


if __name__ == "__main__":
    main()
