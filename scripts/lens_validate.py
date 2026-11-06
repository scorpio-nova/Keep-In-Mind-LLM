#!/usr/bin/env python3
"""Does a restricted Jacobian lens reproduce the model's own answer ranking?

This is a faithfulness check, not a behavioural one. At a position where the
transcript emitted a relation, the model's final layer has some ranking over
that relation's alternatives. A lens that works should recover that ranking
from an *earlier* residual, and should recover it better the closer the source
layer is to the target. Whether the ranking matches what the model actually
sampled is a separate question and not asked here.

Three things make the naive version of this measurement misleading, and all
three are what this script exists to control.

**Score within the answer family.** The full basis spans several mutually
exclusive answer sets -- LEFT/RIGHT in one dimension, the quadrants in two.
Scoring a one-dimensional position against all of them lets the lens lose by
putting mass on a token that was never a candidate, and inflates every
baseline. Candidates are therefore restricted to the family in play at that
position.

**Compare against the majority class, not against chance.** The answers are
heavily skewed -- LEFT outnumbers RIGHT 15872 to 9065 across the corpus -- so
a readout that always says LEFT already scores the base rate. ``1/|family|`` is
the wrong bar and makes a weak lens look informative.

**Compare against the logit lens.** The real question is whether transporting
the residual through ``J_l`` beats just unembedding it. If ``unembed(h_l)`` does
as well as ``unembed(J_l h_l)``, the fitted transport is not contributing and
the depth profile is a property of the residual stream, not of the lens. This
is the comparison that decides whether the lens is worth using, and it is
reported as a paired bootstrap difference.

**Resample episodes, not positions.** Positions are read many-per-forward: one
pass over a whole episode yields every answer position in it, so a few dozen
episodes give a few hundred positions. Those positions share a context, an
arrangement and a serving backend, so they are not independent draws and the
bootstrap resamples whole episodes instead. The lens is also fitted on episodes
disjoint from the ones it is scored on, which sampling two subsets with
different seeds does not give you.

Usage::

    python scripts/lens_validate.py --lens outputs/lens.pt --device_map auto
    python scripts/lens_validate.py --fit_contexts 100 --device_map auto
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
# Running a script puts *its own* directory on the path, not the repository
# root, so the imports below need the root added before they are reached.
sys.path.insert(0, str(ROOT))

from jlens.basis import single_token_ids, vocab_basis  # noqa: E402
from jlens.fitting import fit  # noqa: E402
from jlens.hooks import ActivationRecorder  # noqa: E402
from jlens.lens import JacobianLens  # noqa: E402
from jlens.qwen3_5 import Qwen35TextLensModel  # noqa: E402
from jlens.score import boot_ci  # noqa: E402
from scripts.provenance_check import (  # noqa: E402
    REASONING_EFFORT,
    answer_positions,
    build_messages,
    episode_dirs,
    stratified_sample,
)

#: Families scored here. ``LOWER``/``HIGHER`` is deliberately excluded: HIGHER
#: is three tokens while LOWER is one, so the contrast would rest on the first
#: piece ``H``, which every H-initial word shares. That is a confound worth
#: avoiding in a check whose purpose is to detect confounds.
SCORED_FAMILIES = (("LEFT", "RIGHT"), ("NW", "NE", "SW", "SE"))
BASIS_WORDS = [w for fam in SCORED_FAMILIES for w in fam]


def collect_positions(
    model: Qwen35TextLensModel,
    lens: JacobianLens,
    episodes: list[Path],
    *,
    probe_layers: list[int],
    row_of: dict[int, int],
    max_tokens: int,
) -> dict[str, list]:
    """Predictions and truth at every scorable answer position.

    Returns column-oriented lists: ``family``, ``truth``, ``episode``, and for
    each probe layer the lens and logit-lens predictions. ``episode`` is what
    the bootstrap resamples over -- positions from one transcript share an
    arrangement and are not independent draws.
    """
    tokenizer = model.tokenizer
    last = model.n_layers - 1
    out: dict[str, list] = defaultdict(list)
    fam_by_word = {w: fam for fam in SCORED_FAMILIES for w in fam}

    for k, ep in enumerate(episodes):
        turns = json.loads((ep / "turns.json").read_text(encoding="utf-8"))
        text = tokenizer.apply_chat_template(
            build_messages(turns),
            add_generation_prompt=False,
            tokenize=False,
            reasoning_effort=REASONING_EFFORT,
        )
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        if len(ids) > max_tokens:
            continue
        answers = [
            (p, v, fam_by_word[v])
            for p, v, _ in answer_positions(text, enc["offset_mapping"])
            if v in fam_by_word
        ]
        if not answers:
            continue

        record_at = sorted({*probe_layers, last})
        with (
            ActivationRecorder(model.layers, at=record_at) as rec,
            torch.inference_mode(),
        ):
            model.forward(torch.tensor([ids], device=model.input_device))
            acts = {i: rec.activations[i][0].detach() for i in record_at}

        # The residual that predicts the token at p is the one at p - 1.
        pos = torch.tensor([p - 1 for p, _, _ in answers])
        residuals = {i: acts[i][pos.to(acts[i].device)].float() for i in record_at}
        final_logits = model.unembed(residuals[last]).float().cpu()
        probe_logits = {
            i: model.unembed(residuals[i]).float().cpu() for i in probe_layers
        }
        transported = {
            i: lens.transport(residuals[i].cpu(), i) for i in probe_layers
        }

        for j, (_, _, fam) in enumerate(answers):
            rows = [row_of[w] for w in fam]
            token_ids = [lens.row_tokens[r] for r in rows]
            out["family"].append("/".join(fam))
            out["episode"].append(ep.name)
            out["truth"].append(int(final_logits[j, token_ids].argmax()))
            for i in probe_layers:
                out[f"jlens@{i}"].append(int(transported[i][j, rows].argmax()))
                out[f"logit@{i}"].append(int(probe_logits[i][j, token_ids].argmax()))
        print(
            f"[val] {k + 1}/{len(episodes)} {ep.name[:44]:<44} "
            f"seq={len(ids):>5} +{len(answers)} positions",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="/mnt/vlm-ks3/FoundationModel/mllm/Qwen3.8-27B")
    ap.add_argument("--data_dir", default=str(ROOT / "data/qwen_qwen3.8-27b"))
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--lens", default=None, help="fitted lens to validate")
    ap.add_argument("--fit_contexts", type=int, default=0, help="fit inline on N contexts")
    ap.add_argument("--fit_max_seq_len", type=int, default=256)
    ap.add_argument("--n_episodes", type=int, default=40)
    ap.add_argument("--max_tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--no_self_check",
        action="store_true",
        help="skip the adapter's autograd acceptance check (it is cheap; a "
        "hybrid stack can silently lose gradients through DeltaNet blocks)",
    )
    ap.add_argument("--out", default=str(ROOT / "outputs/lens_validate.json"))
    args = ap.parse_args()

    if not args.lens and not args.fit_contexts:
        ap.error("pass --lens or --fit_contexts")

    model = Qwen35TextLensModel.from_pretrained(
        args.model_path, device_map=args.device_map, check=not args.no_self_check
    )
    print(f"[val] {model}")
    token_ids = single_token_ids(model.tokenizer, BASIS_WORDS)
    row_of = {w: i for i, w in enumerate(BASIS_WORDS)}

    dirs = episode_dirs(Path(args.data_dir))
    # Draw the evaluation episodes first so the fitting corpus can exclude
    # them. Sampling both from the whole set with different seeds does not
    # separate them -- on the recorded run 12 of 40 evaluation episodes were
    # also in the 120-context fit, and a lens fitted on the transcript it is
    # then scored on is not measuring faithfulness.
    episodes = stratified_sample(dirs, args.n_episodes, args.seed)
    held_out = {d.name for d in episodes}

    if args.lens:
        lens = JacobianLens.load(args.lens)
        if lens.row_tokens != token_ids:
            raise ValueError(
                f"{args.lens} was fitted for different tokens; "
                f"expected {token_ids}, found {lens.row_tokens}"
            )
    else:
        # Fit on the *opening* turn of held-out episodes: the corpus average is
        # supposed to strip context-specific structure, so fitting on the answer
        # template it will read would bake that template into J.
        corpus_dirs = stratified_sample(
            [d for d in dirs if d.name not in held_out],
            args.fit_contexts,
            args.seed + 1000,
        )
        corpus = [
            (json.loads((d / "turns.json").read_text())[0].get("content") or "")[:1500]
            for d in corpus_dirs
        ]
        print(f"[val] fitting on {len(corpus)} contexts")
        lens = fit(
            model,
            corpus,
            source_layers=list(range(model.n_layers - 1)),
            dim_batch=len(token_ids),
            max_seq_len=args.fit_max_seq_len,
            basis=vocab_basis(model, token_ids),
            row_tokens=token_ids,
            checkpoint_path=None,
        )
        out_lens = Path(args.out).with_suffix(".lens.pt")
        out_lens.parent.mkdir(parents=True, exist_ok=True)
        lens.save(str(out_lens), dtype=torch.float32)
        print(f"[val] fitted -> {out_lens}")
    print(f"[val] {lens}")

    probe_layers = sorted(
        {l for l in (0, 8, 16, 24, 32, 40, 48, 56, 60, 62) if l in lens.source_layers}
    )
    cols = collect_positions(
        model,
        lens,
        episodes,
        probe_layers=probe_layers,
        row_of=row_of,
        max_tokens=args.max_tokens,
    )
    n = len(cols["truth"])
    if not n:
        raise SystemExit("no scorable positions found")

    truth = torch.tensor(cols["truth"])
    families = cols["family"]
    episode_of = cols["episode"]

    # Majority class per family, which is the baseline a skewed answer set
    # hands you for free.
    by_fam: dict[str, Counter] = defaultdict(Counter)
    for fam, t in zip(families, cols["truth"], strict=True):
        by_fam[fam][t] += 1
    majority = torch.tensor(
        [by_fam[fam].most_common(1)[0][0] for fam in families]
    )
    maj_acc = (majority == truth).float()

    print(
        f"\n=== {n} positions over {len(set(families))} families, "
        f"{len(set(episode_of))} episodes ==="
    )
    for fam, counter in sorted(by_fam.items()):
        total = sum(counter.values())
        share = counter.most_common(1)[0][1] / total
        print(
            f"  {fam:<14} n={total:<5} majority class covers {share:.3f} "
            f"(chance {1 / len(fam.split('/')):.3f})"
        )
    print(f"  majority-class baseline overall: {maj_acc.mean():.3f}")

    print(
        f"\n{'layer':>7} {'jlens':>7} {'logit':>7} {'major':>7} | "
        f"{'jlens - logit (95% CI)':>28} | {'jlens - majority':>22}"
    )
    rows = []
    for i in probe_layers:
        j_acc = (torch.tensor(cols[f"jlens@{i}"]) == truth).float()
        l_acc = (torch.tensor(cols[f"logit@{i}"]) == truth).float()
        d_jl, lo_jl, hi_jl = boot_ci(j_acc, l_acc, groups=episode_of)
        d_jm, lo_jm, hi_jm = boot_ci(j_acc, maj_acc, groups=episode_of)
        star = "*" if lo_jl > 0 else (" " if hi_jl > 0 else "-")
        print(
            f"  L{i:>4} {j_acc.mean():>7.3f} {l_acc.mean():>7.3f} "
            f"{maj_acc.mean():>7.3f} | {d_jl:>+8.3f} [{lo_jl:>+.3f},{hi_jl:>+.3f}] {star} "
            f"| {d_jm:>+8.3f} [{lo_jm:>+.3f},{hi_jm:>+.3f}]"
        )
        rows.append(
            {
                "layer": i,
                "jlens": j_acc.mean().item(),
                "logit_lens": l_acc.mean().item(),
                "majority": maj_acc.mean().item(),
                "jlens_minus_logit": [d_jl, lo_jl, hi_jl],
                "jlens_minus_majority": [d_jm, lo_jm, hi_jm],
            }
        )
    print("\n  * = jlens beats the logit lens with the 95% CI clear of zero")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "n_positions": n,
                "n_episodes": len(set(episode_of)),
                "n_prompts_fitted": lens.n_prompts,
                "ci": "episode-clustered bootstrap",
                "families": {k: dict(v) for k, v in by_fam.items()},
                "by_layer": rows,
            },
            indent=2,
        )
    )
    print(f"[val] -> {out}")


if __name__ == "__main__":
    main()
