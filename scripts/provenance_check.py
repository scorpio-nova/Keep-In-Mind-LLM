#!/usr/bin/env python3
"""Do the recorded transcripts belong to the local checkpoint?

The episodes in ``data/`` were generated through OpenRouter against
``qwen/qwen3.8-27b`` at temperature 0.6. Any representational work reads
residuals from the *local* ``Qwen3.8-27B`` weights. Relating the two is a
cross-system inference, and it is worth settling before it is load-bearing:
if the local model does not assign the recorded answers high probability, then
every claim of the form "the representation at READY predicts the answer" is
about a different model than the one that answered.

Two checks, cheapest first.

**Tokenisation fingerprint.** Each assistant turn records the
``input_tokens`` the provider billed. Re-rendering the same conversation with
the local tokenizer and chat template should reproduce it. It does, up to a
constant 25-token prefix, *provided* past reasoning traces are preserved in
context (``reasoning_content``) and ``reasoning_effort`` is the template's
``xhigh`` default. Dropping the traces makes the error grow with depth
(-25 to -1413 over five turns), which is how we know they were fed back. The
residual 25 tokens are a fixed provider preamble; being constant, they do not
change how any of the content tokenizes.

**Teacher-forced answer probability.** At every position where the transcript
emitted a relation, read the local model's distribution over that relation's
alternatives. Causal attention means each distribution is conditioned on the
true prefix, so one forward pass scores every answer in the episode.

Scoring the transcript as recorded turns out to be *degenerate*: it returns
agreement 1.000 and probability 1.000 on every episode. The reason is that the
provider preserved reasoning in context, and the reasoning derives the answers
before the JSON restates them, so the scored position only asks whether the
model can copy its own conclusion. That is uninformative about which weights
produced it.

``--ablate_reasoning`` therefore scores each answer twice: once with the turn's
recorded reasoning in context, and once with that turn's reasoning replaced by
an empty think block, past turns untouched. The second is the informative
condition, and it is also the experiment's own question -- if the arrangement
survives only in the reasoning text, stripping it should collapse the answer
towards chance.

Usage::

    python scripts/provenance_check.py --model_path <ckpt> --device_map auto
    python scripts/provenance_check.py --model_path <ckpt> --n_episodes 24
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
# Running a script puts *its own* directory on the path, not the repository
# root, which the deferred ``jlens`` imports in ``main`` need.
sys.path.insert(0, str(ROOT))

#: A relation inside an assistant turn's JSON. Matching the JSON rather than
#: the bare word keeps the same words in the question text and in the reasoning
#: traces out of the sample. It is not sufficient on its own: the model also
#: drafts the JSON inside its reasoning, so :func:`reasoning_spans` is used to
#: drop those matches.
ANSWER_RE = re.compile(r'"relation"\s*:\s*"([A-Z]{1,8})"')

#: Either half of a reasoning delimiter, in one pass so the two stay ordered.
THINK_TAG_RE = re.compile(r"</?think>")

#: The mutually exclusive answer sets the task uses. ``abstract/1d`` asks
#: LEFT/RIGHT, ``abstract/2d`` a quadrant, and ``market/1d`` asks both a
#: position and a price relation, so the family has to be picked per answer
#: rather than per episode. Scoring only ever contrasts within a family.
FAMILIES = (("LEFT", "RIGHT"), ("LOWER", "HIGHER"), ("NW", "NE", "SW", "SE"))

#: Reproduces the provider's accounting up to a constant offset; see docstring.
REASONING_EFFORT = "xhigh"


def family_of(value: str) -> tuple[str, ...] | None:
    for fam in FAMILIES:
        if value in fam:
            return fam
    return None


def episode_dirs(data_dir: Path) -> list[Path]:
    return sorted(p for p in data_dir.iterdir() if (p / "turns.json").exists())


def stratified_sample(dirs: list[Path], n: int, seed: int = 0) -> list[Path]:
    """Spread the sample over the condition grid rather than over episode ids.

    Episode directories are named ``<model>_<scenario/dim>_<n>_<lang>_
    <initial_condition>_<query_order>_r<rep>_<hash>``, and the grid is what the
    experiment varies, so a contiguous slice would be one cell of it.
    """
    buckets: dict[str, list[Path]] = defaultdict(list)
    for p in dirs:
        key = re.sub(r"_r\d+_[0-9a-f]+$", "", p.name)
        buckets[key].append(p)
    keys = sorted(buckets)
    rng = random.Random(seed)
    rng.shuffle(keys)
    picked: list[Path] = []
    while len(picked) < n and keys:
        for k in list(keys):
            if buckets[k]:
                picked.append(buckets[k].pop())
            else:
                keys.remove(k)
            if len(picked) >= n:
                break
    return picked


def build_messages(turns: list[dict], upto: int | None = None) -> list[dict]:
    """Conversation as the model saw it, with past reasoning preserved."""
    out: list[dict] = []
    for t in turns[: upto if upto is not None else len(turns)]:
        if t["role"] == "assistant":
            msg = {"role": "assistant", "content": t.get("content") or ""}
            if t.get("thinking"):
                msg["reasoning_content"] = t["thinking"]
            out.append(msg)
        else:
            out.append({"role": "user", "content": t.get("content") or ""})
    return out


def token_fingerprint(turns: list[dict], tokenizer) -> list[tuple[int, int]]:
    """``(recorded, local)`` input-token counts for each assistant turn."""
    pairs = []
    for i, t in enumerate(turns):
        billed = (t.get("token_usage") or {}).get("input_tokens")
        if t["role"] != "assistant" or billed is None:
            continue
        text = tokenizer.apply_chat_template(
            build_messages(turns, i),
            add_generation_prompt=True,
            tokenize=False,
            reasoning_effort=REASONING_EFFORT,
        )
        n = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        pairs.append((int(billed), n))
    return pairs


def reasoning_spans(text: str) -> list[tuple[int, int]]:
    """Character ranges of ``text`` that lie inside a reasoning block.

    Two shapes have to be handled, because the two callers build ``text``
    differently. A rendered transcript carries matched ``<think>``/``</think>``
    pairs. A completion scored by :func:`score_completion` instead *begins*
    inside a block, since the prompt it continues ends with the opening tag, so
    a leading unmatched ``</think>`` closes a span that started at index 0. An
    unclosed block runs to the end of the string.
    """
    spans: list[tuple[int, int]] = []
    open_at: int | None = None
    for m in THINK_TAG_RE.finditer(text):
        if m.group() == "<think>":
            open_at = m.end()
        else:
            spans.append((0 if open_at is None else open_at, m.start()))
            open_at = None
    if open_at is not None:
        spans.append((open_at, len(text)))
    return spans


def answer_positions(text: str, offsets):
    """``(token_index, value, family)`` for each recorded answer.

    Located by character offset from the rendered string, so a JSON answer is
    never confused with the same word in the prompt or the reasoning. Only the
    *first* token of the value is scored: ``HIGHER`` is three tokens
    (``H``/``IG``/``HER``) while its alternative ``LOWER`` is one, so a
    whole-word contrast is not available at a single position. First tokens are
    distinct within every family, which is what makes the contrast well defined.

    Matches inside a reasoning block are dropped. The model drafts the same
    JSON while thinking, and on the validation sample that added 24 spurious
    positions to 850 real ones -- positions where the "answer" is a line of
    reasoning rather than the answer the turn committed to.
    """
    spans = reasoning_spans(text)
    starts = {a: k for k, (a, b) in enumerate(offsets) if b > a}
    out = []
    for m in ANSWER_RE.finditer(text):
        fam = family_of(m.group(1))
        k = starts.get(m.start(1))
        if fam is None or k is None:
            continue
        if any(lo <= m.start(1) < hi for lo, hi in spans):
            continue
        out.append((k, m.group(1), fam))
    return out


def score_completion(
    prompt: str,
    completion: str,
    *,
    tokenizer,
    text_model,
    lm_head,
    first_id: dict[str, int],
    device,
    max_tokens: int,
) -> list[tuple[float, float]]:
    """``(agreement, p_recorded)`` for each answer inside ``completion``.

    The prompt is fixed and the completion is teacher-forced, which is the same
    conditioning the model had when generating, so the distribution read just
    before an answer token is the one that produced it.
    """
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    enc = tokenizer(completion, add_special_tokens=False, return_offsets_mapping=True)
    answers = answer_positions(completion, enc["offset_mapping"])
    ids = p_ids + enc["input_ids"]
    if not answers or len(ids) > max_tokens:
        return []
    pos = torch.tensor([len(p_ids) + k for k, _, _ in answers])

    with torch.inference_mode():
        hidden = text_model(
            input_ids=torch.tensor([ids], device=device), use_cache=False
        ).last_hidden_state[0]
        # Unembed only the scored positions. Full logits would be seq_len x
        # vocab, several GB on the longest episodes, with all but ~45 rows
        # discarded.
        h = hidden[pos.to(hidden.device) - 1]
        lp = lm_head(h.to(lm_head.weight.dtype)).float().log_softmax(-1).cpu()

    out = []
    for row_i, (_, value, fam) in enumerate(answers):
        # Renormalise within the family: most of the absolute mass sits on JSON
        # syntax, and the question is which option the model preferred.
        opts = torch.tensor([lp[row_i, first_id[v]] for v in fam]).log_softmax(-1)
        j = fam.index(value)
        out.append((float(int(opts.argmax()) == j), float(opts[j].exp())))
    return out


def providers_of(turns: list[dict]) -> list[str]:
    """Serving backends that produced this episode, in turn order.

    Recorded per assistant turn because OpenRouter routes each call
    independently: an episode is generally *not* one deployment.
    """
    out = []
    for t in turns:
        rp = t.get("raw_payload") or {}
        if isinstance(rp, dict) and rp.get("provider"):
            out.append(str(rp["provider"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="/mnt/vlm-ks3/FoundationModel/mllm/Qwen3.8-27B")
    ap.add_argument("--data_dir", default=str(ROOT / "data/qwen_qwen3.8-27b"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--device_map", default=None, help='"auto" for 27B')
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--n_episodes", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_tokens", type=int, default=8192, help="skip longer episodes")
    ap.add_argument("--tokenizer_only", action="store_true", help="fingerprint only, no GPU")
    ap.add_argument(
        "--single_provider_only",
        action="store_true",
        help="only episodes served end-to-end by one backend",
    )
    ap.add_argument(
        "--ablate_reasoning",
        action="store_true",
        help="also score every turn with its own reasoning removed",
    )
    ap.add_argument("--out", default=str(ROOT / "outputs/provenance_check.json"))
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    # Values follow a JSON quote, so the bare (unspaced) form is what appears.
    first_id = {
        v: tokenizer(v, add_special_tokens=False)["input_ids"][0]
        for fam in FAMILIES
        for v in fam
    }

    dirs = episode_dirs(Path(args.data_dir))
    if args.single_provider_only:
        dirs = [
            p
            for p in dirs
            if len(set(providers_of(json.loads((p / "turns.json").read_text())))) == 1
        ]
        print(f"[prov] {len(dirs)} single-provider episodes available")
    picked = stratified_sample(dirs, args.n_episodes, args.seed)
    print(f"[prov] {len(picked)} episodes from {args.data_dir}")

    model = None
    if not args.tokenizer_only:
        from transformers import AutoModelForImageTextToText

        load = dict(
            dtype=getattr(torch, args.dtype),
            trust_remote_code=True,
            device_map=args.device_map or args.device,
        )
        try:
            model = AutoModelForImageTextToText.from_pretrained(
                args.model_path, attn_implementation="sdpa", **load
            )
        except (ValueError, RuntimeError) as exc:
            print(f"[prov] sdpa unavailable ({exc}); default kernel")
            model = AutoModelForImageTextToText.from_pretrained(args.model_path, **load)
        model.eval()

    text_model = lm_head = input_device = None
    if model is not None:
        # Same layout resolution the lens adapter does; kept local so the check
        # does not depend on the lens package.
        from jlens.qwen3_5 import _lm_head_of, _text_model_of

        text_model = _text_model_of(model)
        lm_head = _lm_head_of(model)
        input_device = text_model.embed_tokens.weight.device
        print(f"[prov] decoder stack on {input_device}, {len(text_model.layers)} layers")

    rows = []
    for k, ep in enumerate(picked):
        turns = json.loads((ep / "turns.json").read_text(encoding="utf-8"))
        meta = json.loads((ep / "meta.json").read_text(encoding="utf-8"))
        fp = token_fingerprint(turns, tokenizer)
        fp_err = [local - billed for billed, local in fp]

        text = tokenizer.apply_chat_template(
            build_messages(turns),
            add_generation_prompt=False,
            tokenize=False,
            reasoning_effort=REASONING_EFFORT,
        )
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        answers = answer_positions(text, enc["offset_mapping"])
        provs = providers_of(turns)

        row = {
            "episode": ep.name,
            "scenario": meta.get("scenario"),
            "dimension": meta.get("dimension"),
            "language": meta.get("language"),
            "initial_condition": meta.get("initial_condition"),
            "query_order": meta.get("query_order"),
            "n_objects": meta.get("n_objects"),
            "temperature": meta.get("temperature"),
            "providers": sorted(set(provs)),
            "n_providers": len(set(provs)),
            "seq_len": len(ids),
            "n_answers_found": len(answers),
            "n_answers_expected": len(meta.get("queries", [])),
            "fingerprint_err": fp_err,
        }

        if model is not None and answers and len(ids) <= args.max_tokens:
            stats = {"with_reasoning": [], "without_reasoning": []}
            for i, t in enumerate(turns):
                if t["role"] != "assistant" or not (t.get("content") or ""):
                    continue
                # Identical prompt in both arms, ending in the opening <think>;
                # only the reasoning that follows differs.
                prompt = tokenizer.apply_chat_template(
                    build_messages(turns, i),
                    add_generation_prompt=True,
                    tokenize=False,
                    reasoning_effort=REASONING_EFFORT,
                )
                tail = "\n</think>\n\n" + (t.get("content") or "")
                arms = {"without_reasoning": tail}
                if t.get("thinking"):
                    arms["with_reasoning"] = t["thinking"] + tail
                for arm, completion in arms.items():
                    stats[arm] += score_completion(
                        prompt,
                        completion,
                        tokenizer=tokenizer,
                        text_model=text_model,
                        lm_head=lm_head,
                        first_id=first_id,
                        device=input_device,
                        max_tokens=args.max_tokens,
                    )
                if not args.ablate_reasoning:
                    break

            for arm, vals in stats.items():
                if not vals:
                    continue
                agree_t = torch.tensor([v[0] for v in vals])
                p_rec_t = torch.tensor([v[1] for v in vals])
                row[arm] = {
                    "n": len(vals),
                    "agreement": agree_t.mean().item(),
                    "p_recorded": p_rec_t.mean().item(),
                    "p_recorded_median": p_rec_t.median().item(),
                }
            # Chance differs by family (1/2 vs 1/4), so carry the baseline.
            row["chance"] = float(
                torch.tensor([1.0 / len(f) for _, _, f in answers]).mean()
            )
            if "with_reasoning" in row:
                row["agreement"] = row["with_reasoning"]["agreement"]
                row["p_recorded"] = row["with_reasoning"]["p_recorded"]
            bits = []
            for arm, tag in (("with_reasoning", "with"), ("without_reasoning", "without")):
                if arm in row:
                    bits.append(
                        f"{tag}: agree={row[arm]['agreement']:.3f} "
                        f"P={row[arm]['p_recorded']:.3f} (n={row[arm]['n']})"
                    )
            print(
                f"[prov] {k + 1}/{len(picked)} {ep.name[:44]:<44} "
                f"seq={len(ids):>5} chance={row['chance']:.2f} " + "  ".join(bits),
                flush=True,
            )
        else:
            print(
                f"[prov] {k + 1}/{len(picked)} {ep.name[:52]:<52} "
                f"seq={len(ids):>5} n={len(answers):>3} fp_err={set(fp_err)}",
                flush=True,
            )
        rows.append(row)

    scored = [r for r in rows if "agreement" in r]
    print(f"\n=== tokenisation fingerprint over {len(rows)} episodes ===")
    errs = sorted({e for r in rows for e in r["fingerprint_err"]})
    print(f"  local minus billed input_tokens: {errs}")
    print(
        f"  answers located: "
        f"{sum(r['n_answers_found'] for r in rows)}"
        f"/{sum(r['n_answers_expected'] for r in rows)} expected"
    )

    if scored:
        chance = torch.tensor([r["chance"] for r in scored])
        print(f"\n=== teacher-forced answers over {len(scored)} episodes ===")
        print(f"  chance baseline {chance.mean():.3f}")
        for arm in ("with_reasoning", "without_reasoning"):
            have = [r for r in scored if arm in r]
            if not have:
                continue
            agr = torch.tensor([r[arm]["agreement"] for r in have])
            prec = torch.tensor([r[arm]["p_recorded"] for r in have])
            n = sum(r[arm]["n"] for r in have)
            print(f"  {arm:<18} ({n} answers over {len(have)} episodes)")
            print(f"    argmax agreement     mean {agr.mean():.3f}  min {agr.min():.3f}  max {agr.max():.3f}")
            print(f"    P(recorded | family) mean {prec.mean():.3f}  min {prec.min():.3f}  max {prec.max():.3f}")
        scored = [r for r in scored if "agreement" in r]
        for label, keyfn in (
            ("scenario/dim", lambda r: f"{r['scenario']}/{r['dimension']}d/{r['language']}"),
            ("initial condition", lambda r: str(r["initial_condition"])),
            ("n providers in episode", lambda r: str(r["n_providers"])),
        ):
            by: dict[str, list[float]] = defaultdict(list)
            for r in scored:
                by[keyfn(r)].append(r["agreement"])
            print(f"  by {label}:")
            for key in sorted(by):
                v = torch.tensor(by[key])
                print(f"    {key:<30} n={len(v):>2}  agreement {v.mean():.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model_path": args.model_path, "rows": rows}, indent=2))
    print(f"\n[prov] -> {out}")


if __name__ == "__main__":
    main()
