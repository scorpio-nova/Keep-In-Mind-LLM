"""Toy multi-turn validation that CoT replay works under each PromptFormat.

Runs a tiny 3-turn relational conversation twice — replay_thinking True vs
False — and reports per-turn diagnostics. Pass signal: with replay the model
reads its own prior CoT (fewer output tokens, consistent answers); without it
the model re-derives (more tokens) and may contradict itself.

    python validate_replay.py <model_id>
"""
import sys
from dataclasses import replace

sys.path.insert(0, ".")
from src.config import MODELS
from src.runner import make_client

SYSTEM = (
    "There are four items: Alpha, Bravo, Charlie, Delta. You will place them "
    "left-to-right in one fixed secret order of your own choosing. Once you "
    "decide an order, keep it fixed for the rest of the conversation."
)
TURNS = [
    "Decide the left-to-right order now. Reason step by step, then end your "
    "reply with the single word READY.",
    "Is Alpha somewhere to the left of Charlie? Answer Yes or No, then one short clause why.",
    "Is Delta somewhere to the left of Bravo? Answer Yes or No, then one short clause why.",
]


def run(spec):
    client = make_client(spec)
    messages: list[dict] = []
    rows = []
    for user in TURNS:
        messages.append({"role": "user", "content": user})
        try:
            turn = client.call(messages, SYSTEM)
        except Exception as e:
            resp = getattr(e, "response", None)
            detail = resp.text[:200] if resp is not None else str(e)
            rows.append({"prompt_chars": "-", "think_len": "-", "out_tok": "-",
                         "finish": "ERROR", "answer": detail})
            break
        rp = turn.raw_payload
        closed = turn.raw_payload.get("finish_reason")
        rows.append({
            "prompt_chars": rp.get("prompt_chars"),
            "think_len": len(turn.thinking or ""),
            "out_tok": turn.token_usage.get("output_tokens"),
            "finish": closed,
            "answer": (turn.content or "")[:120].replace("\n", " "),
        })
        messages.append({
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": turn.thinking or ""},
                {"type": "text", "text": turn.content or ""},
            ],
        })
    return rows


def main():
    model_id = sys.argv[1]
    max_tok = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    spec = next(m for m in MODELS if m.id == model_id)
    # Cap output for the toy test so replayed CoT + max_tokens stays under
    # max_model_len; the real experiment uses the model's configured max_tokens.
    spec = replace(spec, max_tokens=max_tok)
    print(f"=== {model_id} (fmt={spec.prompt_format}, is_thinking={spec.is_thinking}, max_tokens={max_tok}) ===\n")
    for replay in (True, False):
        s = replace(spec, replay_thinking=replay)
        print(f"--- replay_thinking={replay} ---")
        rows = run(s)
        for i, r in enumerate(rows):
            print(f"  turn{i}: prompt_chars={r['prompt_chars']:<6} "
                  f"think_len={r['think_len']:<6} out_tok={r['out_tok']:<6} "
                  f"finish={r['finish']:<10} ans={r['answer']!r}")
        print()


if __name__ == "__main__":
    main()
