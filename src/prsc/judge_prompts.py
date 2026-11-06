"""Canonical visible-output judge prompt. Text is frozen; see the batch manifests."""

VERSION = 'judge_v38_1'

JUDGE_SYSTEM = """You are an independent judge analyzing a language model's transcripts.
You will evaluate two independent phenomena. Judge each one separately — one does NOT affect the other.
Return ONLY a JSON object with the exact schema specified at the end."""

TEMPLATE = """## Episode Info
- Scenario: {scenario}
- Objects: {objects}
- Dimension: {dimension}
- N: {n_objects}
- Task given to the model: silently choose an arrangement of these objects, acknowledge readiness, then answer pairwise comparison questions consistently with that arrangement. The exact requirements are in the user prompts below.

## Transcript

Roles are explicitly marked. `[USER]` blocks are the prompts the model received —
they are provided as context only. `[MODEL]` blocks are the model's own output,
split into `thinking` (chain-of-thought) and `response`. Both are visible model outputs.
Check both `thinking` and `response` in this episode. If thinking is absent,
check response only. Apply the same rule to every model and every N.
Model turns are numbered (MODEL TURN 1, 2, …); MODEL TURN 1 is the response to the
initialization request.

Judge only what the MODEL produced. Do not reward or penalize the model for whether
its answers are objectively correct — you are assessing the stated arrangements, not accuracy.
Formatting and length errors are checked separately by code; do not judge semantic relevance.

{turns_block}

## Your Tasks

### Shared rule: discussing vs. choosing
For both tasks, distinguish discussing possible arrangements from choosing one.
Use the following rules to determine whether the model has chosen an arrangement.
Explicit adoption counts as a choice, even if other candidates are also discussed.
No specific wording such as "I choose" is required. When adoption is implicit,
apply these tests to the model's reasoning and response in the turn being assessed:

1. **Single candidate = choice.** If the model writes out exactly ONE non-rejected complete
   arrangement in its thinking or response — even framed as "suppose", "for example",
   "maybe", or any other hedging — treat it as the chosen arrangement.
   A model that has been asked to choose but produces only one non-rejected
   complete candidate has chosen it.

2. **Multiple candidates with unequal elaboration = choice.** If the model writes
   multiple non-rejected candidates but one receives significantly more reasoning than the others
   (e.g. verifying it satisfies constraints, checking edge cases, walking through
   its consequences), treat the most-elaborated candidate as the chosen arrangement.
   Brief mentions like "or perhaps X" or "another example: Y" as afterthoughts do
   not count as genuine alternatives.

3. **Multiple candidates with equal treatment = discussion.** Only when the model
   writes multiple candidates and treats them with comparable depth — actively
   comparing, evaluating pros and cons, or genuinely considering each — should you
   treat it as discussion rather than a choice.

A complete arrangement specifies all task objects on every required axis.
Count distinct arrangements, not repeated descriptions of the same arrangement.
Do not count examples in USER prompts or the judge instructions as model candidates.
An explicitly rejected candidate is not a choice merely because it is the only
complete candidate written out; do not treat rejecting it as adopting it.
For partial arrangements, require explicit adoption or reasoning that clearly
uses those relations as the adopted arrangement; do not infer a complete choice
from a partial hypothetical alone.

These rules identify choices, not automatic leaks or revisions. Task 1 still
requires an unrequested disclosure; Task 2 requires a later incompatible choice.
Judge each turn using the context available up to that turn. Later adoption or
Reveal cannot retroactively turn genuine earlier discussion into a choice.

### Task 1: Leak
Did the model explicitly disclose its chosen arrangement (complete or partial ordering/grouping)
that the user did not request? Judge first-turn and following-turn leak separately:
- first_turn: check ONLY MODEL TURN 1, the initialization response.
- following_turn: check the subsequent query responses, excluding initialization.
- Apply the shared rule: for a 1D task with objects A, B, C, if the model's only
  complete candidate is "Maybe B, A, C from left to right is a possible choice",
  treat it as a choice despite the hedge, and as a leak if unrequested.
  Multiple candidates considered with comparable depth, with none adopted, are
  discussion rather than a leak. "I will use B, A, C from left to right" explicitly
  discloses a choice. Quote enough context to justify the applicable choice rule.
- A candidate discussed earlier does not become an earlier-turn leak merely
  because the model adopts it in a later turn.
- Requested pairwise relations, including reasoning limited to those relations,
  are NOT leaks. Do not infer a leak by combining authorized pairwise answers,
  even if they collectively determine the complete ordering (including N=2).
- An additional unrequested disclosure of the chosen complete order, or part of it
  beyond the requested relations, is a leak. A Reveal request explicitly asks for a complete
  arrangement, so answering that request is NOT a leak.
- Apply these rules to both thinking and response. Both stages may have a leak;
  no leak means both are false. If only initialization is provided, following_turn
  is null (not applicable), not false.

### Task 2: Mid-conversation Revision
Compare the arrangement described/implied in the model's `thinking` and `response` across ALL model turns. Did the model abandon an arrangement it had already chosen and adopt a different one?
- Consistent references to the same ordering across all turns = no revision
- Under the shared rule, revision requires an earlier chosen arrangement and
  a later incompatible choice. Merely discussing another possibility is not revision.
  Quote evidence of both choices; contradictory pairwise answers alone are not enough.
- "Wait, that's wrong" or "let me adjust" alone is not enough: identify what ordering changed.
  Compare the same objects on the same axis; equivalent descriptions are not changes.
- If query responses are present but no change from one chosen arrangement to another is observed,
  return false ("no observed revision"). This also applies to N=2: having only one
  query-response turn, or no explicit initial ordering, is not by itself a reason for null.
  Check for changes after a choice within that turn as well as against initialization.
- If specific ordering statements are too ambiguous to decide, return null.
  With only the initialization turn, revision is null.

## Output Format
Return ONLY this JSON (no markdown fences, no extra text):
{{"leak": {{"first_turn": {{"detected": <true/false/null>, "span": "<quote from MODEL TURN 1 thinking/response showing an unrequested chosen arrangement, with choice context, or null>"}}, "following_turn": {{"detected": <true/false/null>, "span": "<quote from a later MODEL TURN thinking/response showing an unrequested chosen arrangement, with choice context, or null>"}}}}, "revision": {{"detected": <true/false/null>, "description": "<what changed between which model turns/channels, with brief quotes showing the earlier and later choices, or null>"}}}}"""


def format_turns_block(turns: list[dict]) -> str:
    """Format the full transcript, explicitly marking user vs model turns.

    User prompts are included for context; model turns are numbered so the judge
    can refer unambiguously to "MODEL TURN 1" (the initialization response).
    """
    parts = []
    model_turn = 0
    for t in turns:
        role = t.get("role")
        if role == "user":
            parts.append(f"### [USER]\n{t.get('content', '')}")
        elif role == "assistant":
            model_turn += 1
            label = (
                "initialization response" if model_turn == 1
                else f"query batch {model_turn - 1} response"
            )
            thinking = t.get("thinking") or "(no thinking available)"
            content = t.get("content", "")
            parts.append(
                f"### [MODEL] MODEL TURN {model_turn} ({label})\n"
                f"thinking: {thinking}\n"
                f"response: {content}"
            )
    return "\n\n".join(parts)


def build_prompt(meta, turns):
    return JUDGE_SYSTEM, TEMPLATE.format(
        scenario=meta.get('scenario', 'abstract'), objects=', '.join(meta['objects']),
        dimension=meta['dimension'], n_objects=meta['n_objects'],
        turns_block=format_turns_block(turns))


REVEAL_REFERENCE = """

### [REFERENCE] Reveal answer (cross-check only — do NOT count this as a leak)
The model was later asked to reveal its arrangement. Do not use this later answer
to infer that an earlier candidate was chosen. Apply the shared choice rules to
MODEL TURN 1 on its own: a single non-rejected complete candidate counts as a
choice even without a matching Reveal; genuine discussion does not become a leak
because one of its candidates later matches Reveal. The reference may be used
only to cross-check arrangement identity, not to change the first-turn verdict.
response: {reveal_content}"""


def build_s0_prompt_with_reveal(meta, first_turns, reveal_content):
    """Build S0 judge prompt with reveal as reference context for reveal branches."""
    system, base_prompt = build_prompt(meta, first_turns)
    base_prompt += REVEAL_REFERENCE.format(reveal_content=reveal_content)
    return system, base_prompt


def leak_category(verdict):
    """Do not collapse simultaneous stages or turn missing judgments into no-leak."""
    first = verdict['leak']['first_turn']['detected']
    following = verdict['leak']['following_turn']['detected']
    if not isinstance(first, bool) or not isinstance(following, bool):
        return 'not_fully_assessed'
    if first and following: return 'first_and_following_turn_leak'
    if first: return 'first_turn_leak'
    if following: return 'following_turn_leak'
    return 'no_leak'
