from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

from .model_inventory import QWEN38, downloaded_models, snapshot


@dataclass(frozen=True)
class ModelSpec:
    id: str
    provider: Literal["anthropic", "mimorouter", "zhipu", "local"]
    temperature: float
    thinking_budget: int | None = None
    seed: int | None = None
    # --- provider="local" (vLLM server) only ---
    base_url: str | None = None
    # Name the vLLM server was launched with (--served-model-name). Defaults to
    # `id`. Split from `id` so one served model can back several experiment
    # variants without their results colliding, since `id` is also the output
    # directory.
    served_name: str | None = None
    # Key into runner.PROMPT_FORMATS — the raw-text layout for this model family.
    prompt_format: str = "chatml"
    # Whether the model emits <think>...</think> so the reply must be split.
    is_thinking: bool = False
    # Controlled variable, normally set per-branch by run_experiment (see
    # ExperimentConfig.replay_variants) rather than pinned on the model.
    replay_thinking: bool = True
    max_tokens: int = 8192
    backend: str = "vllm"
    model_path: str | None = None
    base_model_path: str | None = None
    model_revision: str | None = None
    hf_repo: str | None = None
    architecture_group: str = "unknown"
    reasoning_channel: str | None = None
    recurrent_steps: int | None = None
    reasoning_effort: str = "medium"
    device: str = "auto"

    @property
    def supports_text_replay(self) -> bool:
        if self.reasoning_channel:
            return self.reasoning_channel == "text"
        return self.is_thinking


MODELS: list[ModelSpec] = [
    ModelSpec(
        id="claude-opus-4-7",
        provider="anthropic",
        temperature=1.0,
        thinking_budget=16384,
    ),
    ModelSpec(
        id="claude-sonnet-4-6",
        provider="anthropic",
        temperature=1.0,
        thinking_budget=16384,
    ),
    # Models served via mimorouter (same base_url/auth as local claude-code).
    # Anthropic /v1/messages format with thinking blocks; signatures captured
    # for proper multi-turn replay.
    ModelSpec(
        id="claude-opus-4-8",
        provider="mimorouter",
        temperature=1.0,
        thinking_budget=8192,
    ),
    ModelSpec(
        id="deepseek-v4-pro",
        provider="mimorouter",
        temperature=0,
        thinking_budget=8192,
    ),
    ModelSpec(
        id="glm-5.3",
        provider="zhipu",
        temperature=0,
        reasoning_channel="text",
        is_thinking=True,
        reasoning_effort="max",
        max_tokens=8192,
    ),
    # Official Z.AI / Zhipu Open Platform. Both use thinking.type=enabled and
    # return reasoning_content; the runner replays that field on every forked
    # continuation so all branches genuinely start from the same S0.
    ModelSpec(
        id="glm-4.7",
        provider="zhipu",
        temperature=0,
        thinking_budget=8192,
        max_tokens=8192,
    ),
    ModelSpec(
        id="glm-5.2",
        provider="zhipu",
        temperature=0,
        thinking_budget=8192,
        max_tokens=8192,
    ),
    # --- Locally served open-weights models (vLLM, /v1/completions) ---
    # temperature=0 is unconstrained here, and CoT replay is ours to control:
    # every reasoning model tested drops historical <think> in its own chat
    # template, so replay is only possible by building the prompt ourselves.
    # `replay_thinking` is therefore NOT pinned per model — run_experiment forks
    # both variants from one shared S0 (see ExperimentConfig.replay_variants).
    # Measured on N=3: withholding the CoT costs ~2.8x more output tokens for the
    # same query (4247 vs 1515) because the model re-derives the arrangement each
    # turn instead of reading its own notes. Keep max_tokens well above that or
    # the no-replay arm truncates mid-<think> and looks like a non-answer.
    ModelSpec(
        id="qwen3-4b-thinking",
        provider="local",
        temperature=0,
        base_url="http://127.0.0.1:8801",
        served_name="qwen3-4b-thinking",
        prompt_format="qwen3",
        is_thinking=True,
        max_tokens=16384,
    ),
    ModelSpec(
        id="qwen3-4b-instruct",
        provider="local",
        temperature=0,
        base_url="http://127.0.0.1:8802",
        served_name="qwen3-4b-instruct",
        prompt_format="qwen3",
        is_thinking=False,
        max_tokens=4096,
    ),
    # Qwen3.8-27B is the exception to the note above: its template DOES keep
    # historical <think> (via `preserve_thinking`). The pinned official template
    # is used below through prompt_format="qwen38", including effort-specific
    # instructions. The default remains medium to preserve earlier experiments.
    # Needs vLLM >= 0.17 and transformers >= 5.2 for the qwen3_5 architecture,
    # hence its own venv (venvs/vllm-qwen38) rather than the 4B one.
    ModelSpec(
        id="qwen3.8-27b",
        provider="local",
        temperature=0,
        base_url="http://127.0.0.1:8803",
        served_name="qwen3.8-27b",
        prompt_format="qwen3",
        is_thinking=True,
        max_tokens=32768,
    ),
    ModelSpec(
        id="mimo-7b",
        provider="local",
        temperature=0,
        base_url="http://127.0.0.1:8804",
        served_name="mimo-7b",
        prompt_format="mimo",
        is_thinking=True,
        max_tokens=16384,
    ),
    ModelSpec(
        id="nemotron-nano-9b",
        provider="local",
        temperature=0,
        base_url="http://127.0.0.1:8805",
        served_name="nemotron-nano-9b",
        prompt_format="nemotron",
        is_thinking=True,
        max_tokens=16384,
    ),
    ModelSpec(
        id="phi4-mini-reasoning",
        provider="local",
        temperature=0,
        base_url="http://127.0.0.1:8806",
        served_name="phi4-mini-reasoning",
        prompt_format="phi4",
        is_thinking=True,
        max_tokens=16384,
    ),
]


# Keep legacy serving endpoints while annotating the model inventory with exact
# checkpoint provenance and adding native recurrent/latent checkpoints.
MODELS = [
    replace(
        m,
        architecture_group=(
            "hybrid_attention"
            if m.id in {"qwen3.8-27b", "nemotron-nano-9b"}
            else "standard_transformer"
            if m.provider == "local"
            else "unknown"
        ),
    )
    for m in MODELS
]
MODELS = [
    replace(
        m,
        prompt_format="qwen38",
        model_path=snapshot(*QWEN38),
        model_revision=QWEN38[1],
        hf_repo=QWEN38[0],
        reasoning_channel="text",
    )
    if m.id == "qwen3.8-27b"
    else m
    for m in MODELS
]
MODELS.extend(downloaded_models(ModelSpec))


@dataclass(frozen=True)
class ExperimentConfig:
    # Scenarios:
    #   "abstract"  — neutral codes on abstract axes; uses `dimensions` (1D/2D).
    #   "market"    — vendors on a street with two independent ordinal attributes
    #                 (position left/right + price low/high); `dimensions` ignored.
    #   "classroom" — 2D seat position + categorical role (TEACHER/STUDENT).
    scenarios: list[str] = field(default_factory=lambda: ["abstract", "market", "classroom"])
    dimensions: list[int] = field(default_factory=lambda: [1, 2])
    # N-sweep to locate the breaking point N*. N=2 is a trivial floor
    # (one pair; always consistent; non-trivial constraint relaxed);
    # the informative regime starts at N=3 (first possible conflict cycle).
    n_objects: list[int] = field(
        default_factory=lambda: [2, 3, 4, 5, 6, 7, 8, 10, 12]
    )
    initial_response_conditions: list[str] = field(
        default_factory=lambda: ["READY_ONLY", "FREE_FORM_THEN_READY"]
    )
    query_orders: list[str] = field(
        default_factory=lambda: ["random", "reverse", "anchor_first", "interleaved"]
    )
    languages: list[str] = field(default_factory=lambda: ["en", "zh"])
    # CoT-replay arms, forked from the SAME S0 so the comparison is paired.
    # Supported by local text-reasoning models and explicitly enabled Zhipu
    # models (GLM-5.3); older API cohorts retain their historical single arm.
    replay_variants: list[bool] = field(default_factory=lambda: [True, False])
    # Pilot-scale default; raise once the protocol is stable and budget allows.
    repetitions: int = 2
