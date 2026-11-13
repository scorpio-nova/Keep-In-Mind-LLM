#!/usr/bin/env python3
"""
Entry point for the self-consistency experiment.

Architecture (per draft §6.2):
  For each repetition we do ONE initialization call to obtain the shared
  initial state S0, then fork branches that all replay the SAME S0:
    - 1 direct-reveal branch
    - N query-order pairwise branches
  Every branch is an independent episode. Branches across all reps run in
  parallel (bounded by --concurrency); inits also run in parallel.

Usage:
    python run_experiment.py --model claude-opus-4-8 --dim 1 --n 6 --lang en \
        --repetitions 2 --concurrency 8 --output results/
    python run_experiment.py --model all --dry-run
"""

import argparse
import hashlib
import json
import os
import random
import re
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path

# Load .env file if present (lightweight, no dependency)
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if not _line or _line.startswith("#") or "=" not in _line:
            continue
        _key, _, _val = _line.partition("=")
        _key = _key.strip()
        _val = _val.strip().strip("\"'")
        if _key and _key not in os.environ:
            os.environ[_key] = _val

from src.config import MODELS, ExperimentConfig, ModelSpec
from src.experiment_policy import EXCLUDED_MODELS
from src.objects import generate_object_codes
from src.prompts import (
    Dimension,
    InitialCondition,
    Language,
    initialization_prompt,
    market_initialization_prompt,
    classroom_initialization_prompt,
)
from src.queries import generate_directed_pairs, make_classroom_query_orders, make_market_query_orders, make_query_orders
from src.runner import (
    Episode,
    Turn,
    make_client,
    run_classroom_direct_reveal,
    run_classroom_initialization,
    run_classroom_pairwise_branch,
    run_direct_reveal,
    run_initialization,
    run_market_direct_reveal,
    run_market_initialization,
    run_market_pairwise_branch,
    run_pairwise_branch,
)
from src.trajectory_store import iter_episode_records


@dataclass
class RepUnit:
    """One repetition: shared init + the set of branches forked from it."""
    model: ModelSpec
    dim: Dimension
    n: int
    lang: Language
    condition: InitialCondition
    rep: int
    objects: list[str]
    orders: dict[str, list]
    scenario: str = "abstract"
    init_user_content: str = ""
    init_response: Turn | None = None


_REP_RE = re.compile(r"_r(\d+)_")


def _unit_key(unit: RepUnit) -> tuple:
    return (
        unit.model.id,
        unit.scenario,
        unit.dim,
        unit.n,
        tuple(unit.objects),
        unit.lang,
        unit.condition,
        unit.rep,
    )


def _turn_from_dict(data: dict) -> Turn:
    return Turn(
        role=data["role"],
        content=data.get("content", ""),
        thinking=data.get("thinking"),
        thinking_signature=data.get("thinking_signature"),
        raw_payload=data.get("raw_payload"),
        timestamp=data.get("timestamp", 0.0),
        token_usage=data.get("token_usage", {}),
    )


def _load_resume_state(
    units: list[RepUnit], output_dir: str
) -> dict[tuple, set[tuple[str, str | None, bool | None]]]:
    """Reuse persisted S0 and mark completed forks without making API calls.

    A partially completed rep must continue from the exact original S0. Loading
    the first two stored turns is therefore safer than regenerating an init even
    under greedy decoding. Divergent S0 copies in one group abort the resume.
    """
    by_key = {_unit_key(unit): unit for unit in units}
    completed: dict[tuple, set[tuple[str, str | None, bool | None]]] = {
        key: set() for key in by_key
    }
    init_fingerprints: dict[tuple, str] = {}

    for record in iter_episode_records(output_dir):
        try:
            meta = record["meta"]
            if meta.get("model_id") not in {unit.model.id for unit in units}:
                continue
            match = _REP_RE.search(meta["episode_id"])
            if match is None:
                continue
            key = (
                meta["model_id"],
                meta.get("scenario", "abstract"),
                meta["dimension"],
                meta["n_objects"],
                tuple(meta["objects"]),
                meta["language"],
                meta["initial_condition"],
                int(match.group(1)),
            )
            if key not in by_key:
                continue
            turns = record["turns"]
            if len(turns) < 2 or turns[0].get("role") != "user" or turns[1].get("role") != "assistant":
                continue

            init_blob = json.dumps(
                {
                    "user": turns[0].get("content", ""),
                    "content": turns[1].get("content", ""),
                    "thinking": turns[1].get("thinking"),
                    "thinking_signature": turns[1].get("thinking_signature"),
                },
                ensure_ascii=False,
                sort_keys=True,
            ).encode()
            fingerprint = hashlib.sha256(init_blob).hexdigest()
            previous = init_fingerprints.setdefault(key, fingerprint)
            if previous != fingerprint:
                raise RuntimeError(
                    f"Cannot resume: divergent persisted S0 for {key}"
                )

            unit = by_key[key]
            if unit.init_response is None:
                unit.init_user_content = turns[0].get("content", "")
                unit.init_response = _turn_from_dict(turns[1])

            replay = meta.get("replay_thinking")
            completed[key].add(
                (meta["branch"], meta.get("query_order"), replay)
            )
        except (KeyError, json.JSONDecodeError, OSError) as exc:
            print(
                f"  [resume] ignoring invalid episode "
                f"{record.get('episode_id', '<unknown>')}: {exc}",
                flush=True,
            )

    return completed


def do_init(unit: RepUnit) -> RepUnit:
    """Phase A: one initialization call per rep, producing the shared S0."""
    client = make_client(unit.model)
    if unit.scenario == "market":
        unit.init_user_content = market_initialization_prompt(
            unit.objects, unit.condition, unit.lang
        )
        unit.init_response = run_market_initialization(
            client, unit.objects, unit.condition, unit.lang
        )
    elif unit.scenario == "classroom":
        unit.init_user_content = classroom_initialization_prompt(
            unit.objects, unit.condition, unit.lang
        )
        unit.init_response = run_classroom_initialization(
            client, unit.objects, unit.condition, unit.lang
        )
    else:
        unit.init_user_content = initialization_prompt(
            unit.objects, unit.dim, unit.condition, unit.lang
        )
        unit.init_response = run_initialization(
            client, unit.objects, unit.dim, unit.condition, unit.lang
        )
    return unit


def _branch_model(unit: RepUnit, replay: bool | None) -> ModelSpec:
    """Derive the per-branch spec. `replay=None` leaves the model untouched.

    S0 is produced once per rep unit and reused by every branch, so the CoT-replay
    arms differ ONLY in this flag — the comparison is paired on an identical
    initial state. (replay_thinking cannot affect the init call anyway: turn 1 has
    no assistant history to replay.)
    """
    if replay is None or not unit.model.supports_text_replay:
        return unit.model
    return replace(unit.model, replay_thinking=replay)


def _new_episode(
    unit: RepUnit,
    branch: str,
    query_order_name: str | None,
    replay: bool | None = None,
) -> Episode:
    suffix = query_order_name or "reveal"
    if replay is not None and unit.model.supports_text_replay:
        suffix = f"{suffix}_replay{int(replay)}"
    tag = "market" if unit.scenario == "market" else ("classroom" if unit.scenario == "classroom" else f"{unit.dim}d")
    episode_id = (
        f"{unit.model.id}_{tag}_n{unit.n}_{unit.lang}_"
        f"{unit.condition}_{suffix}_r{unit.rep}_{uuid.uuid4().hex[:8]}"
    )
    ep = Episode(
        episode_id=episode_id,
        model=_branch_model(unit, replay),
        dimension=unit.dim,
        n_objects=unit.n,
        objects=unit.objects,
        language=unit.lang,
        initial_condition=unit.condition,
        branch=branch,
        query_order=query_order_name,
        scenario=unit.scenario,
    )
    ep.turns.append(Turn(role="user", content=unit.init_user_content))
    ep.turns.append(unit.init_response)
    return ep


def _episode_key(unit: RepUnit, query_order_name: str | None,
                 replay: bool | None = None) -> str:
    """Episode id minus its random uuid suffix — the stable semantic key used by
    --skip-existing to recognise a branch that was already produced."""
    suffix = query_order_name or "reveal"
    if replay is not None and unit.model.supports_text_replay:
        suffix = f"{suffix}_replay{int(replay)}"
    tag = "market" if unit.scenario == "market" else (
        "classroom" if unit.scenario == "classroom" else f"{unit.dim}d")
    return (f"{unit.model.id}_{tag}_n{unit.n}_{unit.lang}_"
            f"{unit.condition}_{suffix}_r{unit.rep}")


def do_reveal_branch(unit: RepUnit, output_dir: str, replay: bool | None = None) -> str:
    client = make_client(_branch_model(unit, replay))
    if unit.scenario == "market":
        reveal_response = run_market_direct_reveal(
            client, unit.init_user_content, unit.init_response, unit.lang
        )
    elif unit.scenario == "classroom":
        reveal_response = run_classroom_direct_reveal(
            client, unit.init_user_content, unit.init_response, unit.lang
        )
    else:
        reveal_response = run_direct_reveal(
            client, unit.init_user_content, unit.init_response, unit.dim, unit.lang
        )
    ep = _new_episode(unit, "reveal", None, replay)
    ep.turns.append(Turn(role="user", content="[REVEAL_WORLD request]"))
    ep.turns.append(reveal_response)
    ep.save(output_dir)
    return ep.episode_id


def do_pairwise_branch(
    unit: RepUnit, order_name: str, output_dir: str, replay: bool | None = None
) -> str:
    client = make_client(_branch_model(unit, replay))
    if unit.scenario == "market":
        answers, user_turns, query_map = run_market_pairwise_branch(
            client, unit.init_user_content, unit.init_response,
            unit.orders[order_name], unit.lang,
        )
    elif unit.scenario == "classroom":
        answers, user_turns, query_map = run_classroom_pairwise_branch(
            client, unit.init_user_content, unit.init_response,
            unit.orders[order_name], unit.lang,
        )
    else:
        answers, user_turns, query_map = run_pairwise_branch(
            client, unit.init_user_content, unit.init_response,
            unit.orders[order_name], unit.dim, unit.lang,
        )
    ep = _new_episode(unit, "pairwise", order_name, replay)
    ep.queries = query_map
    for u, a in zip(user_turns, answers):
        ep.turns.append(u)
        ep.turns.append(a)
    ep.save(output_dir)
    return ep.episode_id


def main():
    parser = argparse.ArgumentParser(description="Run self-consistency experiment")
    parser.add_argument("--model", default="all", help="Model ID to run (or 'all')")
    parser.add_argument("--output", default="results", help="Output directory")
    parser.add_argument("--repetitions", type=int, default=None, help="Override repetitions count")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without calling APIs")
    parser.add_argument("--dim", type=int, default=None, help="Only run this dimension (1 or 2; abstract only)")
    parser.add_argument("--n", type=int, default=None, help="Only run this N")
    parser.add_argument("--lang", default=None, help="Only run this language (en or zh)")
    parser.add_argument("--scenario", default=None, help="Only run this scenario (abstract or market)")
    parser.add_argument("--condition", default=None, help="Only run this initial response condition")
    parser.add_argument("--start-rep", type=int, default=0, help="Skip repetitions before this index")
    parser.add_argument("--concurrency", type=int, default=8, help="Max episodes/inits running in parallel")
    parser.add_argument("--seed", type=int, default=2026, help="Master RNG seed")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse persisted S0 and skip already completed fork branches",
    )
    parser.add_argument("--replay", choices=["on", "off", "both"], default=None,
                        help="CoT-replay arms for models with explicit text replay (default: both)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip branches already present in --output (matched on "
                             "the episode key minus its random id suffix). Lets a run "
                             "resume / backfill only the missing episodes.")
    parser.add_argument(
        "--architecture-group",
        choices=[
            "looped_transformer",
            "standard_transformer",
            "latent_token",
            "hybrid_attention",
            "unknown",
        ],
        help="Only run models from this architecture family",
    )
    parser.add_argument("--backend", choices=["native", "vllm"])
    parser.add_argument("--device", default=None, help="cpu, cuda, cuda:0, or auto")
    parser.add_argument(
        "--base-model-path",
        help="Original backbone config/tokenizer for CODI/SIM-CoT; weights not required",
    )
    parser.add_argument("--base-url", help="Raw-completions endpoint when using vLLM")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--recurrent-steps", type=int)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high", "xhigh", "max"])
    args = parser.parse_args()

    cfg_kwargs = {}
    if args.repetitions:
        cfg_kwargs["repetitions"] = args.repetitions
    if args.replay:
        cfg_kwargs["replay_variants"] = {
            "on": [True], "off": [False], "both": [True, False]
        }[args.replay]
    config = ExperimentConfig(**cfg_kwargs)

    models_to_run = [m for m in MODELS if m.id not in EXCLUDED_MODELS]
    if args.model != "all":
        models_to_run = [m for m in MODELS if m.id == args.model]
        if not models_to_run:
            print(f"Unknown model: {args.model}")
            print(f"Available: {[m.id for m in MODELS]}")
            return
    if args.architecture_group:
        models_to_run = [
            m for m in models_to_run
            if m.architecture_group == args.architecture_group
        ]
    if not models_to_run:
        parser.error("No models match the selection")
    overrides = {
        k: getattr(args, k)
        for k in (
            "backend",
            "device",
            "base_model_path",
            "base_url",
            "max_tokens",
            "recurrent_steps",
            "reasoning_effort",
        )
        if getattr(args, k) is not None
    }
    models_to_run = [replace(m, **overrides) for m in models_to_run]
    for model in models_to_run:
        if model.max_tokens < 1 or (
            model.recurrent_steps is not None and model.recurrent_steps < 1
        ):
            parser.error("Token budget and recurrent steps must be positive")

    n_values = [args.n] if args.n else config.n_objects
    languages = [args.lang] if args.lang else config.languages
    scenarios = [args.scenario] if args.scenario else config.scenarios

    master_rng = random.Random(args.seed)

    # Build rep units (RNG sequence stays stable regardless of filters).
    # Abstract iterates over dimensions; market has no dimension (two ordinal
    # axes queried separately), so it uses a single pass with dim placeholder 1.
    units: list[RepUnit] = []
    for model in models_to_run:
        for scenario in scenarios:
            dim_list = config.dimensions if scenario == "abstract" else [1]
            if scenario == "abstract" and args.dim:
                dim_list = [args.dim]
            if scenario == "classroom":
                dim_list = [2]
            for dim in dim_list:
                for n in n_values:
                    for lang in languages:
                        for condition in config.initial_response_conditions:
                            for rep in range(config.repetitions):
                                rep_seed = master_rng.randint(0, 2**32 - 1)
                                if rep < args.start_rep:
                                    continue
                                if args.condition and condition != args.condition:
                                    continue
                                rep_rng = random.Random(rep_seed)
                                objects = generate_object_codes(n, rep_rng)
                                pairs = generate_directed_pairs(objects)
                                if scenario == "market":
                                    orders = make_market_query_orders(pairs, rep_rng)
                                elif scenario == "classroom":
                                    orders = make_classroom_query_orders(pairs, objects, rep_rng)
                                else:
                                    orders = make_query_orders(pairs, rep_rng)
                                units.append(RepUnit(
                                    model=model, dim=dim, n=n, lang=lang,
                                    condition=condition, rep=rep, objects=objects,
                                    orders=orders, scenario=scenario,
                                ))

    def replay_arms(u: RepUnit) -> list[bool | None]:
        """CoT-replay arms for this unit. Hosted APIs manage replay themselves,
        so they collapse to a single arm."""
        if not u.model.supports_text_replay:
            return [None]
        return list(config.replay_variants)

    completed: dict[tuple, set[tuple[str, str | None, bool | None]]] = {}
    if args.resume:
        completed = _load_resume_state(units, args.output)
        resumed_inits = sum(unit.init_response is not None for unit in units)
        resumed_episodes = sum(len(branches) for branches in completed.values())
        print(
            f"Resume: recovered {resumed_inits}/{len(units)} shared S0 states "
            f"and {resumed_episodes} completed episodes.",
            flush=True,
        )

    total_episodes = sum(
        len(replay_arms(u)) * (1 + len(config.query_orders)) for u in units
    )

    if args.dry_run:
        for u in units:
            if u.scenario == "market":
                tag = "market"
            elif u.scenario == "classroom":
                tag = "classroom"
            else:
                tag = f"{u.dim}D"
            arms = replay_arms(u)
            arm_note = "" if arms == [None] else f" x {len(arms)} replay arms"
            print(f"  [DRY-RUN] rep {u.model.id} {tag} n{u.n} {u.lang} "
                  f"{u.condition} r{u.rep}: 1 reveal + "
                  f"{len(config.query_orders)} pairwise{arm_note}")
        print(f"\nRep units: {len(units)}  |  Total episodes: {total_episodes}  "
              f"|  Concurrency: {args.concurrency}", flush=True)
        return

    # Phase A: shared init per rep (parallel).
    pending_inits = [unit for unit in units if unit.init_response is None]
    print(
        f"Phase A: initializing {len(pending_inits)} reps "
        f"(reused={len(units) - len(pending_inits)}, concurrency={args.concurrency})...",
        flush=True,
    )
    done_init = 0
    init_failed = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(do_init, u): u for u in pending_inits}
        for fut in as_completed(futures):
            u = futures[fut]
            try:
                fut.result()
            except Exception as e:
                init_failed += 1
                print(f"  [INIT FAILED] {u.model.id} {u.scenario} {u.dim}D n{u.n} "
                      f"{u.lang} {u.condition} r{u.rep}: {type(e).__name__}: "
                      f"{str(e)[:180]}", flush=True)
            done_init += 1
            if done_init % 10 == 0 or done_init == len(pending_inits):
                print(f"  init {done_init}/{len(pending_inits)}", flush=True)

    # Phase B: all branches across all reps (parallel). Every branch forks from
    # the one S0 this rep unit produced, so the replay arms are paired on an
    # identical initial state.
    branch_tasks = []
    init_missing = 0
    for u in units:
        if u.init_response is None:
            init_missing += 1
            continue
        for replay in replay_arms(u):
            done_for_unit = completed.get(_unit_key(u), set())
            if ("reveal", None, replay) not in done_for_unit:
                branch_tasks.append(("reveal", u, None, replay))
            for order_name in config.query_orders:
                if ("pairwise", order_name, replay) not in done_for_unit:
                    branch_tasks.append(("pairwise", u, order_name, replay))

    print(f"Phase B: running {len(branch_tasks)} remaining branch episodes "
          f"(concurrency={args.concurrency})...", flush=True)
    if init_missing:
        print(f"  Phase B: skipped {init_missing} rep unit(s) without S0",
              flush=True)

    existing_keys: set[str] = set()
    if args.skip_existing:
        for record in iter_episode_records(args.output):
            if record["model_id"] in {m.id for m in models_to_run}:
                existing_keys.add(record["episode_id"].rsplit("_", 1)[0])
        print(f"  skip-existing: {len(existing_keys)} episode(s) already on disk",
              flush=True)

    done = 0
    ep_failed = 0
    skipped = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {}
        for kind, u, order_name, replay in branch_tasks:
            if args.skip_existing and _episode_key(u, order_name, replay) in existing_keys:
                skipped += 1
                continue
            if kind == "reveal":
                f = pool.submit(do_reveal_branch, u, args.output, replay)
            else:
                f = pool.submit(do_pairwise_branch, u, order_name, args.output, replay)
            futures[f] = (kind, u, order_name, replay)
        n_run = len(futures)
        if args.skip_existing:
            print(f"  skip-existing: skipped {skipped}, running {n_run}", flush=True)
        for fut in as_completed(futures):
            kind, u, order_name, replay = futures[fut]
            try:
                fut.result()
            except Exception as e:
                ep_failed += 1
                print(f"  [EPISODE FAILED] {u.model.id} {kind} {u.scenario} {u.dim}D "
                      f"n{u.n} {u.lang} {u.condition} order={order_name} "
                      f"replay={replay}: {type(e).__name__}: {str(e)[:180]}", flush=True)
            done += 1
            if done % 10 == 0 or done == n_run:
                print(f"  episode {done}/{n_run}", flush=True)

    print(f"\nTotal episodes: {total_episodes}  |  ran: {done}  |  skipped: {skipped}  "
          f"|  init failed: {init_failed}  |  episode failed: {ep_failed}", flush=True)


if __name__ == "__main__":
    main()
