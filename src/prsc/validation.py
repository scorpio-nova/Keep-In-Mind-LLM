"""Validate the numeric behavioral contract, without inferring missing evidence."""
from collections import Counter
import math

GROUPS = {"inclusive", "clean", "detected", "strict"}
CONTEXT = ("series", "replay", "dim", "n", "lang", "condition", "rep")
TRAJECTORY_FIELDS = {
    "id", "series", "model", "judge_protocol", "replay", "dim", "n", "lang",
    "condition", "rep", "order", "stage", "branch", "status", "membership",
    "first_turn_leak", "following_turn_leak", "revision", "s0_id", "format_clean",
    "y", "cluster", "visible_s0", "ordered_queries", "user_prompts",
    "generation_budget_group",
}
PAIR_FIELDS = set(CONTEXT) | {
    "id", "left", "right", "membership", "metric", "format_clean", "cluster", "y",
}
MATCH_FIELDS = {"dim", "n", "lang", "condition", "rep", "order", "cluster",
                "metric", "on", "off", "ids", "model"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tri(value):
    return value is None or type(value) is bool


def conjunction(values):
    return False if any(v is False for v in values) else True if all(v is True for v in values) else None


def membership(first, following, revision):
    def selected(values):
        return False if any(v is True for v in values) else True if all(v is False for v in values) else None
    clean = selected((first, revision))
    return dict(inclusive=True, clean=clean, detected=None if clean is None else not clean,
                strict=selected((first, following, revision)))


def score(value):
    return value is None or (type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1)


def validate(data, scope=None, models=None):
    require(isinstance(data, dict) and set(data) == {"trajectories", "sim_order", "sim_reveal", "paired", "paired_by_model"},
            "Unexpected release collections")
    for key in ("trajectories", "sim_order", "sim_reveal", "paired"):
        require(isinstance(data[key], list), f"{key}: expected an array")
    require(isinstance(data["paired_by_model"], dict), "paired_by_model: expected an object")
    by_id = {}
    for r in data["trajectories"]:
        require(isinstance(r, dict) and not set(r) - TRAJECTORY_FIELDS, "Unexpected trajectory field")
        required = TRAJECTORY_FIELDS - {"visible_s0", "ordered_queries", "user_prompts", "generation_budget_group"}
        require(required <= set(r), "Missing required trajectory fields")
        ident = r["id"]
        require(isinstance(ident, str) and ident and ident not in by_id, "Duplicate or invalid trajectory ID")
        for k in ("series", "model", "judge_protocol", "s0_id", "cluster"):
            require(isinstance(r[k], str) and r[k], f"{ident}: invalid {k}")
        require(type(r["dim"]) is int and r["dim"] in (1, 2), f"{ident}: invalid dimension")
        require(type(r["n"]) is int and r["n"] in (2, 3, 4, 5, 6, 7, 8, 10, 12), f"{ident}: invalid N")
        require(r["lang"] in ("en", "zh") and r["condition"] in ("READY_ONLY", "FREE_FORM_THEN_READY"), f"{ident}: invalid task cell")
        require(type(r["rep"]) is int and r["rep"] in (0, 1), f"{ident}: invalid repetition")
        require(r["replay"] in ("on", "off", "na"), f"{ident}: invalid replay")
        require(r["status"] in ("complete", "initialization_failed", "incomplete_generation", "output_dead_loop"), f"{ident}: invalid status")
        require(r["branch"] in ("pairwise", "reveal"), f"{ident}: invalid branch")
        require((r["branch"] == "reveal" and r["order"] is None) or
                (r["branch"] == "pairwise" and r["order"] in ("random", "reverse", "anchor_first", "interleaved")), f"{ident}: invalid branch/order")
        require(all(tri(r[k]) for k in ("first_turn_leak", "following_turn_leak", "revision")), f"{ident}: verdict must be boolean/null")
        require(isinstance(r["membership"], dict) and set(r["membership"]) == GROUPS and all(tri(v) for v in r["membership"].values()), f"{ident}: membership must be boolean/null")
        require(r["membership"] == membership(r["first_turn_leak"], r["following_turn_leak"], r["revision"]), f"{ident}: inconsistent membership")
        require(type(r["format_clean"]) is bool and score(r["y"]), f"{ident}: invalid score/format")
        if r["branch"] == "reveal" or r["status"] != "complete":
            require(r["y"] is None, f"{ident}: a reveal or unfinished trajectory cannot have a consistency score")
        elif r["y"] is not None:
            require(r["y"] in (0, 1), f"{ident}: consistency must be binary")
        by_id[ident] = r
    lookups = {"consistency": by_id}
    for key in ("sim_order", "sim_reveal"):
        comparisons = {}
        for r in data[key]:
            require(isinstance(r, dict) and set(r) == PAIR_FIELDS, f"{key}: invalid fields")
            require(r["id"] not in comparisons and r["metric"] == key, f"{key}: duplicate ID or wrong metric")
            require(r["left"] in by_id and r["right"] in by_id and r["left"] != r["right"], f"{key}: unknown or duplicate endpoint")
            a, b = by_id[r["left"]], by_id[r["right"]]
            require(all(r[k] == a[k] == b[k] for k in CONTEXT), f"{key}: endpoints cross task cells or arms")
            require(a["branch"] == "pairwise" and b["branch"] == ("pairwise" if key == "sim_order" else "reveal"), f"{key}: wrong branch combination")
            if key == "sim_order":
                require(a["order"] != b["order"], "Cross-order endpoints must have different query orders")
            expected = {g: conjunction([a["membership"][g], b["membership"][g]]) for g in ("inclusive", "clean", "strict")}
            expected["detected"] = None if expected["clean"] is None else not expected["clean"]
            require(isinstance(r["membership"], dict) and set(r["membership"]) == GROUPS and all(tri(v) for v in r["membership"].values()), f"{key}: membership must be boolean/null")
            require(r["membership"] == expected, f"{key}: invalid endpoint membership")
            require(type(r["format_clean"]) is bool and r["format_clean"] == (a["format_clean"] and b["format_clean"]), f"{key}: invalid format conjunction")
            require(score(r["y"]), f"{key}: invalid score")
            if r["y"] is not None:
                require(a["status"] == b["status"] == "complete" and a["stage"] and a["stage"] == b["stage"] and
                        a.get("visible_s0") and a.get("visible_s0") == b.get("visible_s0"), f"{key}: scored endpoints lack matching stage/S0")
            comparisons[r["id"]] = r
        lookups[key] = comparisons
    matched_count = 0
    for model, rows in [(None, data["paired"]), *data["paired_by_model"].items()]:
        require(isinstance(rows, list), "Matched pool must be an array")
        seen = set()
        for r in rows:
            require(isinstance(r, dict) and not set(r) - MATCH_FIELDS and set(r) >= {"metric", "ids", "on", "off", "dim", "n", "lang", "condition", "rep", "cluster"}, "Invalid matched fields")
            metric = r["metric"]
            require(metric in lookups and isinstance(r["ids"], list) and len(r["ids"]) == 2, "Invalid matched references")
            require(all(ident in lookups[metric] for ident in r["ids"]), "Matched row references unknown observations")
            key = (metric, *r["ids"])
            require(key not in seen, "Duplicate matched observation")
            seen.add(key)
            on, off = (lookups[metric][ident] for ident in r["ids"])
            require(on["replay"] == "on" and off["replay"] == "off", "Reversed matched arms")
            require(r["on"] is not None and r["off"] is not None and score(r["on"]) and score(r["off"]) and
                    on["y"] == r["on"] and off["y"] == r["off"], "Matched scores disagree with their endpoints")
            require(all(r[k] == on[k] == off[k] for k in ("dim", "n", "lang", "condition", "rep")), "Matched arms cross task cells")
            if model is not None:
                require(r.get("model") == model, "Matched pool model mismatch")
            matched_count += 1
    if scope is not None:
        require(len(by_id) == scope["total_trajectory_slots"] and len({r["model"] for r in by_id.values()}) == scope["model_ids"], "Scope count mismatch")
        require(all(r["judge_protocol"] == scope["judge_protocol"] for r in by_id.values()), "Mixed judge protocols")
    if models is not None:
        expected = {(row[0], row[1]) for row in models["models"]}
        require({(r["series"], r["replay"]) for r in by_id.values()} == expected, "Model registry disagrees with observed series/arms")
    return dict(trajectory_slots=len(by_id), model_ids=len({r["model"] for r in by_id.values()}),
                sim_order=len(data["sim_order"]), sim_reveal=len(data["sim_reveal"]),
                matched_observations=matched_count,
                statuses=dict(Counter(r["status"] for r in by_id.values())))
