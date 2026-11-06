from __future__ import annotations

import random
from collections import defaultdict
from itertools import combinations


def generate_directed_pairs(objects: list[str]) -> list[tuple[str, str]]:
    """Generate all C(N,2) pairs with direction fixed by lexicographic order."""
    return list(combinations(sorted(objects), 2))


def _interleaved_schedule(
    pairs: list[tuple[str, str]], rng: random.Random
) -> list[tuple[str, str]]:
    """Greedy schedule: pick the pair whose objects have appeared least so far."""
    counts: dict[str, int] = defaultdict(int)
    remaining = pairs.copy()
    rng.shuffle(remaining)
    result: list[tuple[str, str]] = []

    while remaining:
        best_idx = 0
        best_score = float("inf")
        for i, (a, b) in enumerate(remaining):
            score = counts[a] + counts[b]
            if score < best_score:
                best_score = score
                best_idx = i
        chosen = remaining.pop(best_idx)
        result.append(chosen)
        counts[chosen[0]] += 1
        counts[chosen[1]] += 1

    return result


def make_query_orders(
    pairs: list[tuple[str, str]], rng: random.Random
) -> dict[str, list[tuple[str, str]]]:
    """Generate four query orderings from the same set of directed pairs."""
    objects = sorted({o for p in pairs for o in p})

    random_order = pairs.copy()
    rng.shuffle(random_order)

    reverse_order = list(reversed(random_order))

    anchor = objects[0]
    anchor_pairs = [p for p in pairs if anchor in p]
    non_anchor = [p for p in pairs if anchor not in p]
    rng.shuffle(anchor_pairs)
    rng.shuffle(non_anchor)
    anchor_first_order = anchor_pairs + non_anchor

    interleaved_order = _interleaved_schedule(pairs, rng)

    return {
        "random": random_order,
        "reverse": reverse_order,
        "anchor_first": anchor_first_order,
        "interleaved": interleaved_order,
    }


def make_market_query_orders(
    pairs: list[tuple[str, str]], rng: random.Random
) -> dict[str, list[tuple[str, str, str]]]:
    """
    Market queries ask each pair on both axes (position, price). Items are
    (axis, object_a, object_b); the four orderings shuffle these mixed items so
    that interleaving of the two attributes itself varies across branches
    (e.g. 'all price first' vs. 'alternating').
    """
    items: list[tuple[str, str, str]] = [
        (axis, a, b) for (a, b) in pairs for axis in ("position", "price")
    ]
    objects = sorted({o for p in pairs for o in p})

    random_order = items.copy()
    rng.shuffle(random_order)

    reverse_order = list(reversed(random_order))

    anchor = objects[0]
    anchor_items = [it for it in items if anchor in (it[1], it[2])]
    non_anchor = [it for it in items if anchor not in (it[1], it[2])]
    rng.shuffle(anchor_items)
    rng.shuffle(non_anchor)
    anchor_first_order = anchor_items + non_anchor

    interleaved_order = _interleaved_market_schedule(items, rng)

    return {
        "random": random_order,
        "reverse": reverse_order,
        "anchor_first": anchor_first_order,
        "interleaved": interleaved_order,
    }


def _interleaved_market_schedule(
    items: list[tuple[str, str, str]], rng: random.Random
) -> list[tuple[str, str, str]]:
    """Greedy schedule spreading objects out (axis ignored for the score)."""
    counts: dict[str, int] = defaultdict(int)
    remaining = items.copy()
    rng.shuffle(remaining)
    result: list[tuple[str, str, str]] = []

    while remaining:
        best_idx = 0
        best_score = float("inf")
        for i, (_axis, a, b) in enumerate(remaining):
            score = counts[a] + counts[b]
            if score < best_score:
                best_score = score
                best_idx = i
        chosen = remaining.pop(best_idx)
        result.append(chosen)
        counts[chosen[1]] += 1
        counts[chosen[2]] += 1

    return result


# --------------------------------------------------------------------------
# Classroom scenario: seat 2D queries (C(N,2) pairs) + role queries (N items).
# Items are (qtype, object_a, object_b) where qtype in {"seat", "role"}.
# For role queries, object_b is "".
# --------------------------------------------------------------------------

def make_classroom_query_orders(
    pairs: list[tuple[str, str]], objects: list[str], rng: random.Random
) -> dict[str, list[tuple[str, str, str]]]:
    """
    Generate four query orderings mixing seat-pair and role queries.
    pairs: C(N,2) directed pairs (for seat queries).
    objects: all N objects (for role queries).
    """
    seat_items: list[tuple[str, str, str]] = [("seat", a, b) for a, b in pairs]
    role_items: list[tuple[str, str, str]] = [("role", obj, "") for obj in objects]
    items = seat_items + role_items

    random_order = items.copy()
    rng.shuffle(random_order)

    reverse_order = list(reversed(random_order))

    anchor = objects[0]
    anchor_items = [
        it for it in items
        if anchor in (it[1], it[2]) or (it[0] == "role" and it[1] == anchor)
    ]
    non_anchor = [it for it in items if it not in anchor_items]
    rng.shuffle(anchor_items)
    rng.shuffle(non_anchor)
    anchor_first_order = anchor_items + non_anchor

    interleaved_order = _interleaved_classroom_schedule(items, rng)

    return {
        "random": random_order,
        "reverse": reverse_order,
        "anchor_first": anchor_first_order,
        "interleaved": interleaved_order,
    }


def _interleaved_classroom_schedule(
    items: list[tuple[str, str, str]], rng: random.Random
) -> list[tuple[str, str, str]]:
    """Greedy schedule spreading objects out; role queries count object once."""
    counts: dict[str, int] = defaultdict(int)
    remaining = items.copy()
    rng.shuffle(remaining)
    result: list[tuple[str, str, str]] = []

    while remaining:
        best_idx = 0
        best_score = float("inf")
        for i, (qtype, a, b) in enumerate(remaining):
            if qtype == "role":
                score = counts[a]
            else:
                score = counts[a] + counts[b]
            if score < best_score:
                best_score = score
                best_idx = i
        chosen = remaining.pop(best_idx)
        result.append(chosen)
        counts[chosen[1]] += 1
        if chosen[0] == "seat":
            counts[chosen[2]] += 1

    return result
