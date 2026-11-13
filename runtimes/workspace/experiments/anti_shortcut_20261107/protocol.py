"""Versioned query orientation and scoring, independent of historical protocols."""
from __future__ import annotations

from itertools import combinations
import random

from src.analysis import consistent

VERSION = 'anti_shortcut_v1'
INVERSE = dict(LEFT='RIGHT', RIGHT='LEFT', NW='SE', NE='SW', SW='NE', SE='NW')


def orient_pairs(objects: list[str], seed: int) -> list[tuple[str, str]]:
    """Every N>=3 query map contains a directed triangle; balance remaining flips."""
    names = sorted(objects)
    if len(set(names)) != len(names) or len(names) < 2:
        raise ValueError('Require at least two unique object names')
    pairs = list(combinations(names, 2))
    if len(names) == 2:
        return pairs  # Explicit trivial floor, outside anti-shortcut claims.
    rng = random.Random(seed)
    u, v, w = rng.sample(names, 3)
    triangle = [(u, v), (v, w), (w, u)]
    mapping = {tuple(sorted(p)): p for p in triangle}
    remaining = [p for p in pairs if p not in mapping]
    rng.shuffle(remaining)
    fixed_forward = sum(a < b for a, b in triangle)
    feasible = [target for target in {len(pairs) // 2, (len(pairs) + 1) // 2}
                if 0 <= target - fixed_forward <= len(remaining)]
    target_forward = rng.choice(sorted(feasible))
    need_forward = target_forward - fixed_forward
    assert 0 <= need_forward <= len(remaining)
    for i, p in enumerate(remaining):
        mapping[p] = p if i < need_forward else p[::-1]
    result = [mapping[p] for p in pairs]
    assert not consistent([(a, b, 'LEFT') for a, b in result], 1)
    return result


def normalize(edges, objects, dim):
    expected = set(combinations(sorted(objects), 2))
    allowed = {'LEFT', 'RIGHT'} if dim == 1 else {'NW', 'NE', 'SW', 'SE'}
    out = {}
    for a, b, label in edges:
        key = tuple(sorted((a, b)))
        if key not in expected or key in out or label not in allowed:
            raise ValueError('Invalid, extra or repeated relation')
        out[key] = label if a < b else INVERSE[label]
    if out.keys() != expected:
        raise ValueError('Incomplete pair coverage')
    return out


def score(edges, objects, dim):
    """C and nontrivial adherence are separate; incomplete answers are unknown."""
    try:
        labels = normalize(edges, objects, dim)
    except ValueError:
        return dict(valid=False, consistent=None, nontrivial=None, success=None)
    c = consistent([(a, b, v) for (a, b), v in labels.items()], dim)
    if len(objects) <= 2:
        return dict(valid=True, consistent=c, nontrivial=None, success=None)
    vals = list(labels.values())
    x = [v == 'LEFT' if dim == 1 else v in ('NW', 'SW') for v in vals]
    trivial = len(set(x)) == 1
    if dim == 2:
        y = [v in ('SW', 'SE') for v in vals]
        trivial |= (len(set(y)) == 1 or x == y or all(a != b for a, b in zip(x, y)))
    # A full tournament is a unique order when acyclic; these exact patterns
    # then equal the forbidden alphabetical/reverse or identical/reverse axes.
    return dict(valid=True, consistent=c, nontrivial=not trivial if c else None,
                success=bool(c and not trivial))


def agreement(left, right, objects, dim):
    a, b = normalize(left, objects, dim), normalize(right, objects, dim)
    return sum(a[k] == b[k] for k in a) / len(a)


def max_output_tokens(context_limit: int, input_tokens: int) -> int:
    if not 0 <= input_tokens < context_limit:
        raise ValueError('No space for generation; input must not be truncated')
    return context_limit - input_tokens
