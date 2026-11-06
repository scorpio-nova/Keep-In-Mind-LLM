from __future__ import annotations

import random

# Short common names — each is a single BPE token on Claude / DeepSeek / GLM.
_NAME_POOL = [
    "Amy", "Ann", "Ava", "Ben", "Dan", "Dot", "Eli", "Eve",
    "Gus", "Hal", "Ian", "Ivy", "Jay", "Kay", "Kim", "Leo",
    "Mae", "Max", "Mia", "Ned", "Pat", "Ray", "Rex", "Roy",
    "Sam", "Sue", "Tim", "Tom", "Van", "Zoe",
]


def generate_object_codes(n: int, rng: random.Random) -> list[str]:
    """Sample n unique short names from the pool."""
    return sorted(rng.sample(_NAME_POOL, n))
