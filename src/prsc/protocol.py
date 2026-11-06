"""Offline task-plan preparation using exact frozen unit text, never inference."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def prepare(grid, unit_ids, arms):
    if not arms or len(set(arms)) != len(arms) or any(arm not in ("on", "off", "na") for arm in arms):
        raise ValueError("Arms must be distinct on/off or na")
    if "na" in arms and len(arms) != 1:
        raise ValueError("na cannot be combined with replay arms")
    if not unit_ids or len(set(unit_ids)) != len(unit_ids):
        raise ValueError("Specify distinct frozen unit IDs")
    by_id = {unit["id"]: unit for unit in grid["units"]}
    if len(by_id) != len(grid["units"]):
        raise ValueError("Duplicate frozen unit ID")
    if set(unit_ids) - set(by_id):
        raise ValueError("Unknown unit IDs: " + ", ".join(sorted(set(unit_ids) - set(by_id))))
    units = []
    slots = 0
    for ident in unit_ids:
        unit = deepcopy(by_id[ident])
        names = [b["name"] for b in unit["branches"]]
        if len(names) != 5 or set(names) != {"reveal", "random", "reverse", "anchor_first", "interleaved"}:
            raise ValueError("Frozen unit must contain reveal plus four query orders")
        unit["arms"] = list(arms)
        unit["initialization_identity"] = ident
        slots += len(unit["branches"]) * len(arms)
        units.append(unit)
    return dict(schema_version=1, mode="offline_plan_only", source_grid_sha256=grid["grid_sha256"],
                selected_units_sha256=canonical_hash([by_id[ident] for ident in unit_ids]),
                required_initializations=len(units), planned_trajectory_slots=slots,
                policy="Generate and save one real S0 per unit, then fork every branch/arm; never regenerate S0 for an arm.",
                units=units)


def write_new_json(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)
