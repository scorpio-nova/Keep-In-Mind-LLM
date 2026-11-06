from copy import deepcopy
from pathlib import Path
import pytest

from prsc.release_data import configure
from prsc.validation import validate

RELEASE = Path(__file__).resolve().parents[1] / "data/releases/paper-final-v37"


@pytest.fixture(scope="module")
def data():
    return configure(RELEASE)


def test_all_numeric_relations_validate(data):
    summary = validate(data)
    assert (summary["trajectory_slots"], summary["sim_order"], summary["sim_reveal"], summary["matched_observations"]) == (13320, 15984, 10656, 3221)


@pytest.mark.parametrize("corruption", ["private_text", "null_as_false", "mixed_arm", "reversed_matched", "nan_score", "duplicate_id"])
def test_corrupted_release_is_rejected(data, corruption):
    broken = deepcopy(data)
    if corruption == "private_text":
        broken["trajectories"][0]["raw_payload"] = {"content": "must not be in numeric release"}
    elif corruption == "null_as_false":
        row = next(r for r in broken["trajectories"] if r["membership"]["strict"] is None)
        row["membership"]["strict"] = False
    elif corruption == "mixed_arm":
        broken["sim_order"][0]["replay"] = "off" if broken["sim_order"][0]["replay"] != "off" else "on"
    elif corruption == "reversed_matched":
        broken["paired"][0]["ids"].reverse()
    elif corruption == "nan_score":
        broken["trajectories"][0]["y"] = float("nan")
    else:
        broken["trajectories"].append(deepcopy(broken["trajectories"][0]))
    with pytest.raises(ValueError):
        validate(broken)
