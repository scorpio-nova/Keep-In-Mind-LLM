import hashlib
import json
from pathlib import Path
import pytest

from prsc.cli import main
from prsc.protocol import prepare

ROOT = Path(__file__).resolve().parents[1]
GRID = ROOT / "protocols/task_grid.json"


def test_plan_preserves_frozen_text_and_one_s0_across_arms():
    grid = json.loads(GRID.read_text())
    unit = grid["units"][0]
    planned = prepare(grid, [unit["id"]], ["off", "on"])
    assert planned["required_initializations"] == 1
    assert planned["planned_trajectory_slots"] == 10
    assert planned["units"][0]["initial_prompt"] == unit["initial_prompt"]
    assert planned["units"][0]["branches"] == unit["branches"]
    assert planned["units"][0]["initialization_identity"] == unit["id"]


def test_unknown_units_and_ambiguous_replay_are_rejected():
    grid = json.loads(GRID.read_text())
    with pytest.raises(ValueError):
        prepare(grid, ["not-a-unit"], ["on"])
    with pytest.raises(ValueError):
        prepare(grid, [grid["units"][0]["id"]], ["on", "na"])


def test_offline_commands_preserve_inputs_and_refuse_overwrite(tmp_path):
    original = hashlib.sha256(GRID.read_bytes()).hexdigest()
    ident = json.loads(GRID.read_text())["units"][0]["id"]
    plan = tmp_path / "plan.json"
    assert main(["prepare", "--grid", str(GRID), "--unit", ident, "--arms", "on", "off", "--output", str(plan)]) == 0
    with pytest.raises(FileExistsError):
        main(["prepare", "--grid", str(GRID), "--unit", ident, "--arms", "on", "--output", str(plan)])
    result = tmp_path / "score.json"
    assert main(["score", "--episode", str(ROOT / "examples/offline_episode.json"), "--output", str(result)]) == 0
    assert json.loads(result.read_text())["consistent"] is True
    assert hashlib.sha256(GRID.read_bytes()).hexdigest() == original
