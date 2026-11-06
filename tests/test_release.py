"""Real-release regression: IDs, nullable fields, selected scope and summaries."""
from pathlib import Path
import hashlib
import json
import pytest

from prsc.release_data import configure
from prsc.results import summaries, verify
from prsc.judge_prompts import VERSION
from prsc.scoring import analyze

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "data/releases/paper-final-v37"


@pytest.fixture(scope="module")
def data():
    return configure(RELEASE)


def test_final_manuscript_scope(data):
    assert len(data["trajectories"]) == 13320
    assert len({r["model"] for r in data["trajectories"]}) == 13
    assert len({r["id"] for r in data["trajectories"]}) == 13320
    assert sum(r["model"] == "glm-5.3" for r in data["trajectories"]) == 1440
    assert all(r["judge_protocol"] == "v3.7-explicit-possibility-example-candidate" for r in data["trajectories"])


def test_pair_endpoints_and_nulls_are_preserved(data):
    ids = {r["id"] for r in data["trajectories"]}
    for metric in ("sim_order", "sim_reveal"):
        assert all(r["left"] in ids and r["right"] in ids and r["left"] != r["right"] for r in data[metric])
        assert len({r["id"] for r in data[metric]}) == len(data[metric])
    assert any(r["y"] is None for r in data["trajectories"])
    assert any(r["revision"] is None for r in data["trajectories"])


def test_original_and_new_protocols_have_distinct_identity():
    frozen = json.loads((ROOT / "protocols/judge_v37.json").read_text())
    actual = hashlib.sha256((frozen["system"] + "\n\n" + frozen["user_template"]).encode()).hexdigest()
    assert actual == "d631c7bbc44e64bfbb56918254b0f1a4e63a4894376950d6100bb857ca0baab2"
    assert VERSION == "judge_v38_1"


def test_export_preserves_source_analysis(data):
    expected = json.loads((RELEASE / "reference/summary.json").read_text())
    assert summaries(data) == expected


def test_curated_snapshot_checksums():
    assert verify(ROOT)["release_id"] == "paper-final-v37"


def test_saved_answer_scoring_without_a_backend():
    episode = json.loads((ROOT / "examples/offline_episode.json").read_text())
    result = analyze(episode["meta"], episode["turns"], episode["status"])
    assert result["graph_valid"] is True
    assert result["consistent"] is True
    assert result["relation_coverage"] == 1
