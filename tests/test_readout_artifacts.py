"""Portable artifacts and user-facing CLI checks, without GPU dependencies."""
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from prism_readout.artifacts import export_bundle, load_bundle, load_pretrained
from prism_readout.cli import main
from prism_readout.reader import RelationReadout


def make_reader(dimension=2):
    rng = np.random.default_rng(17)
    return RelationReadout(
        rng.normal(size=(5, 3)), rng.normal(size=(dimension, 3, 12)),
        layer=35, window_size=4, model_id="test-reader",
        source={"kind": "test", "backbone": "test-backbone"},
    )


@pytest.mark.parametrize("dimension", [1, 2])
def test_bundle_roundtrip_is_portable_and_exact(tmp_path, dimension):
    reader = make_reader(dimension)
    original = export_bundle(reader, tmp_path / "source" / "bundle")
    moved = tmp_path / "new-machine" / "bundle"
    moved.parent.mkdir()
    shutil.move(str(original), moved)
    shutil.rmtree(tmp_path / "source")
    loaded = load_bundle(moved)
    hidden = np.arange(10, dtype=np.float64).reshape(2, 5) / 7
    before = reader.read_means(hidden, [1, 4], [6, 0])
    after = loaded.read_means(hidden, [1, 4], [6, 0])
    np.testing.assert_array_equal(after.scores, before.scores)
    np.testing.assert_array_equal(after.labels, before.labels)
    assert loaded.model_id == reader.model_id
    assert loaded.source == reader.source
    assert set(path.name for path in moved.iterdir()) == {"metadata.json", "basis.npy", "weights.npy"}
    assert str(tmp_path) not in (moved / "metadata.json").read_text()


def test_export_refuses_existing_directory(tmp_path):
    bundle = export_bundle(make_reader(), tmp_path / "bundle")
    before = (bundle / "metadata.json").read_bytes()
    with pytest.raises(FileExistsError):
        export_bundle(make_reader(), bundle)
    assert (bundle / "metadata.json").read_bytes() == before


@pytest.mark.parametrize("name", ["basis", "weights"])
def test_bundle_rejects_corrupt_arrays(tmp_path, name):
    bundle = export_bundle(make_reader(), tmp_path / "bundle")
    path = bundle / f"{name}.npy"
    content = bytearray(path.read_bytes())
    content[-1] ^= 1
    path.write_bytes(content)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_bundle(bundle)


@pytest.mark.parametrize("change", ["shape", "path", "version", "nonfinite"])
def test_bundle_rejects_invalid_metadata(tmp_path, change):
    bundle = export_bundle(make_reader(), tmp_path / "bundle")
    path = bundle / "metadata.json"
    metadata = json.loads(path.read_text())
    if change == "shape":
        metadata["rank"] += 1
    elif change == "path":
        metadata["files"]["basis"]["path"] = "../basis.npy"
    elif change == "version":
        metadata["version"] = True
    else:
        metadata["source"]["invalid"] = float("nan")
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        load_bundle(bundle)


def test_bundle_rejects_external_symlink(tmp_path):
    bundle = export_bundle(make_reader(), tmp_path / "bundle")
    (bundle / "basis.npy").rename(tmp_path / "elsewhere.npy")
    (bundle / "basis.npy").symlink_to(tmp_path / "elsewhere.npy")
    with pytest.raises(ValueError, match="symlink"):
        load_bundle(bundle)


@pytest.mark.parametrize("input_kind", ["sequence", "windows", "means"])
def test_cli_predictions_keep_slots_and_query_ids(tmp_path, input_kind):
    reader = make_reader()
    bundle = export_bundle(reader, tmp_path / "bundle")
    window = np.arange(20, dtype=np.float32).reshape(1, 4, 5) / 10
    hidden = {"sequence": window[0], "windows": window, "means": window.mean(axis=1)}[input_kind]
    np.save(tmp_path / "hidden.npy", hidden)
    row = {"a_slot": 7, "b_slot": 2, "query_id": {"id": "保留标识"}, "answer_position": 14}
    (tmp_path / "queries.json").write_text(json.dumps([row]))
    output = tmp_path / "predictions.json"
    arguments = ["predict", "--bundle", str(bundle), "--hidden", str(tmp_path / "hidden.npy"),
                 "--queries", str(tmp_path / "queries.json"), "--input-kind", input_kind, "--output", str(output)]
    if input_kind == "sequence":
        arguments.extend(["--hidden-offset", "10"])
    assert main(arguments) == 0
    result = json.loads(output.read_text())[0]
    expected = reader.read_windows(window, [7], [2])
    # Float32 means supplied by a caller may round differently from float64
    # averaging performed by the reader for full windows.
    np.testing.assert_allclose([result["score_x"], result["score_y"]], expected.scores[0], rtol=1e-6, atol=1e-6)
    assert result["prediction"] == str(expected.labels[0])
    assert (result["a_slot"], result["b_slot"]) == (7, 2)
    assert result["query_id"] == row["query_id"]
    with pytest.raises(SystemExit) as failure:
        main(arguments)
    assert failure.value.code == 2


@pytest.mark.parametrize("bad_queries", [{"a_slot": 0}, [{"a_slot": True, "b_slot": 1}], [{"a_slot": 0}]])
def test_cli_bad_queries_leave_no_output(tmp_path, bad_queries, capsys):
    bundle = export_bundle(make_reader(), tmp_path / "bundle")
    np.save(tmp_path / "hidden.npy", np.zeros((1, 5)))
    (tmp_path / "queries.json").write_text(json.dumps(bad_queries))
    output = tmp_path / "output.json"
    with pytest.raises(SystemExit) as failure:
        main(["predict", "--bundle", str(bundle), "--hidden", str(tmp_path / "hidden.npy"),
              "--queries", str(tmp_path / "queries.json"), "--input-kind", "means", "--output", str(output)])
    assert failure.value.code == 2
    assert "error:" in capsys.readouterr().err
    assert not output.exists()


def test_pretrained_missing_root_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="exported bundle"):
        load_pretrained(1, tmp_path)
    for bad in (0, 3, True, 1.0):
        with pytest.raises(ValueError):
            load_pretrained(bad, tmp_path)
