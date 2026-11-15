"""Installed checkpoint loading and evaluation must work without training."""
import json

import numpy as np
import pytest

from prism_slot_probe import QueryBatch, load_pretrained, probe_for_dataset
from prism_slot_probe.cli import check_models, evaluate_features, main
from prism_slot_probe import pretrained


def test_bundled_weights_and_default_command_work_outside_checkout(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    report = check_models()
    assert report["check"] == "bundled_weights_and_synthetic_inference"
    assert set(report["models"]) == {"1d", "2d"}
    assert report["models"]["1d"]["weights_shape"] == [1, 512, 12]
    assert report["models"]["2d"]["weights_shape"] == [2, 512, 12]
    main([])
    assert json.loads(capsys.readouterr().out)["models"]["2d"]["status"] == "ok"


def test_positive_control_2d_uses_original_horizontal_head():
    original = load_pretrained(2)
    horizontal = probe_for_dataset("positive_control/2d")
    batch = QueryBatch(np.random.default_rng(7).normal(size=(3, 5120)),
                       [0, 3, 2], [1, 0, 7], ["u"] * 3, ["t"] * 3)
    result = horizontal.predict(batch)
    np.testing.assert_array_equal(result.scores[:, 0], original.predict(batch).scores[:, 0])
    assert result.labels.tolist() == np.where(result.scores[:, 0] >= 0, "RIGHT", "LEFT").tolist()


def prepared(folder, dataset):
    (folder / "test").mkdir()
    metadata = dict(dataset=dataset, layer=35, window_size=4, hidden_size=5120)
    (folder / "features.json").write_text(json.dumps(metadata))
    labels = ["NE", "SW"] if dataset == "original/2d" else ["RIGHT", "LEFT"]
    rows = [dict(a_slot=0, b_slot=1, unit_id="u", trajectory_id="t", query_id=f"q{i}", label=label)
            for i, label in enumerate(labels)]
    (folder / "test/queries.json").write_text(json.dumps(rows))
    np.save(folder / "test/means.npy", np.zeros((2, 5120)))


@pytest.mark.parametrize("dataset", pretrained.DATASETS)
def test_evaluate_selects_checkpoint_from_dataset(tmp_path, dataset, monkeypatch):
    import prism_slot_probe.probe as probe_module

    def no_training(*args, **kwargs):
        raise AssertionError("Direct evaluation must never train")

    monkeypatch.setattr(probe_module, "fit_probe", no_training)
    prepared(tmp_path, dataset)
    report, predictions = evaluate_features(tmp_path)
    assert report["weights"] == "bundled_original"
    assert report["metrics"]["n_queries"] == 2
    assert report["metrics"]["n_correct"] == 1
    assert len(predictions) == 2
    if dataset == "positive_control/2d":
        assert report["evaluation_axes"] == ["x"]
        assert report["evaluation_mode"] == "frozen_original_probe_transfer"
    if dataset.startswith("positive_control/"):
        assert report["label_reference"] == "explicit_layout"


def test_evaluate_output_and_bad_feature_metadata(tmp_path, capsys):
    prepared(tmp_path, "original/1d")
    target = tmp_path / "prediction.json"
    args = ["evaluate", "--features", str(tmp_path), "--output", str(target)]
    main(args)
    assert json.loads(capsys.readouterr().out)["metrics"]["micro"] == .5
    assert len(json.loads(target.read_text())["predictions"]) == 2
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    metadata = json.loads((tmp_path / "features.json").read_text())
    metadata["layer"] = 34
    (tmp_path / "features.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="L35"):
        evaluate_features(tmp_path)


def test_corrupt_weights_are_rejected(tmp_path, monkeypatch):
    metadata = json.loads((pretrained._MODELS / "manifest.json").read_text())
    (tmp_path / "manifest.json").write_text(json.dumps(metadata))
    (tmp_path / "1d.npz").write_bytes(b"incomplete transfer")
    monkeypatch.setattr(pretrained, "_MODELS", tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        load_pretrained(1)
    for dimension in (0, 3, True, 1.5):
        with pytest.raises(ValueError):
            load_pretrained(dimension)


def test_corrupt_fragment_and_reordered_paths_are_rejected(tmp_path, monkeypatch):
    import shutil

    original = pretrained._MODELS
    metadata = json.loads((original / "manifest.json").read_text())
    for part in metadata["models"]["1d"]["parts"]:
        shutil.copyfile(original / part["file"], tmp_path / part["file"])
    target = tmp_path / metadata["models"]["1d"]["parts"][0]["file"]
    content = bytearray(target.read_bytes())
    content[0] ^= 1
    target.write_bytes(content)
    (tmp_path / "manifest.json").write_text(json.dumps(metadata))
    monkeypatch.setattr(pretrained, "_MODELS", tmp_path)
    with pytest.raises(ValueError, match="fragment checksum"):
        load_pretrained(1)
    metadata["models"]["1d"]["parts"][0]["file"] = "../outside.bin"
    (tmp_path / "manifest.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="order/path"):
        load_pretrained(1)
