"""CPU-only synthetic demonstration; these are not PRISM experiment results."""
import json
from pathlib import Path
import tempfile

import numpy as np

from prism_slot_probe import (
    SlotProbe, evaluate, fit_probe, gradient_basis, load_dataset, validate_splits,
)


def write_dataset(folder, name, rng, oracle, n_units):
    dimension, rank, n_slots = oracle.shape
    means = rng.normal(size=(n_units * 48, 8))
    rows = []
    for i, mean in enumerate(means):
        a, b = rng.choice(n_slots, 2, replace=False).tolist()
        score = np.array([mean[:rank] @ (head[:, a] - head[:, b]) for head in oracle])
        label = ("RIGHT" if score[0] >= 0 else "LEFT") if dimension == 1 else (
            ("N" if score[1] >= 0 else "S") + ("E" if score[0] >= 0 else "W"))
        rows.append(dict(unit_id=f"{name}-u{i // 48}", trajectory_id=f"{name}-t{i // 24}",
                         a_slot=a, b_slot=b, label=label))
    np.save(folder / f"{name}.npy", means)
    (folder / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    return load_dataset(folder / f"{name}.npy", folder / f"{name}.json")


def main():
    results = {}
    with tempfile.TemporaryDirectory(prefix="prism-slot-demo-") as tmp:
        folder = Path(tmp)
        for dimension in (1, 2):
            rng = np.random.default_rng(2026 + dimension)
            oracle = rng.normal(size=(dimension, 4, 3))
            train = write_dataset(folder, "train", rng, oracle, n_units=8)
            test = write_dataset(folder, "test", rng, oracle, n_units=4)
            validate_splits(train=train, test=test)

            # Mock training gradients. Real callers supply gradients from their
            # frozen backbone, or supply an already constructed training-only U.
            gradients = np.zeros((dimension, len(train.hidden_means), 8))
            gradients[:, :, :4] = rng.normal(size=(dimension, len(train.hidden_means), 4))
            basis = gradient_basis(gradients, train.unit_ids, rank=4)
            probe = fit_probe(train, basis, dimension=dimension, n_slots=3)
            path = folder / f"probe_{dimension}d.npz"
            probe.save(path)
            restored = SlotProbe.load(path)
            prediction = restored.predict(test)
            np.testing.assert_allclose(prediction.scores, probe.predict(test).scores)
            results[f"synthetic_{dimension}d"] = evaluate(test, prediction)
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
