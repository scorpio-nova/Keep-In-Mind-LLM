"""Check rebuilt support against the frozen final-paper CSVs."""
from pathlib import Path
import argparse
import csv
import math

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
parser.add_argument("--reference", type=Path, default=Path("data/releases/paper-final-v37/reference"))
args = parser.parse_args()
count = 0
for name in ("figure3_strict_support.csv", "figure4_replay_support.csv"):
    def read(path):
        with path.open() as stream:
            return list(csv.DictReader(stream))
    actual, expected = read(args.directory / name), read(args.reference / name)
    assert len(actual) == len(expected), name
    for i, (left, right) in enumerate(zip(actual, expected)):
        assert set(left) == set(right), (name, i)
        for key in left:
            if left[key] == right[key]:
                continue
            try:
                assert math.isclose(float(left[key]), float(right[key]), abs_tol=1e-12, rel_tol=0), (name, i, key)
            except ValueError:
                raise AssertionError((name, i, key, left[key], right[key]))
        count += 1
print(f"Verified {count} final-paper support rows")
