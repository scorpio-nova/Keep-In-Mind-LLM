"""Explicit data roots; never discover the private parent workspace."""
from pathlib import Path
import gzip
import json

OUT = Path("artifacts/figures")
MODELS = []
NS = []
GROUPS = ["inclusive", "clean", "detected", "strict"]
_DATA = None


def configure(directory):
    global _DATA
    directory = Path(directory)
    with gzip.open(directory / "observations.json.gz", "rt", encoding="utf-8") as stream:
        _DATA = json.load(stream)
    config = json.loads((directory / "models.json").read_text())
    MODELS[:] = [tuple(model) for model in config["models"]]
    NS[:] = config["n_values"]
    GROUPS[:] = config["groups"]
    return _DATA


def load():
    if _DATA is None:
        raise RuntimeError("Configure a release directory before requesting observations")
    return _DATA
