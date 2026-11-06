"""Explicit data roots; never discover the private parent workspace."""
from pathlib import Path
import gzip
import json

OUT = Path("artifacts/figures")
MODELS = []
NS = []
GROUPS = ["inclusive", "clean", "detected", "strict"]
_DATA = None


def _reject_constant(value):
    raise ValueError("Non-finite JSON constant: " + value)


def configure(directory):
    global _DATA
    directory = Path(directory)
    with gzip.open(directory / "observations.json.gz", "rt", encoding="utf-8") as stream:
        data = json.load(stream, parse_constant=_reject_constant)
    config = json.loads((directory / "models.json").read_text())
    scope = json.loads((directory / "scope.json").read_text())
    from .validation import validate
    validate(data, scope, config)
    _DATA = data
    MODELS[:] = [tuple(model) for model in config["models"]]
    NS[:] = config["n_values"]
    GROUPS[:] = config["groups"]
    return _DATA


def load():
    if _DATA is None:
        raise RuntimeError("Configure a release directory before requesting observations")
    return _DATA
