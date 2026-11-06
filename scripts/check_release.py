"""Audit structural JSON Schema and cross-row numeric contracts (audit extra)."""
from pathlib import Path
import argparse
import json

from prsc.release_data import configure
from prsc.validation import validate

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--release", type=Path, required=True)
parser.add_argument("--schema", type=Path, default=Path(__file__).resolve().parents[1] / "data/observations.schema.json")
args = parser.parse_args()
try:
    from jsonschema import Draft202012Validator
except ImportError:
    parser.error("Install the audit extra to check JSON Schema; prsc validate needs no extra")
schema = json.loads(args.schema.read_text())
Draft202012Validator.check_schema(schema)
data = configure(args.release)
Draft202012Validator(schema).validate(data)
print(json.dumps({"structural_schema": "passed", **validate(data)}, indent=2))
