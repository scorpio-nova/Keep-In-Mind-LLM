"""Preparation must remain offline and preserve the original prompt strings."""
import importlib.util
import json
from pathlib import Path
import sys
import urllib.request

import pytest

spec = importlib.util.spec_from_file_location("rejudge", Path(__file__).resolve().parents[1] / "scripts/rejudge.py")
rejudge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rejudge)


def arguments(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    (source / "s0_test.json").write_text(json.dumps(dict(id="s0_test", kind="s0", system="exact system\n", prompt="  原始 user\n")))
    return ["rejudge.py", "--inputs", str(source), "--output", str(tmp_path / "out"), "--model", "test-model",
            "--transport", "messages", "--endpoint", "https://api.example.org/v1/messages", "--max-tokens", "8192"]


def test_preparation_never_contacts_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", arguments(tmp_path))
    def forbidden(*args, **kwargs):
        raise AssertionError("An offline preparation contacted the provider")
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    rejudge.main()
    body = json.loads((tmp_path / "out/s0_test/request.json").read_text())
    assert body["system"] == "exact system\n"
    assert body["messages"][0]["content"] == "  原始 user\n"
    assert not (tmp_path / "out/s0_test/response.bin").exists()


def test_execution_requires_explicit_credential(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", arguments(tmp_path) + ["--execute"])
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        rejudge.main()
    assert not (tmp_path / "out").exists()
