"""MiMo judge configuration and process-local endpoint credentials."""
import json
import os
from pathlib import Path

from src.config import ModelSpec

JUDGE_MODELS = {
    "mimo-v2.5-pro": ModelSpec(
        id="mimo-v2.5-pro", provider="mimorouter", temperature=0, thinking_budget=None,
    ),
}


def load_claude_code_env() -> None:
    """Prefer explicit environment; never persist or print credentials."""
    if os.environ.get("ANTHROPIC_BASE_URL") and (
        os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY")
    ):
        return
    settings_path = Path.home() / ".claude" / "settings.json"
    if not settings_path.exists():
        return
    configured = json.loads(settings_path.read_text()).get("env", {})
    for name in ("ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY"):
        value = configured.get(name)
        if value and not os.environ.get(name):
            os.environ[name] = str(value)
