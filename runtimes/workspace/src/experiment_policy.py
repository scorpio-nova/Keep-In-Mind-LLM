"""Prospective inclusion decisions; frozen source records remain immutable."""

EXCLUDED_MODELS = {
    "claude-opus-4-8": {
        "status": "archived",
        "decision_date": "2026-09-25",
        "reason": "Excluded by user: temperature and inference seed cannot be controlled to match the experiment settings.",
    },
}


def apply_exclusions(rows, audit):
    audit.setdefault("model_disposition", {}).update(EXCLUDED_MODELS)
    for row in rows:
        if row["model"] in EXCLUDED_MODELS:
            row["lifecycle"] = "archived"
            row["exclusion_reason"] = EXCLUDED_MODELS[row["model"]]["reason"]
    for info in audit.get("series_meta", {}).values():
        if info.get("model") in EXCLUDED_MODELS:
            info["archived"] = True
