#!/usr/bin/env python3
"""Build presentation-only configuration groups and file:// data wrappers."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIS = ROOT / "visualization"
FIELDS = (
    "provider", "temperature", "seed", "thinking_budget", "reasoning_effort",
    "model_revision", "backend", "recurrent_steps", "max_tokens", "max_tokens_policy",
    "context_length", "max_model_len", "top_p", "top_k", "min_p", "do_sample",
    "repetition_penalty", "presence_penalty", "frequency_penalty", "dtype",
    "prompt_format", "configuration_sha256", "inference_profile_sha256",
    "reasoning_channel", "latent_state_replayed", "native_prefix_query_turns",
    "generation_policy", "dead_loop_policy",
)


def literal(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def json_wrapper(key, content):
    json.loads(content)
    return "window.__prscBundleJSON(" + literal(key) + "," + literal(content) + ");\n"


def write_generated(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def configuration(row, meta, profile=None):
    # Missing historical values are not proof of equality across independent runs.
    settings = {key: meta.get(key, "unknown") for key in FIELDS}
    if profile:
        # The GLM composite already has a source-by-source client-settings audit.
        # Fill only those documented fields; conflicting observations fail closed.
        for field, value in profile["values"].items():
            if field in meta and meta[field] != value:
                raise ValueError(f"{row['id']}: {field} conflicts with the audited profile")
            settings[field] = value
        if settings["prompt_format"] in (None, "unknown"):
            settings["prompt_format"] = "API; source prompts audited"
        settings["profile_evidence"] = profile["evidence"]
        settings["limitation"] = "API server revision is not pinned across dates"
    settings.update(model=row["model"], replay=row.get("replay"),
                    lifecycle=row.get("lifecycle", "active"))
    required = ("temperature", "seed", "model_revision", "backend", "configuration_sha256")
    fixed_budget = isinstance(meta.get("max_tokens"), int) and meta["max_tokens"] > 0
    dynamic_budget = (meta.get("max_tokens_policy") == "context_limit_minus_prompt_tokens"
                      and isinstance(meta.get("context_length"), int) and meta["context_length"] > 0)
    complete = all(key in meta and meta[key] is not None for key in required) and (fixed_budget or dynamic_budget)
    if not complete:
        settings["unverified_source"] = [row.get("series", row["model"]), row.get("cohort"),
                                         row.get("source_batch"), row.get("source_experiment"),
                                         row.get("inference_stage")]
    key = "G" + hashlib.sha256(literal(settings).encode()).hexdigest()[:12]
    return key, settings, complete


def build(vis=VIS):
    index_text = (vis / "cases/data/index.json").read_bytes().decode("utf-8")
    rows = json.loads(index_text)["records"]
    glm_path = ROOT / "experiments/glm52_720_preserved_20260911/manifest.json"
    glm = json.loads(glm_path.read_text())["settings"] if glm_path.exists() else None
    glm_profile = dict(values={key: glm[key] for key in ("temperature", "max_tokens", "reasoning_effort", "do_sample")},
                       evidence=str(glm_path.relative_to(ROOT))) if glm else None
    if glm_profile:
        glm_profile["values"].update(seed=glm["model_seed"], thinking_clear_setting=glm["thinking"]["clear_thinking"])
    groups, membership = {}, {}
    for row in rows:
        detail = json.loads((vis / "cases/data/cases" / (row["id"] + ".json")).read_text())
        profile = glm_profile if row.get("source_batch") == "glm52_preserved_720" else None
        key, settings, verified = configuration(row, detail.get("meta", {}), profile)
        info = groups.setdefault(key, dict(settings=settings, verified=verified, count=0, sources=Counter()))
        info["count"] += 1
        source = " / ".join(str(v) for v in (
            row.get("source_experiment") or row.get("source_batch") or row.get("cohort"),
            row.get("inference_stage"), row.get("origin_batch")) if v)
        info["sources"][source] += 1
        membership[row["id"]] = key
    result = dict(index_sha256=hashlib.sha256(index_text.encode()).hexdigest(),
                  total=len(rows), active=sum(r.get("lifecycle") != "archived" for r in rows),
                  groups=groups, membership=membership)
    write_generated(vis / "generation_groups.js", "window.DASHBOARD_GROUPS=" + literal(result) + ";\n")
    return result


def build_offline(vis=VIS):
    from scripts.package_case_dashboard import OFFLINE_FETCH
    write_generated(vis / "offline_fetch.js", OFFLINE_FETCH)
    paths = [vis / "cases/case_numbers.json", vis / "cases/data/index.json", vis / "cases/data/orderings.json",
             vis / "cases/unified_judge_summary.json"]
    index = json.loads((vis / "cases/data/index.json").read_text())
    paths.extend(vis / "cases/data/cases" / (r["id"] + ".json") for r in index["records"])
    for path in paths:
        write_generated(path.with_suffix(path.suffix + ".js"), json_wrapper(path.relative_to(vis).as_posix(), path.read_bytes().decode("utf-8")))


def publish_view(vis=VIS):
    result = build(vis)
    build_offline(vis)
    render_overview(vis)
    print(json.dumps({"total": result["total"], "active": result["active"], "configurations": len(result["groups"])}))


def render_overview(vis=VIS):
    main = json.loads((ROOT / "experiments/recurrent720_20260908/dashboard_data.json").read_text())
    template = (vis / "dashboard_template.html").read_text()
    assert template.count("__DATA__") == 1
    write_generated(vis / "index.html", template.replace("__DATA__", literal(main).replace("</", "<\\/")))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    publish_view()
