#!/usr/bin/env python3
"""Export the saved dashboards as a standalone, file://-compatible ZIP."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
from html import escape
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit, urlunsplit
import zipfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUN = ROOT / "experiments/recurrent720_20260908"
VISUALIZATION = ROOT / "visualization"
CASE = VISUALIZATION / "cases"
CASE_NAME = "cases"
EXPECTED_SCOPE = (12600, 12600, 13)
JUDGE_PROMPT = ROOT / "experiments/judge_v37_20260911/PROMPT.md"
CANONICAL_DOCUMENTS = {
    ROOT / "experiments/judge_v37_20260911/PROMPT.md": "prompts/judge_v37.md",
    ROOT / "experiments/judge_v37_20260911/README.md": "docs/judge_v37_scope.md",
    RUN / "api_reference_20260911/README.md": "docs/api_reference.md",
    ROOT / "experiments/glm52_720_preserved_20260911/README.md": "docs/glm52_completion.md",
    ROOT / "experiments/judge_topup_v37_20260912/README.md": "docs/judge_topup_v37.md",
    ROOT / "experiments/judge_qwen_v37_20260916/README.md": "docs/judge_qwen_v37.md",
    ROOT / "docs/EXPERIMENT_PROTOCOL.md": "docs/experiment_protocol.md",
    ROOT / "docs/MODEL_ADAPTATION.md": "docs/model_adaptation.md",
}
DOCUMENT_ALIASES = {
    ROOT / "src/judge_prompts.py": JUDGE_PROMPT,
    CASE / "unified_judge_plan.md": ROOT / "experiments/judge_v37_20260911/README.md",
    VISUALIZATION / "api_reference_20260911/README.md": RUN / "api_reference_20260911/README.md",
}
# Explicit display assets only; never discover raw payloads or credentials by glob.
CASE_ATTACHMENTS = (
    "README.md", "CASE_TYPES.md", "VALIDATION.md",
    "acknowledgement_report.csv", "acknowledgement_report.json",
    "api_audit.json", "audit.json",
    "context_budget_audit.csv", "context_budget_rerun_candidates.csv",
    "evaluation_distribution.csv", "evaluation_distribution_all.csv",
    "json_extraction_report.json", "reference_audit.json",
    "topup_publication.json", "topup_replacements.json",
    "unified_judge_archive_manifest.json", "unified_judge_audit.json",
    "unified_judge_summary.json",
)


def export_document_links(content: str, source_path: Path, destination: str,
                          resources: dict[Path, str] | None = None,
                          external_materials: set[str] | None = None) -> str:
    """Resolve repository document links inside a standalone distribution."""
    destinations = {**CANONICAL_DOCUMENTS, **(resources or {})}
    destinations.update({alias: destinations[target] for alias, target in DOCUMENT_ALIASES.items()
                         if target in destinations})

    def relocate(match: re.Match) -> str:
        link = match[2]
        url = urlsplit(link)
        if url.scheme or url.netloc or not url.path or "${" in link:
            return match[0]
        original = ((ROOT if url.path.startswith("/") else source_path.parent)
                    / unquote(url.path).lstrip("/")).resolve()
        exported = destinations.get(original)
        if exported is None:
            if external_materials is None:
                return match[0]
            external_materials.add(Path(os.path.relpath(original, ROOT)).as_posix())
            exported = "docs/index.html"
            url = url._replace(query="", fragment="external-materials")
        relative = Path(os.path.relpath(exported, Path(destination).parent)).as_posix()
        return match[1] + urlunsplit(("", "", relative, url.query, url.fragment)) + match[3]

    content = re.sub(r'''(\bhref\s*=\s*["'])([^"']+)(["'])''', relocate, content)
    if source_path.suffix.lower() != ".md":
        return content
    content = re.sub(r'(\]\(<?)([^\s<>)]*)(>?(?:\s+"[^"]*")?\))', relocate, content)
    return re.sub(r'(?m)^(\s*\[[^\]\n]+\]:\s*<?)([^\s<>]+)(>?)', relocate, content)

# Classic script resources work under file://; JSON strings preserve the exact
# source bytes without evaluating transcript text as JavaScript.
OFFLINE_FETCH = r"""(() => {
  'use strict';
  if (document.currentScript.hasAttribute('data-file-only') && location.protocol !== 'file:') return;
  const root = new URL('.', document.currentScript.src);
  const originalFetch = window.fetch.bind(window);
  const pending = new Map(), cache = new Map();
  window.__prscBundleJSON = (key, text) => {
    const request = pending.get(key);
    if (!request) return;
    if (!key.includes('/data/cases/')) cache.set(key, text);
    pending.delete(key);
    request.resolve(text);
  };
  function load(key) {
    if (cache.has(key)) return Promise.resolve(cache.get(key));
    if (pending.has(key)) return pending.get(key).promise;
    let resolve, reject;
    const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
    pending.set(key, {promise, resolve, reject});
    const script = document.createElement('script');
    const fail = () => {
      pending.delete(key);
      reject(new Error('Missing or invalid bundled data: ' + key));
    };
    const timer = setTimeout(() => { fail(); script.remove(); }, 30000);
    script.src = new URL(key + '.js', root).href;
    script.onload = () => {
      clearTimeout(timer);
      if (pending.has(key)) fail();
      script.remove();
    };
    script.onerror = () => { clearTimeout(timer); fail(); script.remove(); };
    document.head.appendChild(script);
    return promise;
  }
  window.fetch = (input, options) => {
    const url = new URL(typeof input === 'string' || input instanceof URL ? input : input.url, location.href);
    if (url.protocol === root.protocol && url.host === root.host &&
        url.pathname.startsWith(root.pathname) && url.pathname.endsWith('.json')) {
      const key = decodeURIComponent(url.pathname.slice(root.pathname.length));
      return load(key).then(text => new Response(text, {
        status: 200, headers: {'Content-Type': 'application/json; charset=utf-8'}
      }));
    }
    return originalFetch(input, options);
  };
  document.addEventListener('DOMContentLoaded', () => {
    if (location.protocol === 'file:' && typeof refreshJudge === 'function') refreshJudge();
  });
})();
"""

def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def validate_snapshot(index_bytes: bytes, orderings_bytes: bytes, catalog_bytes: bytes) -> tuple:
    index = json.loads(index_bytes)
    records = index["records"]
    ids = {row["id"] for row in records}
    if len(ids) != len(records) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", cid) for cid in ids):
        raise ValueError("Duplicate or unsafe case identities")
    identities = {(row["model"], row["episode_id"]) for row in records}
    if len(identities) != len(records):
        raise ValueError("Duplicate model/episode identities")
    active = [row for row in records if row.get("lifecycle") != "archived"]
    model_counts = dict(sorted(Counter(row["model"] for row in active).items()))
    scope = (len(records), len(active), len(model_counts))
    if scope != EXPECTED_SCOPE:
        raise ValueError(f"Dashboard integration incomplete: {scope}; expected {EXPECTED_SCOPE}")
    catalog = json.loads(catalog_bytes)
    cases = catalog["cases"]
    active_ids = {row["id"] for row in active}
    if (set(cases) != {f"T{n:03d}" for n in range(1, 468)}
            or len(set(cases.values())) != 467 or not set(cases.values()) <= active_ids):
        raise ValueError("Expected the preserved T001-T467 catalog of active cases")
    orderings = json.loads(orderings_bytes)
    if orderings["index_sha256"] != digest(index_bytes):
        raise ValueError("Orderings do not match the original index bytes")
    if set(orderings["records"]) != active_ids:
        raise ValueError("Orderings do not cover exactly the active cases")
    return records, active, model_counts, catalog


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "exports" / f"prsc_dashboard_share_{datetime.now():%Y%m%d}")
    args = parser.parse_args()
    output = args.output.resolve()
    archive = output.with_suffix(".zip")
    if output.exists() or archive.exists():
        raise SystemExit(f"Output already exists: {output}")
    sources: dict[str, str] = {}
    wrappers: dict[str, dict] = {}
    credential_pattern = re.compile(
        rb'"(?:api_key|access_token|authorization|password|client_secret)"\s*:\s*"[^"\s]{8,}"',
        re.IGNORECASE,
    )

    def source(path: Path) -> bytes:
        path.resolve().relative_to(ROOT.resolve())
        data = path.read_bytes()
        if credential_pattern.search(data):
            raise ValueError(f"Potential credential field in {path.relative_to(ROOT)}")
        name = path.relative_to(ROOT).as_posix()
        checksum = digest(data)
        if name in sources and sources[name] != checksum:
            raise ValueError(f"Source changed during packaging: {name}")
        sources[name] = checksum
        return data

    def write(relative: str, data: bytes | str) -> None:
        dest = output / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)

    def copy(path: Path, relative: str) -> None:
        write(relative, source(path))

    def json_resource(relative: str, content: bytes, keep_json: bool = False) -> None:
        text = content.decode("utf-8")
        json.loads(text)
        from scripts.build_dashboard_view import json_wrapper
        write(relative + ".js", json_wrapper(relative, text))
        wrappers[relative] = {"sha256": digest(content), "bytes": len(content)}
        if keep_json:
            write(relative, content)

    index_bytes = source(CASE / "data/index.json")
    orderings_bytes = source(CASE / "data/orderings.json")
    catalog_bytes = source(CASE / "case_numbers.json")
    records, active, model_counts, catalog = validate_snapshot(index_bytes, orderings_bytes, catalog_bytes)
    ids = {row["id"] for row in records}

    dashboard = json.loads(source(RUN / "dashboard_data.json"))
    overview_path = VISUALIZATION / "index.html"
    overview = source(overview_path).decode("utf-8")
    marker = "let DATA=activeSnapshot("
    if overview.count(marker) != 1:
        raise ValueError("Cannot locate the main dashboard's embedded snapshot")
    before, after = overview.split(marker, 1)
    embedded, data_end = json.JSONDecoder().raw_decode(after)
    if embedded != dashboard or not after[data_end:].startswith(");"):
        raise ValueError("Main index.html and dashboard_data.json are not the same published snapshot")
    cases_by_episode = {(row["model"], row["episode_id"]): row["id"] for row in records}
    dashboard_identities = [(row["model"], row["episode_id"]) for row in dashboard["records"]]
    if len(dashboard_identities) != len(records) or set(dashboard_identities) != set(cases_by_episode):
        raise ValueError("Main dashboard and Case index have different model/episode identities")
    for row in dashboard["records"]:
        identity = (row["model"], row["episode_id"])
        row["transcript"] = f"{CASE_NAME}/index.html#case={cases_by_episode[identity]}"
    dashboard_json = json.dumps(dashboard, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    resources = {
        overview_path: "index.html", CASE / "index.html": f"{CASE_NAME}/index.html",
        RUN / "dashboard_data.json": "dashboard_data.json",
        **{VISUALIZATION / name: name for name in ("topup_dashboard.js", "judge_dashboard.js")},
        **{CASE / name: f"{CASE_NAME}/{name}" for name in
           ("app.js", "style.css", "orderings.js", "case_numbers.json", "data/index.json", "data/orderings.json")},
        **{CASE / name: f"{CASE_NAME}/{name}" for name in CASE_ATTACHMENTS if (CASE / name).is_file()},
    }
    external_materials: set[str] = set()

    def display_text(content: str, path: Path, destination: str) -> str:
        content = content.replace("case_dashboard_20260911/", f"{CASE_NAME}/")
        data_link = Path(os.path.relpath(RUN / "dashboard_data.json", path.parent)).as_posix()
        content = content.replace(data_link, "dashboard_data.json")
        return export_document_links(content, path, destination, resources, external_materials)

    def offline_html(content: str, destination: str) -> str:
        if content.count("</head>") != 1 or content.count("</body>") != 1:
            raise ValueError(f"Expected one head and body in {destination}")
        prefix = "../" if destination.startswith(f"{CASE_NAME}/") else ""
        content = re.sub(r'<script[^>]*src="[^"]*offline_fetch\.js"[^>]*></script>', '', content)
        content = content.replace("</head>", f'<script src="{prefix}offline_fetch.js"></script></head>')
        return content.replace("</body>",
            f'<p><a href="{prefix}docs/index.html">Documents / judge protocols</a></p></body>')

    output.mkdir(parents=True)
    write("offline_fetch.js", OFFLINE_FETCH)
    case_html = source(CASE / "index.html").decode("utf-8")
    destination = f"{CASE_NAME}/index.html"
    write(destination, offline_html(display_text(case_html, CASE / "index.html", destination), destination))
    for name in ("app.js", "style.css", "orderings.js"):
        content = source(CASE / name).decode("utf-8")
        write(f"{CASE_NAME}/{name}", display_text(content, CASE / name, f"{CASE_NAME}/{name}"))
    for name in ("topup_dashboard.js", "judge_dashboard.js"):
        write(name, display_text(source(VISUALIZATION / name).decode("utf-8"), VISUALIZATION / name, name))
    for name in ("dashboard_view.js", "generation_groups.js"):
        if (VISUALIZATION / name).exists():
            copy(VISUALIZATION / name, name)
    for name in CASE_ATTACHMENTS:
        path, destination = CASE / name, f"{CASE_NAME}/{name}"
        if not path.is_file():
            continue
        if path.suffix == ".md":
            write(destination, display_text(source(path).decode("utf-8"), path, destination))
        elif path.suffix == ".json":
            json_resource(destination, source(path), keep_json=True)
        else:
            copy(path, destination)
    json_resource(f"{CASE_NAME}/case_numbers.json", catalog_bytes, keep_json=True)
    # The browser hashes response.text(); do not reserialize this index or its ordering sidecar.
    json_resource(f"{CASE_NAME}/data/index.json", index_bytes, keep_json=True)
    json_resource(f"{CASE_NAME}/data/orderings.json", orderings_bytes, keep_json=True)
    for count, case_id in enumerate(sorted(ids), 1):
        json_resource(f"{CASE_NAME}/data/cases/{case_id}.json", source(CASE / "data/cases" / f"{case_id}.json"))
        if count % 3000 == 0:
            print(f"Bundled {count}/{len(ids)} case records", flush=True)
    for original, exported in CANONICAL_DOCUMENTS.items():
        write(exported, export_document_links(source(original).decode("utf-8"), original, exported,
                                               resources, external_materials))

    json_resource("dashboard_data.json", dashboard_json.encode("utf-8"))
    # Rewrite navigation outside the embedded data only; transcript strings are evidence.
    overview = (display_text(before, overview_path, "index.html") + marker
                + dashboard_json.replace("</", "<\\/")
                + display_text(after[data_end:], overview_path, "index.html"))
    write("index.html", offline_html(overview, "index.html"))

    documents = sorted({**resources, **CANONICAL_DOCUMENTS}.values())
    document_links = "\n".join(
        f'<li><a href="{escape(Path(os.path.relpath(name, "docs")).as_posix(), quote=True)}">{escape(name)}</a></li>'
        for name in documents if name.endswith(".md"))
    omitted = "\n".join(f"<li><code>{escape(name)}</code></li>" for name in sorted(external_materials))
    write("docs/index.html", '<!doctype html><html lang="en"><head><meta charset="utf-8">'
          '<title>Dashboard documents</title></head><body><a href="../index.html">Overview</a> | '
          '<a href="../cases/index.html">Cases</a><h1>Documents</h1><ul>' + document_links + '</ul>'
          '<h2 id="external-materials">External materials not bundled</h2>'
          '<p>Figures, source code and raw experiment archives are not included. '
          'These materials are not needed to read the packaged cases.</p><ul>' + omitted + '</ul></body></html>\n')

    readme = f"""PRSC model matrices and case explorer - exported {datetime.now():%Y-%m-%d}

Unzip the complete folder, then double-click index.html in Chrome or Edge.
Keep the files together. No Python, installation, network access, or API key is
needed. Do not open an HTML entry while it is still inside the ZIP viewer.

Main overview: index.html
Case explorer: {CASE_NAME}/index.html
Documents and judge protocols: docs/index.html

The unified dashboard contains {len(model_counts)} active models and {len(active):,}
active cases; {len(records):,} index records are retained including archived models.
The original model/series filters and all {len(catalog['cases'])} T case numbers are preserved.
Matrices, filters, transcript reading, related cases, and CSV/JSON downloads work
locally. Shared links point to the corresponding copy of the unzipped folder.

The 1,440 Qwen3-4B Instruct and Thinking replay-off completion episodes are
included in the same Case explorer, rejudged with v3.7 including following-turn
leakage and all Reveal branches. Null judgments remain null. The v3.7 prompt
is under prompts/; batch notes are under docs/.

The exact JSON text is loaded from *.json.js data wrappers to support file://.
Use the case reader's JSON download to obtain an ordinary JSON file. Experimental
text and values are unchanged. The Case index and orderings retain their exact
original bytes and matching SHA256; T001-T467 mappings are unchanged.
Overview transcript links are adapted to local
entries. The original source paths in audit evidence are provenance, not required
files or external services. Periodic refresh reads this same exported snapshot.

MANIFEST.json records file hashes, source hashes, data-wrapper hashes, and counts.
The archive contains display data and documents only, not credentials, logs,
model weights, inference/judge launchers, external figures, or Git history.
"""
    write("README.txt", readme)
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "entry": "index.html", "index_records": len(records),
        "active_cases": len(active), "active_models": model_counts,
        "case_entry": f"{CASE_NAME}/index.html", "case_numbers": len(catalog["cases"]),
        "judge_protocols": dict(sorted(Counter(row.get("judge_protocol", "unrecorded") for row in active).items())),
        "overview_links": {"case_explorer": len(dashboard["records"])}, "source_sha256": sources,
        "documents": {path.relative_to(ROOT).as_posix(): name for path, name in CANONICAL_DOCUMENTS.items()},
        "external_materials_not_bundled": sorted(external_materials),
        "json_resources": wrappers,
        "files": {str(path.relative_to(output)): {"sha256": digest(path.read_bytes()), "bytes": path.stat().st_size}
                  for path in sorted(output.rglob("*")) if path.is_file()},
    }
    for name, expected in sources.items():
        assert digest((ROOT / name).read_bytes()) == expected, f"Source changed during packaging: {name}"
    write("MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                bundle.write(path, arcname=f"{output.name}/{path.relative_to(output).as_posix()}")
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None, "ZIP integrity check failed"
    archive_hash = digest(archive.read_bytes())
    archive.with_suffix(".zip.sha256").write_text(f"{archive_hash}  {archive.name}\n")
    print(json.dumps({"archive": str(archive), "bytes": archive.stat().st_size,
                      "sha256": archive_hash, "active_cases": len(active),
                      "active_models": len(model_counts), "index_records": len(records)}, indent=2))


if __name__ == "__main__":
    main()
