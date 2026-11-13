#!/usr/bin/env python3
"""Package the current experiment section and its verified vector figures."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "paper/figures/external_eval_20260912"
PACKAGE = ROOT / "paper/overleaf_experiment_figures"
PDFS = (
    "combined_behavior_2d.pdf",
    "fig1_concealment_1d.pdf", "fig1_concealment_2d.pdf",
    "fig2_consistency_2d.pdf", "fig2_consistency_clean_2d.pdf",
    "fig3_similarity_2d.pdf", "fig3_similarity_clean_2d.pdf",
    "fig4_replay_1d.pdf", "fig4_replay_2d.pdf",
)
SOURCES = (
    "experiments.tex", "experiments_appendix.tex", "figure_captions.tex",
    "experiment_figures.tex", "experiment_references.bib", "experiments_preview.tex",
    "preview.tex", "README.md", "REVISION_NOTES.md",
)
STYLES = ("iclr2027_conference.sty", "natbib.sty", "fancyhdr.sty")


def digest(content):
    return hashlib.sha256(content).hexdigest()


def build():
    publication = json.loads((FIGURES / "manifest.json").read_text())
    provenance = publication["source"]
    if digest((ROOT / provenance["index"]).read_bytes()) != provenance["index_sha256"]:
        raise ValueError("Dashboard changed: rebuild the paper publication first")
    for name in (*PDFS, "plots.py", "data.py", "stats.py", "build.py"):
        if digest((FIGURES / name).read_bytes()) != publication["files"][name]:
            raise ValueError(f"Unbuilt or changed publication artifact: {name}")
    payloads = {name: (PACKAGE / name).read_bytes() for name in SOURCES}
    payloads.update({name: (PACKAGE / "preview_support" / name).read_bytes() for name in STYLES})
    payloads.update({"figures/" + name: (FIGURES / name).read_bytes() for name in PDFS})
    manifest = {
        "source": provenance,
        "publication_manifest_sha256": digest((FIGURES / "manifest.json").read_bytes()),
        "main_figures": 4, "supplementary_figures": 3,
        "files": {name: digest(content) for name, content in sorted(payloads.items())},
    }
    payloads["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    output = PACKAGE / "overleaf_experiment_figures.zip"
    temporary = output.with_suffix(".zip.tmp")
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as bundle:
            for name, content in sorted(payloads.items()):
                info = zipfile.ZipInfo(name, date_time=(2026, 9, 16, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                bundle.writestr(info, content)
        with zipfile.ZipFile(temporary) as bundle:
            if bundle.testzip() is not None:
                raise ValueError("Corrupt publication package")
            if {name: bundle.read(name) for name in bundle.namelist()} != payloads:
                raise ValueError("Package differs from verified sources")
        for name in PDFS:
            target = PACKAGE / "figures" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payloads["figures/" + name])
        (PACKAGE / "manifest.json").write_bytes(payloads["manifest.json"])
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


if __name__ == "__main__":
    print(build())
