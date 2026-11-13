#!/usr/bin/env python3
"""Build the Overleaf preview ZIP from canonical sources, without old revisions."""
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT / "paper/overleaf_method"
STYLE = ROOT / "paper/external_docs/overleaf"
METHOD_FILES = (
    "methods.tex", "protocol_figure.tex", "preview.tex", "README.md", "REVIEW.md",
    "draw_intro_protocol_2d.py", "figures/intro_protocol_2d.pdf",
    "figures/intro_protocol_2d.png", "figures/intro_protocol_2d.svg",
    "figures/intro_protocol_2d_example.json",
)
STYLE_FILES = ("iclr2027_conference.sty", "natbib.sty", "fancyhdr.sty")


def build(output: Path) -> None:
    sources = {name: METHOD / name for name in METHOD_FILES}
    sources.update({name: STYLE / name for name in STYLE_FILES})
    for source in sources.values():
        if not source.is_file():
            raise FileNotFoundError(source)
    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, source in sources.items():
                archive.write(source, name)
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ValueError("Corrupt Overleaf package")
            for name, source in sources.items():
                if archive.read(name) != source.read_bytes():
                    raise ValueError(f"Source changed while packaging: {source}")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    destination = METHOD / "overleaf_method.zip"
    build(destination)
    print(destination)
