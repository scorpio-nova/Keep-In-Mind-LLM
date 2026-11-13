"""Extract review material and render the offline atlas from the local PDF catalog."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from PIL import Image, ImageDraw
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "paper/related_work"
ATLAS = LIBRARY / "atlas"
AUDIT = ROOT / ".runtime/atlas-audit"
RENDER_VERSION = 1


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(papers, notes, selections):
    keys = {p["citekey"] for p in papers}
    if len(keys) != len(papers) or set(notes) != keys or set(selections) != keys:
        raise ValueError("Catalog, notes and figure selections must contain the same unique citekeys")
    fields = ("short", "authors_display", "venue", "tags", "purpose", "method",
              "experiment", "conclusion", "relevance", "limitation", "links")
    for paper in papers:
        key = paper["citekey"]
        if any(not notes[key].get(field) for field in fields):
            raise ValueError(f"Incomplete reading notes: {key}")
        if not set(notes[key]["links"]) <= keys - {key}:
            raise ValueError(f"Invalid related-paper links: {key}")
        if not 1 <= len(selections[key]) <= 3:
            raise ValueError(f"Expected 1-3 figures: {key}")
        for item in selections[key]:
            left, top, right, bottom = item["crop"]
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ValueError(f"Invalid crop: {key}")
            if not 1 <= item["page"] <= paper["pages"]:
                raise ValueError(f"Invalid PDF page: {key}")
            if not all(item.get(field) for field in ("label", "title", "why")):
                raise ValueError(f"Missing figure provenance: {key}")


def catalog():
    return json.loads((LIBRARY / "catalog.json").read_text())["papers"]


def audit():
    AUDIT.mkdir(parents=True, exist_ok=True)
    results = []
    for paper in catalog():
        doc = pdfium.PdfDocument(LIBRARY / paper["local_path"])
        pages = []
        for index in range(min(12, len(doc))):
            page = doc[index]
            textpage = page.get_textpage()
            text = textpage.get_text_range()
            textpage.close()
            page.close()
            lines = text.splitlines()
            captions = []
            for i, line in enumerate(lines):
                if re.match(r"^\s*(?:Figure|Fig\.?|Table)\s*[1-9][0-9]*\b", line, re.I):
                    captions.append(" ".join(lines[i:i + 7])[:850])
            pages.append({"page": index + 1, "text": text, "captions": captions})
        results.append({"id": paper["citekey"], "title": paper["title"], "pages": pages})
        doc.close()
        print(paper["citekey"], "audited", flush=True)
    (AUDIT / "papers.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))


def contact():
    AUDIT.mkdir(parents=True, exist_ok=True)
    selections = json.loads((ATLAS / "figures.json").read_text())
    for paper in catalog():
        key = paper["citekey"]
        selected = selections[key]
        doc = pdfium.PdfDocument(LIBRARY / paper["local_path"])
        sheet = Image.new("RGB", (440 * len(selected), 620), "#d9dddf")
        draw = ImageDraw.Draw(sheet)
        for i, item in enumerate(selected):
            page = doc[item["page"] - 1]
            bitmap = page.render(scale=0.85)
            im = bitmap.to_pil().convert("RGB")
            im.thumbnail((420, 560))
            x = i * 440 + 10
            sheet.paste(im, (x, 38))
            draw.text((x, 10), f"{key} / page {item['page']}", fill="black")
            if item.get("crop"):
                left, top, right, bottom = item["crop"]
                draw.rectangle((x + left * im.width, 38 + top * im.height,
                                x + right * im.width, 38 + bottom * im.height), outline="red", width=2)
            bitmap.close()
            page.close()
        sheet.save(AUDIT / f"{key}.jpg", quality=88)
        doc.close()


def build():
    notes = json.loads((ATLAS / "notes.json").read_text())
    selections = json.loads((ATLAS / "figures.json").read_text())
    papers = catalog()
    validate(papers, notes, selections)
    bundle = ATLAS / "data.js"
    previous = {}
    if bundle.exists():
        previous = {p["citekey"]: p for p in json.loads(
            bundle.read_text().removeprefix("window.ATLAS_DATA = ").rstrip(";\n")
        )["papers"]}
    assets = ATLAS / "assets/figures"
    assets.mkdir(parents=True, exist_ok=True)
    output = []
    for paper in papers:
        key = paper["citekey"]
        data = paper | notes[key]
        source = LIBRARY / paper["local_path"]
        if sha256(source) != paper["sha256"]:
            raise ValueError(f"PDF changed since catalog creation: {key}")
        doc = pdfium.PdfDocument(source)
        data["figures"] = []
        for number, item in enumerate(selections[key], 1):
            path = assets / f"{key}-{number}.webp"
            old_paper = previous.get(key, {})
            old_figures = old_paper.get("figures", [])
            old = old_figures[number - 1] if len(old_figures) >= number else {}
            generated_fields = {"src", "width", "height", "dpi", "sha256", "render_version"}
            old_selection = {k: v for k, v in old.items() if k not in generated_fields}
            if (old_selection == item and old_paper.get("sha256") == paper["sha256"]
                    and old.get("render_version", 1) == RENDER_VERSION
                    and path.exists() and sha256(path) == old.get("sha256")
                    and old.get("width", 0) >= 2200 and old.get("dpi", 0) >= 300):
                data["figures"].append(old | {"render_version": RENDER_VERSION})
                continue
            page = doc[item["page"] - 1]
            crop = item.get("crop", [0, 0, 1, 1])
            # Render from the PDF at 300 dpi or enough for a 2200px-wide crop.
            scale = max(300 / 72, 2200 / (page.get_width() * (crop[2] - crop[0])))
            bitmap = page.render(scale=scale)
            im = bitmap.to_pil().convert("RGB")
            box = tuple(round(v * im.size[i % 2]) for i, v in enumerate(crop))
            im = im.crop(box)
            im.save(path, format="WEBP", lossless=True, method=5)
            data["figures"].append(item | {"src": str(path.relative_to(ATLAS)),
                                            "width": im.width, "height": im.height,
                                            "dpi": round(scale * 72),
                                            "sha256": sha256(path),
                                            "render_version": RENDER_VERSION})
            bitmap.close()
            page.close()
        doc.close()
        data["pdf"] = "../" + paper["local_path"]
        output.append(data)
        print(key, len(data["figures"]), "figures", flush=True)
    payload = {"papers": output, "catalog_sha256": sha256(LIBRARY / "catalog.json"),
               "notes_sha256": sha256(ATLAS / "notes.json"),
               "selections_sha256": sha256(ATLAS / "figures.json"), "schema_version": 1}
    temporary = bundle.with_suffix(".js.tmp")
    temporary.write_text("window.ATLAS_DATA = " + json.dumps(payload, ensure_ascii=False) + ";\n")
    temporary.replace(bundle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "contact", "build"))
    args = parser.parse_args()
    {"audit": audit, "contact": contact, "build": build}[args.command]()
