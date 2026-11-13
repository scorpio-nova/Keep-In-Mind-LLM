"""Fetch a small seeded scene sample using byte ranges, not the 2.8GB image zip."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import random
import zipfile

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent / "ir3d_pilot"


class RangeReader(io.RawIOBase):
    def __init__(self, url, length):
        self.url, self.length, self.pos = url, length, 0
        self.fetched = 0
        self.cached_start, self.cached = 0, b""

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.length + offset
        return self.pos

    def read(self, size=-1):
        end = self.length if size < 0 else min(self.pos + size, self.length)
        if end <= self.pos:
            return b""
        start = self.pos
        if self.cached_start <= start and end <= self.cached_start + len(self.cached):
            self.pos = end
            return self.cached[start-self.cached_start:end-self.cached_start]
        requested_end = end
        end = min(self.length, max(end, start + 512 * 1024))
        # Distinct URLs prevent intermediaries reusing a cached, different range.
        url = self.url + f"?download=true&pilot_range={start}-{end-1}"
        with requests.get(url, headers={"Range": f"bytes={start}-{end-1}"},
                          timeout=(10, 55), stream=True) as response:
            response.raise_for_status()
            expected = f"bytes {start}-{end-1}/{self.length}"
            if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("Server did not honor exact byte range")
            data = response.content
        if len(data) != end - start:
            raise ValueError("Incomplete byte range")
        self.cached_start, self.cached = start, data
        self.pos = requested_end
        self.fetched += len(data)
        return data[:requested_end-start]


def main():
    scenes = json.loads((ROOT / "CLEVR_val_scenes.json").read_text())["scenes"]
    info = json.loads((ROOT / "hf_info.json").read_text())
    tree = json.loads((ROOT / "hf_tree.json").read_text())
    image_zip = next(x for x in tree if x["path"] == "image.zip")
    rng = random.Random(20261108)
    selected = []
    for n in [3, 6, 9]:
        selected.extend(rng.sample([s for s in scenes if len(s["objects"]) == n], 2))
    url = f"https://huggingface.co/datasets/Piang/IR3D-bench/resolve/{info['sha']}/image.zip"
    remote = RangeReader(url, image_zip["size"])
    (ROOT / "images").mkdir(exist_ok=True)
    (ROOT / "ground_truth").mkdir(exist_ok=True)
    cases = []
    with zipfile.ZipFile(remote) as archive:
        members = {Path(x.filename).name: x for x in archive.infolist() if not x.is_dir()}
        print(json.dumps({"archive_images": len(members), "selected": [s["image_filename"] for s in selected]}), flush=True)
        for scene in selected:
            case_id = hashlib.sha256(("IR3D_20261108_" + scene["image_filename"]).encode()).hexdigest()[:16]
            image_path = ROOT / "images" / (case_id + ".png")
            if not image_path.exists():
                image_path.write_bytes(archive.read(members[scene["image_filename"]]))
            with Image.open(image_path) as im:
                im.verify()
            gt_path = ROOT / "ground_truth" / (case_id + ".json")
            gt_path.write_text(json.dumps(scene, indent=2))
            case = {"case_id": case_id, "source_image": scene["image_filename"],
                    "n_objects": len(scene["objects"]), "image": str(image_path.relative_to(ROOT)),
                    "ground_truth": str(gt_path.relative_to(ROOT)),
                    "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest()}
            cases.append(case)
            print(json.dumps({"ready": case_id, "objects": len(scene["objects"])}), flush=True)
    manifest = {"seed": 20261108, "scope": "Six-scene technical development pilot, not official benchmark reproduction",
                "huggingface_revision": info["sha"], "github_revision": json.loads((ROOT / "github_tree.json").read_text())["sha"],
                "source_scene_count": len(scenes), "source_object_counts": dict(Counter(len(s["objects"]) for s in scenes)),
                "bytes_downloaded_from_image_zip": remote.fetched, "cases": cases}
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"complete": len(cases), "range_bytes": remote.fetched}), flush=True)


if __name__ == "__main__":
    main()
