"""Freeze five unseen scenes per N=3..10 and fetch only the selected images."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import shutil
import struct
import time
import zipfile
import zlib

from PIL import Image
from prepare_ir3d_pilot import RangeReader

BASE = Path(__file__).resolve().parent / "ir3d_pilot"
ROOT = Path(__file__).resolve().parent / "ir3d_n40_20261108"
SEED = 2026110801


def main():
    ROOT.mkdir(exist_ok=True)
    source = json.loads((BASE / "CLEVR_val_scenes.json").read_text())["scenes"]
    excluded = {c["source_image"] for c in json.loads((BASE / "manifest.json").read_text())["cases"]}
    rng = random.Random(SEED)
    selected = [s for n in range(3, 11) for s in rng.sample([s for s in source if len(s["objects"]) == n and s["image_filename"] not in excluded], 5)]
    assert len({s["image_filename"] for s in selected}) == 40
    assert not ({s["image_filename"] for s in selected} & excluded)
    cases = []
    for scene in selected:
        cid = hashlib.sha256(("IR3D_N40_20261108_"+scene["image_filename"]).encode()).hexdigest()[:16]
        cases.append({"case_id": cid, "source_image": scene["image_filename"], "n_objects": len(scene["objects"]),
                      "image": f"images/{cid}.png", "ground_truth": f"ground_truth/{cid}.json"})
    # Round-robin N so partial API runs are not confined to the easiest counts.
    cases = [cases[n*5+rep] for rep in range(5) for n in range(8)]
    scene_by_name = {s["image_filename"]: s for s in selected}
    metadata = {"seed": SEED, "scope": "40 unseen scenes, five independent scenes per N=3..10; frozen prompts and metric v1",
                "huggingface_revision": json.loads((BASE / "hf_info.json").read_text())["sha"],
                "github_revision": json.loads((BASE / "github_tree.json").read_text())["sha"],
                "source_scene_count": len(source), "source_object_counts": {str(n): count for n, count in Counter(len(s["objects"]) for s in source).items()},
                "excluded_development_images": sorted(excluded), "selection": "Uniform random without replacement within each object count, no output/appearance-based filtering",
                "cases": cases}
    selection_path = ROOT / "selection_frozen.json"
    if selection_path.exists():
        assert json.loads(selection_path.read_text()) == metadata, "Selection changed"
    else:
        selection_path.write_text(json.dumps(metadata, indent=2))
    for name in ["images", "ground_truth", "sources", "runs"]:
        (ROOT / name).mkdir(exist_ok=True)
    for name in ["prompts_vlm_estimate_params.txt", "pipeline_create_scene.py"]:
        target = ROOT / "sources" / name
        if target.exists():
            assert target.read_bytes() == (BASE / "sources" / name).read_bytes()
        else:
            shutil.copy2(BASE / "sources" / name, target)
    size = next(r["size"] for r in json.loads((BASE / "hf_tree.json").read_text()) if r["path"] == "image.zip")
    remote = RangeReader(f"https://huggingface.co/datasets/Piang/IR3D-bench/resolve/{metadata['huggingface_revision']}/image.zip", size)
    # Retry network failures only; selection remains immutable.
    for attempt in range(3):
        try:
            with zipfile.ZipFile(remote) as archive:
                names = {Path(n.filename).name: n for n in archive.infolist() if not n.is_dir()}
                def fetch(case):
                    path = ROOT / case["image"]
                    if not path.exists():
                        info = names[case["source_image"]]
                        for retry in range(3):
                            try:
                                reader = RangeReader(remote.url, size)
                                reader.seek(info.header_offset)
                                header = reader.read(30)
                                assert header[:4] == b'PK\x03\x04'
                                name_len, extra_len = struct.unpack_from('<HH', header, 26)
                                reader.seek(info.header_offset+30+name_len+extra_len)
                                compressed = reader.read(info.compress_size)
                                raw = zlib.decompress(compressed, -15) if info.compress_type == zipfile.ZIP_DEFLATED else compressed
                                assert len(raw) == info.file_size and zlib.crc32(raw) == info.CRC
                                break
                            except Exception:
                                if retry == 2:
                                    raise
                        temp = path.with_suffix(".png.tmp")
                        temp.write_bytes(raw)
                        with Image.open(temp) as im:
                            assert im.size == (480, 320)
                            im.verify()
                        temp.replace(path)
                    case["image_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                    (ROOT / case["ground_truth"]).write_text(json.dumps(scene_by_name[case["source_image"]], indent=2))
                    print(json.dumps({"ready": case["case_id"], "N": case["n_objects"]}), flush=True)
                with ThreadPoolExecutor(max_workers=8) as pool:
                    for task in as_completed([pool.submit(fetch, case) for case in cases]):
                        task.result()
            break
        except Exception as exc:
            print(json.dumps({"network_attempt": attempt+1, "error": type(exc).__name__, "detail": str(exc)[:200]}), flush=True)
            if attempt == 2:
                raise
            time.sleep(1)
    metadata["bytes_downloaded_this_run"] = remote.fetched
    manifest = ROOT / "manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        assert previous["cases"] == cases
    else:
        manifest.write_text(json.dumps(metadata, indent=2))
    print(json.dumps({"complete": len(cases), "counts": dict(Counter(c["n_objects"] for c in cases)), "overlap_with_development": 0}), flush=True)


if __name__ == "__main__":
    main()
