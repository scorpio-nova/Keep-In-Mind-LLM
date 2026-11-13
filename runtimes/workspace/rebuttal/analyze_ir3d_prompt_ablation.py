"""Transparent development diagnostics; not the official IR3D score suite."""
from collections import Counter
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parent / "ir3d_pilot"
VARIANTS = ["original_matched", "relaxed", "geometry"]
ARMS = ["G2_note", "G3_image", "G4_image_note"]
COLOR_ALIASES = {"cyan": ["cyan", "teal", "turquoise"], "gray": ["gray", "grey", "charcoal", "black", "silver", "chrome"],
                 "yellow": ["yellow", "gold", "golden", "mustard", "olive"],
                 "brown": ["brown", "bronze"], "red": ["red"], "green": ["green"],
                 "blue": ["blue"], "purple": ["purple", "violet", "magenta"]}


def identity(obj):
    words = set(re.findall(r"[a-z]+", obj["name"].lower()))
    shapes = [s for s in ["cube", "sphere", "cylinder"] if s in words]
    colors = [color for color, aliases in COLOR_ALIASES.items() if any(a in words for a in aliases)]
    if len(shapes) != 1 or len(colors) != 1:
        return None
    return colors[0], shapes[0]


def project(point):
    x, y, z = point
    theta = math.radians(65)
    depth = math.sin(theta)*(y+10)-math.cos(theta)*(z-5)
    camera_y = math.cos(theta)*(y+10)+math.sin(theta)*(z-5)
    if depth <= 0:
        return None
    return [240+(480*50/36)*x/depth, 160-(480*50/36)*camera_y/depth]


def diagnose(scene, gt):
    objects = scene.get("objects", [])
    below, floating, valid_ground, outside = 0, 0, 0, 0
    predicted_keys = [identity(x) for x in objects]
    gt_keys = [(x["color"], x["shape"]) for x in gt["objects"]]
    pred_frequency, gt_frequency = Counter(predicted_keys), Counter(gt_keys)
    distances, matches = [], []
    for i, obj in enumerate(objects):
        size = obj.get("size_params", {})
        shape = re.findall(r"\b(cube|sphere|cylinder)\b", obj["name"].lower())
        height = size.get("size") if shape == ["cube"] else size.get("depth") if shape == ["cylinder"] else 2*size["radius"] if shape == ["sphere"] and "radius" in size else None
        rotation = obj.get("rotation_euler", [0, 0, 0])
        upright = shape == ["sphere"] or all(abs(x) < 1e-5 for x in rotation[:2])
        if height is not None and upright:
            valid_ground += 1
            bottom = obj["location"][2]-height/2
            below += bottom < -0.05
            floating += bottom > 0.05
        px = project(obj["location"])
        outside += px is None or not (0 <= px[0] <= 480 and 0 <= px[1] <= 320)
        key = predicted_keys[i]
        # Color+shape alone, never locations: reject ambiguous matches rather than pick the nearest GT.
        if key is None or pred_frequency[key] != 1 or gt_frequency[key] != 1 or px is None:
            continue
        j = gt_keys.index(key)
        target = gt["objects"][j]["pixel_coords"][:2]
        distance = math.dist(px, target)
        distances.append(distance)
        matches.append({"pred_index": i, "gt_index": j, "identity_key": key, "predicted_pixel_center": px,
                        "gt_pixel_center": target, "distance_pixels": distance})
    return {"n_gt_objects": len(gt["objects"]), "n_pred_objects": len(objects),
            "count_correct": len(objects) == len(gt["objects"]), "floor_checkable": valid_ground,
            "floor_penetrations": below, "floating_objects": floating, "centers_outside_frame": outside,
            "unambiguous_color_shape_matches": len(matches),
            "mean_pixel_center_error_conditional": statistics.mean(distances) if distances else None,
            "matches": matches}


def main():
    calibration = json.loads((ROOT / "projection_guide.json").read_text())
    for row in calibration["points"]:
        pred = project(row["world"])
        assert max(abs(a-b) for a, b in zip(pred, row["pixel_center_top_left_origin"])) < 0.02
    results, request_maps = {}, {}
    for variant in VARIANTS:
        run = ROOT / "runs" / f"beeapi_claude_prompt_{variant}_20261108"
        result = json.loads((run / "results.json").read_text())
        assert result["completed"] == result["expected"] == 6
        records = {p.stem: json.loads(p.read_text()) for p in (run / "requests").glob("*.json")}
        request_maps[variant] = records
        arms = {a: [] for a in ARMS}
        notes = []
        for case in result["results"]:
            note = records[case["case_id"] + "_note"]
            notes.append(len(note.get("content", "").split()))
            gt = json.loads((ROOT / case["ground_truth"]).read_text())
            for arm in ARMS:
                rec = records[case["case_id"] + "_" + arm]
                assert rec["image_present"] == (arm != "G2_note")
                if rec.get("valid_scene"):
                    camera = rec["scene"]["camera"]
                    fixed = {"location": [0, -10, 5], "rotation_euler": [65, 0, 0],
                             "lens": 50, "sensor_width": 36, "sensor_height": 36,
                             "clip_start": 0.1, "clip_end": 100}
                    for name, expected in fixed.items():
                        value = camera[name]
                        if isinstance(expected, list):
                            assert len(value) == len(expected)
                            assert all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(value, expected)), (variant, case["case_id"], arm, name)
                        else:
                            assert math.isclose(value, expected, abs_tol=1e-6), (variant, case["case_id"], arm, name)
                if arm != "G3_image":
                    assert rec["messages"][1]["content"].count(note.get("content", "")) == 1
                value = diagnose(rec["scene"], gt) if rec.get("valid_scene") else {"invalid": True, "n_gt_objects": len(gt["objects"])}
                arms[arm].append({"case_id": case["case_id"], **value})
        summary = {}
        for arm, values in arms.items():
            matches = [m for v in values for m in v.get("matches", [])]
            summary[arm] = {"valid_scenes": sum(not v.get("invalid", False) for v in values),
                "count_correct_scenes": sum(v.get("count_correct", False) for v in values),
                "floor_checkable": sum(v.get("floor_checkable", 0) for v in values),
                "floor_penetrations": sum(v.get("floor_penetrations", 0) for v in values),
                "floating_objects": sum(v.get("floating_objects", 0) for v in values),
                "centers_outside_frame": sum(v.get("centers_outside_frame", 0) for v in values),
                "matched_objects": len(matches), "gt_objects": sum(v["n_gt_objects"] for v in values),
                "mean_pixel_center_error_conditional": statistics.mean(m["distance_pixels"] for m in matches) if matches else None,
                "scene_macro_pixel_error_conditional": statistics.mean(v["mean_pixel_center_error_conditional"] for v in values if v.get("mean_pixel_center_error_conditional") is not None)}
        results[variant] = {"run_id": result.get("run_id"), "note_word_counts": notes,
            "independent_api_requests": sum("reused_from" not in r for r in records.values()),
            "truncated": sum(any(c.get("finish_reason") == "length" for c in r.get("response", {}).get("choices", [])) for r in records.values()),
            "summary": summary, "per_case": arms}
    # The last contrast uses identical note strings and inference settings; only geometry append differs.
    for key, row in request_maps["relaxed"].items():
        other = request_maps["geometry"][key]
        if row["stage"] == "note":
            assert row["content"] == other["content"]
            assert other.get("reused_from")
        else:
            assert row["settings"] == other["settings"]
    common = {}
    for arm in ARMS:
        common[arm] = {"coverage_objects": 0, "gt_objects": 0, "per_variant": {v: [] for v in VARIANTS}, "per_case": []}
        for base in results[VARIANTS[0]]["per_case"][arm]:
            cid = base["case_id"]
            cases = {v: next(c for c in results[v]["per_case"][arm] if c["case_id"] == cid) for v in VARIANTS}
            matched = {v: {m["gt_index"]: m for m in c.get("matches", [])} for v, c in cases.items()}
            shared_ids = set.intersection(*(set(m) for m in matched.values()))
            common[arm]["coverage_objects"] += len(shared_ids)
            common[arm]["gt_objects"] += base["n_gt_objects"]
            values = {v: statistics.mean(matched[v][i]["distance_pixels"] for i in shared_ids) if shared_ids else None for v in VARIANTS}
            for v in VARIANTS:
                if values[v] is not None:
                    common[arm]["per_variant"][v].append(values[v])
            common[arm]["per_case"].append({"case_id": cid, "shared_gt_indices": sorted(shared_ids), "errors_pixels": values})
        common[arm]["scene_macro_mean_pixels"] = {v: statistics.mean(vals) if vals else None for v, vals in common[arm].pop("per_variant").items()}
    results["common_match_diagnostic"] = common
    (ROOT / "prompt_ablation_diagnostics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(json.dumps({v: {"note_word_counts": results[v]["note_word_counts"], "truncated": results[v]["truncated"], "summary": results[v]["summary"]} for v in VARIANTS}, ensure_ascii=False))
    print(json.dumps({"same_matched_objects_in_all_variants": common}, ensure_ascii=False))


if __name__ == "__main__":
    main()
