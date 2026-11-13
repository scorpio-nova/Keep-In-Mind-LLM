"""Score every saved IR3D result using a frozen, explicit geometry protocol.

No model/API calls, no CLIP download, no source result edits. Standard library only.
"""
from collections import Counter, defaultdict
import argparse
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics

ROOT = Path(__file__).resolve().parent / "ir3d_pilot"
OUT = ROOT / "spatial_scoring_v1_20261108"
PROTOCOL = json.loads((OUT / "protocol.json").read_text())
VERSION = PROTOCOL["version"]
RELATIONS = PROTOCOL["relations"]
ARMS = ["G2_note", "G3_image", "G4_image_note"]
DIAGONAL = math.hypot(480, 320)
CANONICAL = set(PROTOCOL["object_matching"]["canonical_colors"])
ALIASES = PROTOCOL["object_matching"]["color_aliases"]
LABELS = {"left": "左边", "right": "右边", "front": "前面", "behind": "后面"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def attributes(obj, renderer_shape):
    words = set(re.findall(r"[a-z]+", obj.get("name", "").lower()))
    exact = words & CANONICAL
    colors = exact if exact else {ALIASES[w] for w in words if w in ALIASES}
    color = next(iter(colors)) if len(colors) == 1 else None
    sizes = words & {"small", "large"}
    metallic = obj.get("material", {}).get("metallic")
    material = ("metal" if metallic > 0.5 else "rubber") if isinstance(metallic, (int, float)) and math.isfinite(metallic) else None
    return {"color": color, "shape": renderer_shape, "material": material,
            "size": next(iter(sizes)) if len(sizes) == 1 else None,
            "color_candidates": sorted(colors),
            "identity_resolved": color is not None and renderer_shape is not None}


def mismatch(a, b):
    return 1 if a is None else 0 if a == b else 2


def match_objects(predicted, gt, geometry, use_position=True):
    parsed = [attributes(o, geometry[i]["renderer_shape"]) for i, o in enumerate(predicted)]
    pg, gg = defaultdict(list), defaultdict(list)
    for i, attr in enumerate(parsed):
        if attr["identity_resolved"]:
            pg[attr["color"], attr["shape"]].append(i)
    for i, obj in enumerate(gt):
        gg[obj["color"], obj["shape"]].append(i)
    mapping = {}
    for key in sorted(set(pg) & set(gg)):
        ps, gs = pg[key], gg[key]
        rows_are_pred = len(ps) <= len(gs)
        rows, cols = (ps, gs) if rows_are_pred else (gs, ps)

        @lru_cache(None)
        def solve(row, used):
            if row == len(rows):
                return (0, 0, 0.0), ()
            candidates = []
            for column, value in enumerate(cols):
                if used & (1 << column):
                    continue
                pi, gi = (rows[row], value) if rows_are_pred else (value, rows[row])
                attr = parsed[pi]
                pixel = geometry[pi]["pixel_center"]
                distance = math.dist(pixel, gt[gi]["pixel_coords"][:2]) if use_position else 0.0
                own = (mismatch(attr["material"], gt[gi]["material"]), mismatch(attr["size"], gt[gi]["size"]), distance)
                rest, pairs = solve(row+1, used | (1 << column))
                candidates.append((tuple(a+b for a, b in zip(own, rest)), ((pi, gi),) + pairs))
            return min(candidates)

        _, pairs = solve(0, 0)
        mapping.update(pairs)
    return mapping, parsed


def gt_edges(gt):
    return {(f"g:{i}", r, f"g:{j}") for r in RELATIONS
            for i, neighbors in enumerate(gt["relationships"][r]) for j in neighbors}


def predicted_edges(objects, mapping, right, behind, epsilon):
    directions = {"right": right, "left": [-v for v in right],
                  "behind": behind, "front": [-v for v in behind]}
    edges = set()
    identities = [f"g:{mapping[i]}" if i in mapping else f"p:{i}" for i in range(len(objects))]
    for i, one in enumerate(objects):
        for j, other in enumerate(objects):
            if i == j:
                continue
            diff = [b-a for a, b in zip(one["location"], other["location"])]
            for relation, direction in directions.items():
                if sum(a*b for a, b in zip(diff, direction)) > epsilon:
                    edges.add((identities[i], relation, identities[j]))
    return edges


def edge_metrics(reference, prediction):
    tp, fp, fn = len(reference & prediction), len(prediction-reference), len(reference-prediction)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": 100*tp/(tp+fp) if tp+fp else 0.0,
            "recall": 100*tp/(tp+fn) if tp+fn else 0.0,
            "f1": 200*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0}


def strict_neighbor_accuracy(reference, prediction, matched_gt, n_gt):
    correct = 0
    for i in range(n_gt):
        if i not in matched_gt:
            continue
        for relation in RELATIONS:
            targets_gt = {e[2] for e in reference if e[0] == f"g:{i}" and e[1] == relation}
            targets_pred = {e[2] for e in prediction if e[0] == f"g:{i}" and e[1] == relation}
            correct += targets_gt == targets_pred
    return 100*correct/(4*n_gt) if n_gt else 0.0


def score_scene(scene, gt, geometry):
    objects, ground = scene["objects"], gt["objects"]
    for obj in objects:
        if len(obj["location"]) != 3 or not all(isinstance(v, (float, int)) and math.isfinite(v) for v in obj["location"]):
            raise ValueError("Invalid object location")
    positions = geometry["objects"]
    assert len(positions) == len(objects)
    mapping, parsed = match_objects(objects, ground, positions)
    reference = gt_edges(gt)
    predicted = predicted_edges(objects, mapping, geometry["right_direction"], geometry["behind_direction"], PROTOCOL["relation_epsilon"])
    relations = edge_metrics(reference, predicted)
    axis = {name: edge_metrics({e for e in reference if e[1] in rs}, {e for e in predicted if e[1] in rs})
            for name, rs in {"left_right": {"left", "right"}, "front_behind": {"front", "behind"}}.items()}
    matched_ids = {f"g:{i}" for i in mapping.values()}
    matched_only = edge_metrics({e for e in reference if e[0] in matched_ids and e[2] in matched_ids},
                                {e for e in predicted if e[0] in matched_ids and e[2] in matched_ids})
    names = {f"g:{i}": f"{obj['color']} {obj['size']} {obj['material']} {obj['shape']}" for i, obj in enumerate(ground)}
    names.update({f"p:{i}": obj["name"] for i, obj in enumerate(objects) if i not in mapping})
    errors = []
    for kind, edges in [("missing_gt_relation", reference-predicted), ("extra_or_wrong_relation", predicted-reference)]:
        for subject, rel, target in sorted(edges):
            errors.append({"kind": kind, "reference_id": subject, "reference_name": names[subject],
                           "relation": rel, "target_id": target, "target_name": names[target],
                           "text": f"{names[target]} 在 {names[subject]} 的{LABELS[rel]}"})
    matches, distances = [], []
    for pi, gi in sorted(mapping.items()):
        p, target = positions[pi], ground[gi]
        distance = math.dist(p["pixel_center"], target["pixel_coords"][:2]) if p["camera_depth"] > 0 else None
        if distance is not None:
            distances.append(distance)
        matches.append({"pred_index": pi, "gt_index": gi, "pred_name": objects[pi]["name"], "gt_name": names[f"g:{gi}"],
                        "pred_attributes": parsed[pi], "gt_attributes": {k: target[k] for k in ["color", "shape", "material", "size"]},
                        "pred_pixel_center": p["pixel_center"], "gt_pixel_center": target["pixel_coords"][:2], "pixel_error": distance,
                        "material_agrees": parsed[pi]["material"] == target["material"],
                        "declared_size_agrees": parsed[pi]["size"] == target["size"]})
    stable_mapping, _ = match_objects(objects, ground, positions, use_position=False)
    stable_edges = predicted_edges(objects, stable_mapping, geometry["right_direction"], geometry["behind_direction"], PROTOCOL["relation_epsilon"])
    threshold_sensitivity = {}
    for epsilon in [.1, .2, .3]:
        gt_positions = [{"location": obj["3d_coords"]} for obj in ground]
        gt_mapping = {i: i for i in range(len(ground))}
        alternative_reference = predicted_edges(gt_positions, gt_mapping, gt["directions"]["right"], gt["directions"]["behind"], epsilon)
        if epsilon == .2:
            assert alternative_reference == reference
        alternative_prediction = predicted_edges(objects, mapping, geometry["right_direction"], geometry["behind_direction"], epsilon)
        threshold_sensitivity[str(epsilon)] = {"relation_f1": edge_metrics(alternative_reference, alternative_prediction)["f1"]}
    n_pred, n_gt, n_match = len(objects), len(ground), len(matches)
    return {"state": "scored", "relation_f1": relations["f1"], "relations": relations,
            "left_right_f1": axis["left_right"]["f1"], "front_behind_f1": axis["front_behind"]["f1"], "axis_details": axis,
            "conditional_matched_relation_f1": matched_only["f1"],
            "strict_neighbor_accuracy_corrected": strict_neighbor_accuracy(reference, predicted, set(mapping.values()), n_gt),
            "object_precision": 100*n_match/n_pred if n_pred else 0.0,
            "object_recall": 100*n_match/n_gt if n_gt else 0.0,
            "object_f1": 200*n_match/(n_pred+n_gt) if n_pred+n_gt else 0.0,
            "n_gt_objects": n_gt, "n_pred_objects": n_pred, "matched_objects": n_match,
            "position_scored_objects": len(distances), "position_mean_pixels": statistics.mean(distances) if distances else None,
            "position_diagonal_percent": 100*statistics.mean(distances)/DIAGONAL if distances else None,
            "matched_material_agreement": 100*sum(m["material_agrees"] for m in matches)/n_match if n_match else None,
            "matched_declared_size_agreement": 100*sum(m["declared_size_agrees"] for m in matches)/n_match if n_match else None,
            "unmatched_gt_indices": sorted(set(range(n_gt))-set(mapping.values())),
            "unmatched_pred_indices": sorted(set(range(n_pred))-set(mapping)),
            "unresolved_pred_identity": [{"index": i, "name": objects[i]["name"], "parsed": p} for i, p in enumerate(parsed) if not p["identity_resolved"]],
            "centers_outside_frame": sum(not (0 <= p["pixel_center"][0] <= 480 and 0 <= p["pixel_center"][1] <= 320) for p in positions),
            "centers_behind_camera": sum(p["camera_depth"] <= 0 for p in positions),
            "matches": matches, "relation_errors": errors,
            "matching_sensitivity": {"identity_only_stable_relation_f1": edge_metrics(reference, stable_edges)["f1"],
                                     "different_assignment": mapping != stable_mapping},
            "threshold_sensitivity": threshold_sensitivity,
            "gt_relation_edges": [list(e) for e in sorted(reference)], "pred_relation_edges": [list(e) for e in sorted(predicted)]}


def percentile(values, q):
    ordered = sorted(values)
    index = (len(ordered)-1)*q
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo]+(ordered[hi]-ordered[lo])*(index-lo)


def interval(values, seed=20261108):
    if not values:
        return None
    rng = random.Random(seed)
    means = [statistics.mean(rng.choices(values, k=len(values))) for _ in range(2000)]
    return [percentile(means, .025), percentile(means, .975)]


def mean_available(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return statistics.mean(values) if values else None


def summarize(rows, complete_run):
    valid = [r for r in rows if r["state"] == "scored"]
    evaluable = [r for r in rows if r["state"] in {"scored", "model_output_invalid"}]
    values = [r["relation_f1"] for r in evaluable]
    summary = {"planned_scenes": len(rows), "valid_scenes": len(valid), "evaluable_scenes": len(evaluable),
               "states": dict(Counter(r["state"] for r in rows)),
               "relation_f1": statistics.mean(values) if values else None, "relation_f1_ci95": interval(values),
               "pipeline_coverage_adjusted_f1": sum(values)/len(rows) if complete_run and rows else None,
               "gt_objects_in_scored_scenes": sum(r["n_gt_objects"] for r in valid),
               "matched_objects": sum(r["matched_objects"] for r in valid),
               "position_scored_objects": sum(r["position_scored_objects"] for r in valid),
               "count_correct_scenes": sum(r["n_pred_objects"] == r["n_gt_objects"] for r in valid)}
    for key in ["left_right_f1", "front_behind_f1", "object_f1", "object_precision", "object_recall", "position_mean_pixels",
                "position_diagonal_percent", "strict_neighbor_accuracy_corrected", "matched_material_agreement", "matched_declared_size_agreement"]:
        summary[key] = mean_available(evaluable, key)
    summary["matching_sensitivity_f1"] = statistics.mean(r["matching_sensitivity"]["identity_only_stable_relation_f1"] for r in valid) if valid else None
    summary["conditional_matched_relation_f1"] = mean_available(valid, "conditional_matched_relation_f1")
    summary["unresolved_identity_objects"] = sum(len(r["unresolved_pred_identity"]) for r in valid)
    summary["threshold_sensitivity"] = {
        str(epsilon): mean_available([r["threshold_sensitivity"][str(epsilon)] for r in valid], "relation_f1")
        for epsilon in [.1, .2, .3]}
    return summary


def comparison(first, second):
    one = {r["case_id"]: r for r in first if r["state"] == "scored"}
    two = {r["case_id"]: r for r in second if r["state"] == "scored"}
    ids = sorted(set(one) & set(two))
    diffs = [two[i]["relation_f1"]-one[i]["relation_f1"] for i in ids]
    base = statistics.mean(one[i]["relation_f1"] for i in ids) if ids else None
    return {"n_paired_scenes": len(ids), "case_ids": ids,
            "delta_relation_f1_pp": statistics.mean(diffs) if diffs else None,
            "delta_ci95": interval(diffs),
            "relative_increase_percent": 100*statistics.mean(diffs)/base if diffs and base else None}


def unavailable_state(record, arm, note, result_arm):
    if record is None:
        if arm != "G3_image" and note is not None:
            note_http = note.get("http_status")
            if note_http is None:
                note_http = next((a["http_status"] for a in reversed(note.get("attempts", [])) if "http_status" in a), None)
            if note_http != 200:
                return "blocked_by_request_failure"
        if arm != "G3_image" and ((note is not None and not note.get("content", "").strip()) or result_arm.get("reason") == "missing_note"):
            return "blocked_by_empty_note"
        return "not_run"
    if record.get("http_status") != 200 or record.get("error"):
        return "request_failed"
    if not record.get("content", "").strip():
        return "empty_response"
    return "model_output_invalid"


def main():
    global ROOT, OUT, PROTOCOL, VERSION
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=ROOT)
    args = ap.parse_args()
    ROOT = args.data_root.resolve()
    OUT = ROOT / "spatial_scoring_v1_20261108"
    PROTOCOL = json.loads((OUT / "protocol.json").read_text())
    VERSION = PROTOCOL["version"]
    manifest_path = ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    cache_path = OUT / "geometry_cache.json"
    cache = json.loads(cache_path.read_text())
    geometries = {(r["run_id"], r["case_id"], r["arm"]): r for r in cache["records"]}
    runs, flat, source_hashes = {}, [], {}
    for result_path in sorted((ROOT / "runs").glob("*/results.json")):
        run = result_path.parent
        if (run / "EXCLUDE_FROM_DASHBOARD").exists():
            continue
        report = json.loads(result_path.read_text())
        run_id = report.get("run_id", report["model"])
        source_hashes[str(result_path.relative_to(ROOT))] = digest(result_path)
        status_path = run / "PROVIDER_STATUS.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else None
        reports = {r["case_id"]: r for r in report["results"]}
        records = {}
        for path in sorted((run / "requests").glob("*.json")):
            records[path.stem] = json.loads(path.read_text())
            source_hashes[str(path.relative_to(ROOT))] = digest(path)
        results = []
        for case in manifest["cases"]:
            cid = case["case_id"]
            gt_path = ROOT / case["ground_truth"]
            gt = json.loads(gt_path.read_text())
            source_hashes[str(gt_path.relative_to(ROOT))] = digest(gt_path)
            for arm in ARMS:
                record = records.get(cid+"_"+arm)
                row = {"run_id": run_id, "case_id": cid, "arm": arm, "n_gt_objects": len(gt["objects"]), "protocol": VERSION}
                if record and record.get("valid_scene"):
                    geometry = geometries[run_id, cid, arm]
                    assert geometry["source_sha256"] == digest(ROOT / geometry["source_path"]), "Stale geometry cache"
                    row.update(score_scene(record["scene"], gt, geometry))
                    row["source_sha256"] = geometry["source_sha256"]
                else:
                    result_arm = reports.get(cid, {}).get("arms", {}).get(arm, {})
                    state = unavailable_state(record, arm, records.get(cid+"_note"), result_arm)
                    last_http = record.get("http_status") if record else None
                    if record and last_http is None:
                        last_http = next((a["http_status"] for a in reversed(record.get("attempts", [])) if "http_status" in a), None)
                    row.update({"state": state, "http_status": last_http,
                                "reason": result_arm.get("reason"), "parse_error": record.get("parse_error") if record else None})
                    if state == "model_output_invalid":
                        row.update({k: 0.0 for k in ["relation_f1", "left_right_f1", "front_behind_f1", "object_f1", "object_precision", "object_recall", "strict_neighbor_accuracy_corrected"]})
                results.append(row)
                flat.append(row)
        complete = report["completed"] == report["expected"] and status is None
        summaries = {arm: summarize([r for r in results if r["arm"] == arm], complete) for arm in ARMS}
        by_count = {str(n): {arm: summarize([r for r in results if r["arm"] == arm and r["n_gt_objects"] == n], complete) for arm in ARMS} for n in sorted({c['n_objects'] for c in manifest['cases']})}
        runs[run_id] = {"label": report.get("label", report["model"]), "model": report["model"],
                        "source_run": run.name, "complete_pipeline": complete, "provider_status": status,
                        "summaries": summaries, "by_object_count": by_count, "results": results,
                        "paired_G3_minus_G2": comparison([r for r in results if r["arm"] == "G2_note"], [r for r in results if r["arm"] == "G3_image"])}
    assert len([r for r in flat if r["state"] == "scored"]) == len(cache["records"])
    contrasts = {}
    for one, two in [("gpt-6-astra", "gpt-6-astra-high"),
                     ("claude-opus-5-5-prompt-original_matched", "claude-opus-5-5-prompt-relaxed"),
                     ("claude-opus-5-5-prompt-relaxed", "claude-opus-5-5-prompt-geometry")]:
        if one not in runs or two not in runs:
            continue
        contrasts[two+" minus "+one] = {a: comparison([r for r in runs[one]["results"] if r["arm"] == a],
                                                    [r for r in runs[two]["results"] if r["arm"] == a]) for a in ARMS}
    before = dict(source_hashes)
    for name, expected in before.items():
        assert digest(ROOT / name) == expected, f"Source modified during scoring: {name}"
    payload = {"protocol": PROTOCOL, "protocol_sha256": digest(OUT / "protocol.json"), "geometry_sha256": digest(cache_path),
               "scope": manifest.get("scope", "Saved scene reconstruction evaluation"),
               "runs": runs, "contrasts": contrasts, "counts": dict(Counter(r["state"] for r in flat)),
               "source_hashes": source_hashes, "source_files_verified_unchanged": True}
    (OUT / "scores.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
    columns = ["run_id", "case_id", "arm", "state", "relation_f1", "left_right_f1", "front_behind_f1", "object_f1",
               "n_gt_objects", "n_pred_objects", "matched_objects", "position_mean_pixels", "position_diagonal_percent",
               "strict_neighbor_accuracy_corrected", "conditional_matched_relation_f1"]
    with (OUT / "per_case.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flat)
    summary_rows = [{"run_id": rid, "label": data["label"], "arm": arm, **summary}
                    for rid, data in runs.items() for arm, summary in data["summaries"].items()]
    fields = ["run_id", "label", "arm", "valid_scenes", "planned_scenes", "relation_f1", "left_right_f1", "front_behind_f1",
              "object_f1", "position_mean_pixels", "position_diagonal_percent", "matched_objects", "gt_objects_in_scored_scenes",
              "pipeline_coverage_adjusted_f1", "matching_sensitivity_f1"]
    with (OUT / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary_rows)
    (OUT / "paired_comparisons.json").write_text(json.dumps(contrasts, ensure_ascii=False, indent=2))
    print(json.dumps({"runs": len(runs), "case_arm_slots": len(flat), "states": payload["counts"],
                      "protocol_sha256": payload["protocol_sha256"], "sources_unchanged": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
