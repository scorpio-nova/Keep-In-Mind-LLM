"""Semantic controls for the scorer, including matching and failure modes."""
import copy
import json
import math

from analyze_ir3d_prompt_ablation import project
import score_ir3d_results as score


def fixture(colors):
    objects = [{"name": f"{color} small rubber sphere", "location": [i, 0, .5],
                "size_params": {"radius": .5}, "material": {"metallic": 0}} for i, color in enumerate(colors)]
    gt = {"directions": {"right": [1, 0, 0], "behind": [0, 1, 0]},
          "objects": [{"color": color, "shape": "sphere", "size": "small", "material": "rubber",
                       "pixel_coords": project(o["location"]), "3d_coords": o["location"][:]}
                      for color, o in zip(colors, objects)],
          "relationships": {"left": [[j for j in range(len(colors)) if j < i] for i in range(len(colors))],
                            "right": [[j for j in range(len(colors)) if j > i] for i in range(len(colors))],
                            "front": [[] for _ in colors], "behind": [[] for _ in colors]}}
    return {"objects": objects}, gt


def geom(scene):
    return {"right_direction": [1, 0, 0], "behind_direction": [0, 1, 0],
            "objects": [{"renderer_shape": "sphere", "pixel_center": project(o["location"]), "camera_depth": 10}
                        for o in scene["objects"]]}


def run(scene, gt):
    return score.score_scene(scene, gt, geom(scene))


def main():
    checks = {}
    scene, gt = fixture(["red", "green", "blue"])
    one = run(scene, gt)
    assert one["relation_f1"] == one["object_f1"] == 100 and one["position_mean_pixels"] == 0
    checks["identity_fixture_not_a_render_roundtrip"] = True
    shifted = copy.deepcopy(scene)
    for o in shifted["objects"]:
        o["location"][0] += 10
        o["location"][1] += 5
    value = run(shifted, gt)
    assert value["relation_f1"] == 100 and value["position_mean_pixels"] > 0
    checks["translation_needs_continuous_position_companion"] = True
    mirror = copy.deepcopy(scene)
    for o in mirror["objects"]:
        o["location"][0] *= -1
    assert run(mirror, gt)["relation_f1"] == 0
    checks["left_right_reflection_penalized"] = True
    missing = {"objects": [scene["objects"][0], scene["objects"][2]]}
    value = run(missing, gt)
    assert value["relation_f1"] == 50 and value["strict_neighbor_accuracy_corrected"] == 50
    assert value["unmatched_gt_indices"] == [1]
    checks["missing_object_keeps_all_gt_edges_in_denominator"] = True
    extra = copy.deepcopy(scene)
    extra["objects"].append({"name": "yellow small rubber sphere", "location": [3, 0, .5], "material": {"metallic": 0}})
    assert math.isclose(run(extra, gt)["relation_f1"], 100*2/3)
    checks["extra_object_false_positive_edges_penalized"] = True
    order = [2, 0, 1]
    renamed = copy.deepcopy(gt)
    renamed["objects"] = [gt["objects"][i] for i in order]
    old_to_new = {old: new for new, old in enumerate(order)}
    renamed["relationships"] = {r: [[old_to_new[j] for j in gt["relationships"][r][i]] for i in order] for r in score.RELATIONS}
    assert run(missing, renamed)["relation_f1"] == 50
    assert run(missing, renamed)["strict_neighbor_accuracy_corrected"] == 50
    checks["sparse_gt_ids_and_renaming_invariant"] = True
    same, same_gt = fixture(["gray", "gray"])
    same_gt["objects"][1]["material"] = "metal"
    same["objects"][0]["name"] = "gray small metal sphere"
    same["objects"][0]["material"]["metallic"] = 1
    # Swapped materials: do not use proximity to hide an identity/relationship swap.
    swapped = run(same, same_gt)
    assert swapped["relation_f1"] == 0
    assert [(m["pred_index"], m["gt_index"]) for m in swapped["matches"]] == [(0, 1), (1, 0)]
    checks["material_identity_precedes_position"] = True
    identical, identical_gt = fixture(["gray", "gray"])
    identical["objects"].reverse()
    assert run(identical, identical_gt)["relation_f1"] == 100
    checks["indistinguishable_instances_permutation_allowed"] = True
    bad = copy.deepcopy(scene)
    bad["objects"][0]["name"] = "yellow green small sphere"
    scored = run(bad, gt)
    assert scored["matched_objects"] == 2 and len(scored["unresolved_pred_identity"]) == 1
    checks["ambiguous_name_not_resolved_using_gt"] = True
    assert score.unavailable_state({"http_status": 200, "content": ""}, "G3_image", None, {}) == "empty_response"
    assert score.unavailable_state({"http_status": 200, "content": "not json"}, "G3_image", None, {}) == "model_output_invalid"
    assert score.unavailable_state(None, "G2_note", {"content": ""}, {}) == "blocked_by_empty_note"
    assert score.unavailable_state(None, "G3_image", None, {}) == "not_run"
    checks["transport_and_semantic_failures_distinct"] = True
    cache = json.loads((score.OUT / "geometry_cache.json").read_text())
    max_error = 0
    for row in cache["records"]:
        source = json.loads((score.ROOT / row["source_path"]).read_text())
        assert score.digest(score.ROOT / row["source_path"]) == row["source_sha256"]
        for axis in [row["right_direction"], row["behind_direction"]]:
            assert math.isclose(sum(v*v for v in axis), 1, abs_tol=1e-6)
        assert abs(sum(a*b for a,b in zip(row["right_direction"], row["behind_direction"]))) < 1e-6
        for obj, point in zip(source["scene"]["objects"], row["objects"]):
            max_error = max(max_error, math.dist(project(obj["location"]), point["pixel_center"]))
    assert max_error < .02
    checks["all_actual_blender_projections_match_analytic_fixed_camera"] = True
    audit = {"checks": checks, "checks_passed": len(checks), "geometry_records": len(cache["records"]),
             "max_projection_difference_pixels": max_error, "scope": "metric fixtures and actual projection export; not a GT image render roundtrip"}
    (score.OUT / "scorer_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
