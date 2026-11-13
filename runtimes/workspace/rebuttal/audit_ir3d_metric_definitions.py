"""Audit metric definitions and GT geometry, without scoring model capabilities.

This deliberately does not choose object correspondences or report benchmark scores.
"""
import ast
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "ir3d_pilot"
RELATIONS = ("left", "right", "front", "behind")
CANONICAL = {"right": [1, 0, 0], "left": [-1, 0, 0],
             "behind": [0, 1, 0], "front": [0, -1, 0]}


def load_function(path, name):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    scope = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


def edges(relationships):
    # CLEVR convention: (i, r, j) means object j is r of object i.
    return {(i, r, j) for r in RELATIONS for i, targets in enumerate(relationships[r]) for j in targets}


def graph_f1(reference, prediction):
    tp = len(reference & prediction)
    fp, fn = len(prediction - reference), len(reference - prediction)
    return {"tp": tp, "fp": fp, "fn": fn,
            "f1": 2 * tp / (2 * tp + fp + fn) if reference or prediction else 0.0}


def main():
    compute = load_function(ROOT / "metric_research/clevr_render_images.py", "compute_all_relationships")
    official = load_function(ROOT / "sources/pipeline_eval_utils.py", "evaluate_spatial_rule_sets")
    gt_checks = []
    for path in sorted((ROOT / "ground_truth").glob("*.json")):
        gt = json.loads(path.read_text())
        expected = edges(gt["relationships"])
        regenerated = edges(compute(gt, eps=0.2))
        assert expected == regenerated
        canonical_objects = [{"3d_coords": [sum(a*b for a, b in zip(o["3d_coords"], gt["directions"][axis]))
                                             for axis in ("right", "behind")] + [o["3d_coords"][2]]}
                             for o in gt["objects"]]
        aligned = edges(compute({"objects": canonical_objects, "directions": CANONICAL}, eps=0.2))
        assert aligned == expected
        raw_as_canonical = edges(compute({"objects": gt["objects"], "directions": CANONICAL}, eps=0.2))
        gt_checks.append({"case_id": path.stem, "objects": len(gt["objects"]), "gt_edges": len(expected),
                          "regenerated_gt_exact": True, "camera_basis_transform_exact": True,
                          "incorrect_raw_xyz_comparison_f1": graph_f1(expected, raw_as_canonical)["f1"]})

    # A transparent one-axis three-object example, away from all tie thresholds.
    locations = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    relation = compute({"objects": [{"3d_coords": x} for x in locations], "directions": CANONICAL})
    reference = edges(relation)
    controls = {}
    for name, coords, ids in [
        ("identity", locations, [0, 1, 2]),
        ("translation_preserves_relations", [[x+10, y+5, z] for x, y, z in locations], [0, 1, 2]),
        ("left_right_reflection", [[-x, y, z] for x, y, z in locations], [0, 1, 2]),
        ("missing_middle_object", [locations[0], locations[2]], [0, 2]),
        ("extra_object", locations+[[3, 0, 0]], [0, 1, 2, "extra_0"]),
    ]:
        local = edges(compute({"objects": [{"3d_coords": x} for x in coords], "directions": CANONICAL}))
        prediction = {(ids[i], r, ids[j]) for i, r, j in local}
        controls[name] = graph_f1(reference, prediction)
    assert controls["identity"]["f1"] == 1
    assert controls["translation_preserves_relations"]["f1"] == 1
    assert controls["left_right_reflection"]["f1"] == 0
    assert controls["missing_middle_object"]["f1"] == 0.5
    assert math.isclose(controls["extra_object"]["f1"], 2/3)

    # Rename GT indices, preserving the same physical missing object and all geometry.
    # A metric should be invariant to these arbitrary object-index permutations.
    permuted_scores = []
    for old_order in itertools.permutations(range(3)):
        renamed_locations = [locations[old] for old in old_order]
        renamed_gt = compute({"objects": [{"3d_coords": x} for x in renamed_locations], "directions": CANONICAL})
        predictions = [[locations[old], new] for new, old in enumerate(old_order) if old != 1]
        score = official(predictions, renamed_gt)["overall"]["accuracy"]
        permuted_scores.append({"new_index_to_old_index": list(old_order), "official_rule_set_accuracy": score})
    assert len({r["official_rule_set_accuracy"] for r in permuted_scores}) > 1
    result = {"scope": "definition checks and synthetic controls; no model benchmark scores",
              "clevr_eps": 0.2, "gt_checks": gt_checks, "relation_f1_synthetic_controls": controls,
              "frozen_official_sparse_id_counterexample": permuted_scores}
    (ROOT / "metric_research/definition_audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"gt_scenes_passed": len(gt_checks), "controls": controls,
                      "frozen_official_same_scene_scores_after_id_renaming": sorted({r["official_rule_set_accuracy"] for r in permuted_scores})}))


if __name__ == "__main__":
    main()
