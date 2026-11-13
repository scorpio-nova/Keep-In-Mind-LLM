"""Run in Blender: export actual camera projections without rendering or API calls."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

arguments = sys.argv[sys.argv.index("--") + 1:]
ROOT = Path(arguments[1]).resolve() if len(arguments) > 1 else Path(__file__).resolve().parent / "ir3d_pilot"
spec = importlib.util.spec_from_file_location("ir3d_builder", ROOT / "sources/pipeline_create_scene.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
output = Path(arguments[0])
rows = []
for result_path in sorted((ROOT / "runs").glob("*/results.json")):
    run = result_path.parent
    if (run / "EXCLUDE_FROM_DASHBOARD").exists():
        continue
    report = json.loads(result_path.read_text())
    run_id = report.get("run_id", report["model"])
    for path in sorted((run / "requests").glob("*.json")):
        try:
            record = json.loads(path.read_text())
        except ValueError:
            continue  # An active runner may still be saving a request; refresh later.
        if not record.get("valid_scene"):
            continue
        data = record["scene"]
        builder.clear_scene()
        cam = builder.create_camera(data["camera"])
        if cam is None:
            raise ValueError(f"Invalid camera: {path}")
        scene = bpy.context.scene
        scene.render.resolution_x = 480
        scene.render.resolution_y = 320
        scene.render.resolution_percentage = 100
        scene.render.pixel_aspect_x = 1
        scene.render.pixel_aspect_y = 1
        bpy.context.view_layer.update()
        rotation = cam.matrix_world.to_quaternion()
        right = rotation @ Vector((1, 0, 0))
        behind = rotation @ Vector((0, 0, -1))
        right.z = behind.z = 0
        right.normalize()
        behind.normalize()
        objects = []
        for index, obj in enumerate(data["objects"]):
            point = world_to_camera_view(scene, cam, Vector(obj["location"]))
            objects.append({"index": index, "name": obj["name"],
                            "pixel_center": [float(point.x * 480), float((1-point.y) * 320)],
                            "camera_depth": float(point.z),
                            "renderer_shape": builder.determine_shape(obj["name"]).lower()})
        rows.append({"run_id": run_id, "case_id": record["case_id"], "arm": record["stage"],
                     "source_path": str(path.relative_to(ROOT)),
                     "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "right_direction": list(right), "behind_direction": list(behind), "objects": objects})
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps({"blender_version": bpy.app.version_string, "resolution": [480, 320],
                              "method": "world_to_camera_view; actual saved camera; no scene rendering",
                              "records": rows}, indent=2))
print(json.dumps({"geometry_records": len(rows), "output": str(output)}))
