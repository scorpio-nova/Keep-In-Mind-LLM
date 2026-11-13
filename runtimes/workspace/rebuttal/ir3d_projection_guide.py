"""Run inside Blender: verify public renderer geometry using synthetic points only."""
import importlib.util
import json
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

ROOT = Path(__file__).resolve().parent / "ir3d_pilot"
spec = importlib.util.spec_from_file_location("builder", ROOT / "sources/pipeline_create_scene.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
builder.clear_scene()
camera = {"name": "MainCamera", "location": [0, -10, 5], "rotation_euler": [65, 0, 0],
          "lens": 50, "sensor_width": 36, "sensor_height": 36, "clip_start": 0.1, "clip_end": 100}
cam = builder.create_camera(camera)
scene = bpy.context.scene
scene.render.resolution_x = 480
scene.render.resolution_y = 320
scene.render.resolution_percentage = 100
bpy.context.view_layer.update()
rows = []
for point in [[0, 0, 0], [0, 0, 1], [-2, 0, 1], [2, 0, 1], [0, -2, 1], [0, 2, 1]]:
    p = world_to_camera_view(scene, cam, Vector(point))
    rows.append({"world": point, "pixel_center_top_left_origin": [round(p.x * 480, 2), round((1-p.y) * 320, 2)], "depth": round(p.z, 4)})
(ROOT / "projection_guide.json").write_text(json.dumps({"camera": camera, "resolution": [480, 320],
    "scope": "Synthetic public-camera calibration; no dataset coordinates, images or annotations used", "points": rows}, indent=2))
print(json.dumps(rows))
