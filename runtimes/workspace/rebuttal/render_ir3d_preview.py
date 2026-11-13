"""Run inside Blender: shared upstream object builder with explicit preview settings."""
import importlib.util
import json
from pathlib import Path
import sys

import bpy

ROOT = Path(__file__).resolve().parent / "ir3d_pilot"
spec = importlib.util.spec_from_file_location("ir3d_upstream_renderer", ROOT / "sources/pipeline_create_scene.py")
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)
arg_index = sys.argv.index("--") + 1
args = sys.argv[arg_index:]
source, output = Path(args[0]), Path(args[1])
data = json.loads(source.read_text())
renderer.clear_scene()
if not renderer.create_camera(data["camera"]):
    raise ValueError("Invalid camera")
for obj in data["objects"]:
    if not renderer.create_object(obj):
        raise ValueError("Object construction failed")
renderer.setup_lighting(data["lighting"])
# Common preview background, not part of the model prediction or official metric pipeline.
bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, 0))
floor = bpy.context.active_object
floor.name = "PreviewGround"
mat = bpy.data.materials.new("PreviewGroundMaterial")
mat.use_nodes = True
mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.38, 0.38, 0.38, 1)
mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.8
floor.data.materials.append(mat)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 32
scene.cycles.seed = 20261108
scene.render.resolution_x = 480
scene.render.resolution_y = 320
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = str(output.resolve())
output.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.render.render(write_still=True)
print(json.dumps({"rendered": str(output), "objects": len(data["objects"]), "samples": 32,
                  "preview_added_ground": True, "blender_version": bpy.app.version_string}))
