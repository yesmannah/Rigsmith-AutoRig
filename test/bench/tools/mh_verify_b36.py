"""Run in Blender 3.6: blender -b --factory-startup -P mh_verify_b36.py -- <gen_manifest.json> <out_json>
Imports each GLB into an empty scene and records mesh object count, vertex count, bbox height, armature presence."""
import bpy, json, sys
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
items = json.load(open(args[0], encoding="utf8"))
res = []
for it in items:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        bpy.ops.import_scene.gltf(filepath=it["file"])
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
        zs = []
        nv = 0
        for o in meshes:
            nv += len(o.data.vertices)
            for c in o.bound_box:
                zs.append((o.matrix_world @ Vector(c)).z)
        r = dict(name=it["name"], ok=True, meshes=len(meshes), vertices=nv,
                 height=round(max(zs) - min(zs), 4), had_rig=bool(arms))
    except Exception as e:
        r = dict(name=it["name"], ok=False, error=str(e))
    print("VERIFY", r)
    res.append(r)
json.dump(res, open(args[1], "w", encoding="utf8"), indent=1)
