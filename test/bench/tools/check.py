"""Import a model into an empty Blender scene and print basic stats.

Usage:
  blender -b --factory-startup --python-exit-code 1 -P check.py -- <model> [<model> ...]

Prints one line per model:
  CHECK <path> | ok=1 meshes=N verts=N height=H width=W depth=D armature=0/1
Only imports files; never executes anything from the model folder.
"""
import os
import sys

import bpy
from mathutils import Vector


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def do_import(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=path)
        else:
            bpy.ops.import_scene.obj(filepath=path)
    elif ext == ".dae":
        bpy.ops.wm.collada_import(filepath=path)
    else:
        raise RuntimeError("unsupported extension " + ext)


def stats():
    dg = bpy.context.evaluated_depsgraph_get()
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    arm = any(o.type == "ARMATURE" for o in bpy.context.scene.objects)
    verts = 0
    lo = Vector((1e30, 1e30, 1e30))
    hi = Vector((-1e30, -1e30, -1e30))
    for o in meshes:
        verts += len(o.data.vertices)
        # bbox of the rest (bind) mesh in world space, ignoring armature deformation
        mw = o.matrix_world
        for v in o.data.vertices:
            p = mw @ v.co
            lo.x = min(lo.x, p.x); lo.y = min(lo.y, p.y); lo.z = min(lo.z, p.z)
            hi.x = max(hi.x, p.x); hi.y = max(hi.y, p.y); hi.z = max(hi.z, p.z)
    if not meshes:
        return len(meshes), 0, 0.0, 0.0, 0.0, arm
    d = hi - lo
    return len(meshes), verts, d.z, d.x, d.y, arm


def main():
    argv = sys.argv
    files = argv[argv.index("--") + 1:] if "--" in argv else []
    failed = 0
    for f in files:
        reset()
        try:
            do_import(os.path.abspath(f))
            n, v, h, w, dp, arm = stats()
            names = ",".join(sorted(o.name for o in bpy.context.scene.objects if o.type == "MESH")[:6])
            print("CHECK %s | ok=1 meshes=%d verts=%d height=%.4f width=%.4f depth=%.4f armature=%d names=%s"
                  % (f, n, v, h, w, dp, int(arm), names), flush=True)
        except Exception as e:  # noqa
            failed += 1
            print("CHECK %s | ok=0 error=%s" % (f, str(e).replace("\n", " ")[:300]), flush=True)
    if failed and len(files) == 1:
        sys.exit(1)


if __name__ == "__main__":
    main()
