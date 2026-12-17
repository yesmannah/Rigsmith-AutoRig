"""Render a small front + side workbench thumbnail of each model (rest/bind pose).

Usage:
  blender -b --factory-startup -P thumbs.py -- <out_dir> <model> [<model> ...]
Writes <out_dir>/<parentfolder>.png and prints the same CHECK line as check.py.
"""
import os
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check  # noqa: E402  (check.main() only runs when "--" args are models; guarded below)


def setup_cam(lo, hi, side):
    c = (lo + hi) / 2
    d = hi - lo
    cam_data = bpy.data.cameras.new("cam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = max(d.x, d.y, d.z) * 1.1
    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    dist = max(d) * 3 + 1
    if side:
        cam.location = (c.x + dist, c.y, c.z)
        cam.rotation_euler = (1.5708, 0, 1.5708)
    else:
        cam.location = (c.x, c.y - dist, c.z)
        cam.rotation_euler = (1.5708, 0, 0)
    cam_data.clip_end = dist * 3
    bpy.context.scene.camera = cam
    return cam


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    out = argv[0]
    os.makedirs(out, exist_ok=True)
    for f in argv[1:]:
        check.reset()
        name = os.path.basename(os.path.dirname(os.path.abspath(f)))
        try:
            check.do_import(os.path.abspath(f))
            n, v, h, w, dp, arm = check.stats()
            names = ",".join(sorted(o.name for o in bpy.context.scene.objects if o.type == "MESH")[:6])
            print("CHECK %s | ok=1 meshes=%d verts=%d height=%.4f width=%.4f depth=%.4f armature=%d names=%s"
                  % (f, n, v, h, w, dp, int(arm), names), flush=True)
            # put armatures in rest position so the thumbnail shows the bind pose
            for o in bpy.context.scene.objects:
                if o.type == "ARMATURE":
                    o.data.pose_position = "REST"
            lo = Vector((1e30,) * 3); hi = Vector((-1e30,) * 3)
            for o in bpy.context.scene.objects:
                if o.type != "MESH":
                    continue
                for v_ in o.data.vertices:
                    p = o.matrix_world @ v_.co
                    lo = Vector(map(min, lo, p)); hi = Vector(map(max, hi, p))
            sc = bpy.context.scene
            sc.render.engine = "BLENDER_WORKBENCH"
            sc.render.resolution_x = 256
            sc.render.resolution_y = 256
            sc.display.shading.color_type = "TEXTURE"
            for side in (False, True):
                setup_cam(lo, hi, side)
                sc.render.filepath = os.path.join(out, name + ("_s" if side else "_f") + ".png")
                bpy.ops.render.render(write_still=True)
        except Exception as e:  # noqa
            print("CHECK %s | ok=0 error=%s" % (f, str(e).replace("\n", " ")[:300]), flush=True)


main()
