"""
Rigsmith AutoRig core - runs INSIDE Blender (background mode).

Pipeline
  1. import      : load mesh (fbx/obj/glb/gltf/stl/ply/dae/blend), bake transforms
  2. orient      : fix side-facing / back-facing models (front = -Y, up = +Z)
  3. voxel       : surface sampling -> voxel grid -> solid fill -> distance transform
  4. joints      : geodesic extremities (head, hands, feet) + centerline paths
                   -> anatomical landmark rules -> joint positions
  5. armature    : humanoid skeleton (Mixamo/Unity-compatible bone names)
  6. skin        : geodesic voxel binding (default) or Blender bone-heat
  7. validate    : test pose, edge-stretch check, preview render
  8. export      : FBX / GLB / BLEND

Usage
  blender -b --factory-startup --python-exit-code 1 -P autorig_core.py -- \
      --input model.glb --outdir out --formats fbx,glb
  blender -b --factory-startup -P autorig_core.py -- --make-sample out/sample.glb [--apose] [--sample-style chibi]
"""
import sys
import os
import json
import math
import time
import argparse
import traceback

import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import autorig_anim  # noqa: E402  (test animation library, next to this file)
import autorig_extras  # noqa: E402  (optional bones, export options, retargeting)
import bpy
import bmesh
from mathutils import Vector, Matrix

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

T0 = time.time()
STAGES = ["import", "orient", "voxel", "joints", "armature", "skin", "validate", "export"]


def log(msg):
    print(f"[AutoRig {time.time() - T0:6.1f}s] {msg}", flush=True)


def stage(key):
    print(f"@@STAGE {STAGES.index(key) + 1}/{len(STAGES)} {key}", flush=True)


class RigError(Exception):
    pass


# ----------------------------------------------------------------------------
# Skeleton definition (Mixamo / Unity Humanoid compatible names)
# character's LEFT = +X  (model faces -Y)
# ----------------------------------------------------------------------------
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def is_finger(name):
    return any(name.startswith(s + "Hand" + f) for s in ("Left", "Right") for f in FINGERS)


def bone_table(J=None):
    J = J or {}
    t = [
        ("Hips", "Hips", "Spine", None, False),
        ("Spine", "Spine", "Spine1", "Hips", True),
        ("Spine1", "Spine1", "Spine2", "Spine", True),
        ("Spine2", "Spine2", "Neck", "Spine1", True),
        ("Neck", "Neck", "Head", "Spine2", True),
        ("Head", "Head", "HeadTop", "Neck", True),
    ]
    for s in ("Left", "Right"):
        t += [
            (s + "Shoulder", s + "Shoulder", s + "Arm", "Spine2", False),
            (s + "Arm", s + "Arm", s + "ForeArm", s + "Shoulder", True),
            (s + "ForeArm", s + "ForeArm", s + "Hand", s + "Arm", True),
            (s + "Hand", s + "Hand", s + "HandEnd" if s + "HandEnd" in J else s + "HandTip", s + "ForeArm", True),
            (s + "UpLeg", s + "UpLeg", s + "Leg", "Hips", False),
            (s + "Leg", s + "Leg", s + "Foot", s + "UpLeg", True),
            (s + "Foot", s + "Foot", s + "ToeBase", s + "Leg", True),
            (s + "ToeBase", s + "ToeBase", s + "ToeEnd", s + "Foot", True),
        ]
        for f in FINGERS:
            k = s + "Hand" + f
            if k + "1" not in J:
                continue
            for i in (1, 2, 3):
                t.append((f"{k}{i}", f"{k}{i}", f"{k}{i + 1}", s + "Hand" if i == 1 else f"{k}{i - 1}", i > 1))
    if J and "LeftUpLeg" not in J or J and "LeftForeArm" not in J:  # partial skeleton (bust)
        t = [e for e in t if e[1] in J and e[2] in J]
    return t


# ----------------------------------------------------------------------------
# Scene / IO helpers
# ----------------------------------------------------------------------------
def clear_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.armatures, bpy.data.cameras, bpy.data.actions):
        for d in list(coll):
            if d.users == 0:
                coll.remove(d)


def _call_first(op_names, **kw):
    last = None
    for name in op_names:
        mod, op = name.split(".")
        try:
            fn = getattr(getattr(bpy.ops, mod), op)
            fn(**kw)
            return name
        except Exception as e:  # missing operator or import error
            last = e
    raise RigError(f"import/export failed ({', '.join(op_names)}): {last}")


def import_model(path):
    if not os.path.isfile(path):
        raise RigError(f"input file not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".blend":
        with bpy.data.libraries.load(path, link=False) as (src, dst):
            dst.objects = list(src.objects)
        for o in dst.objects:
            if o is not None:
                bpy.context.scene.collection.objects.link(o)
        return
    table = {
        ".fbx": ["import_scene.fbx"],
        ".obj": ["wm.obj_import", "import_scene.obj"],
        ".glb": ["import_scene.gltf"],
        ".gltf": ["import_scene.gltf"],
        ".stl": ["wm.stl_import", "import_mesh.stl"],
        ".ply": ["wm.ply_import", "import_mesh.ply"],
        ".dae": ["wm.collada_import"],
    }
    if ext not in table:
        raise RigError(f"unsupported format: {ext}")
    if ext in (".glb", ".gltf"):
        import_gltf_robust(path)
        return
    used = _call_first(table[ext], filepath=path)
    log(f"imported with {used}")


# glTF extensions the Blender importer may not know; geometry never depends on them
_GLTF_SAFE_DROP = {"EXT_texture_webp", "KHR_texture_basisu", "EXT_texture_avif", "KHR_materials_variants",
                   "MSFT_texture_dds", "KHR_texture_transform", "VRMC_vrm", "VRMC_springBone",
                   "VRMC_node_constraint", "VRMC_materials_mtoon", "VRM"}


def _gltf_read(path):
    """-> (json dict, bin chunk or None)"""
    import struct
    data = open(path, "rb").read()
    if data[:4] != b"glTF":
        return json.loads(data.decode("utf-8")), None
    length = struct.unpack_from("<I", data, 8)[0]
    off, js, binc = 12, None, None
    while off < length:
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == 0x4E4F534A:
            js = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            binc = chunk
        off += 8 + clen
    return js, binc


def _gltf_write(path, js, binc, src_dir):
    import struct
    if binc is None:  # .gltf: keep external buffers resolvable
        for b in js.get("buffers", []):
            u = b.get("uri", "")
            if u and not u.startswith("data:") and not os.path.isabs(u):
                b["uri"] = os.path.join(src_dir, u).replace("\\", "/")
        for im in js.get("images", []):
            u = im.get("uri", "")
            if u and not u.startswith("data:") and not os.path.isabs(u):
                im["uri"] = os.path.join(src_dir, u).replace("\\", "/")
        open(path, "w", encoding="utf-8").write(json.dumps(js))
        return
    jb = json.dumps(js, separators=(",", ":")).encode("utf-8")
    jb += b" " * (-len(jb) % 4)
    bb = binc + b"\0" * (-len(binc) % 4)
    total = 12 + 8 + len(jb) + 8 + len(bb)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<II", len(jb), 0x4E4F534A) + jb)
        f.write(struct.pack("<II", len(bb), 0x004E4942) + bb)


def import_gltf_robust(path):
    """glTF import with two fallbacks:
    1) unsupported *required* extensions (e.g. EXT_texture_webp on Blender 3.6) -> drop them (textures only)
    2) importer crash on a broken skin (joint index out of range) -> import the bare geometry without skins"""
    import tempfile
    try:
        bpy.ops.import_scene.gltf(filepath=path)
        log("imported with import_scene.gltf")
        return
    except Exception as e:
        first = str(e)
    clear_scene()
    js, binc = _gltf_read(path)
    tmp = os.path.join(tempfile.gettempdir(), f"_autorig_{os.getpid()}" + os.path.splitext(path)[1])
    req = js.get("extensionsRequired", [])
    drop = [x for x in req if x in _GLTF_SAFE_DROP or "texture" in x.lower()]
    tries = []
    if drop:
        tries.append(("unsupported extension(s) " + ", ".join(drop), False))
    tries.append(("broken skin data -> importing geometry only", True))
    last = first
    for why, strip_skin in tries:
        j2 = json.loads(json.dumps(js))
        j2["extensionsRequired"] = [x for x in req if x not in drop]
        if not j2["extensionsRequired"]:
            j2.pop("extensionsRequired")
        if strip_skin:
            j2.pop("skins", None)
            j2.pop("animations", None)
            for n in j2.get("nodes", []):
                n.pop("skin", None)
            for m in j2.get("meshes", []):
                for p in m.get("primitives", []):
                    for k in [k for k in p.get("attributes", {}) if k.startswith(("JOINTS_", "WEIGHTS_"))]:
                        del p["attributes"][k]
        _gltf_write(tmp, j2, binc, os.path.dirname(os.path.abspath(path)))
        try:
            bpy.ops.import_scene.gltf(filepath=tmp)
            log(f"glTF import retried ({why}): ok")
            return
        except Exception as e:
            last = str(e)
            clear_scene()
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
    raise RigError(f"glTF import failed: {first.splitlines()[0][:200]} / retry: {last.splitlines()[0][:200]}")


def _rig_of(o):
    """the armature a mesh belongs to (modifier or parent chain), or None"""
    for m in o.modifiers:
        if m.type == "ARMATURE" and m.object is not None:
            return m.object
    p = o.parent
    while p is not None:
        if p.type == "ARMATURE":
            return p
        p = p.parent
    return None


def _bbox(objs):
    V = np.concatenate([np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in objs])
    return V.min(0), V.max(0)


def pick_character(meshes):
    """A scene file (a room with furniture and a character): keep only the character.
    The character is the mesh set that belongs to an armature; only used when the rest
    of the file is much bigger than it, so a rigged character with an unrigged prop in
    its hand keeps the prop."""
    rigs = {}
    for o in meshes:
        r = _rig_of(o)
        if r is not None:
            rigs.setdefault(r, []).append(o)
    if not rigs:
        return meshes
    char = max(rigs.values(), key=lambda v: sum(len(o.data.vertices) for o in v))
    rest = [o for o in meshes if o not in char]
    if not rest:
        return meshes
    a0, a1 = _bbox(char)
    b0, b1 = _bbox(meshes)
    if np.prod(np.maximum(b1 - b0, 1e-9)) < 4 * np.prod(np.maximum(a1 - a0, 1e-9)):
        return meshes
    for o in rest:
        bpy.data.objects.remove(o, do_unlink=True)
    log(f"scene file: kept the character ({len(char)} meshes of the rig), removed {len(rest)} scene object(s)")
    return char


def prepare_meshes():
    """Bake world transforms into mesh data, drop old rigs."""
    scene = bpy.context.scene
    meshes = [o for o in scene.objects if o.type == "MESH" and len(o.data.vertices) > 0]
    if not meshes:
        raise RigError("no mesh found in the file")
    meshes = pick_character(meshes)
    # put any existing rig into its rest pose first: objects parented to bones
    # (e.g. rigid robot parts) otherwise keep whatever animation frame was active
    rigs = [o for o in scene.objects if o.type == "ARMATURE"]
    for a in rigs:
        if a.animation_data:
            a.animation_data_clear()
        for pb in a.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        a.data.pose_position = "REST"
    if rigs:
        bpy.context.view_layer.update()
    for o in meshes:
        mw = o.matrix_world.copy()
        had_rig = False
        for m in list(o.modifiers):
            if m.type == "ARMATURE":
                o.modifiers.remove(m)
                had_rig = True
        if o.parent is not None and o.parent.type == "ARMATURE":
            had_rig = True
        o.parent = None
        if o.data.users > 1:
            o.data = o.data.copy()
        o.data.transform(mw, shape_keys=True)
        if mw.determinant() < 0:
            bm = bmesh.new()
            bm.from_mesh(o.data)
            bmesh.ops.reverse_faces(bm, faces=bm.faces)
            bm.to_mesh(o.data)
            bm.free()
        o.matrix_world = Matrix.Identity(4)
        if had_rig:
            o.vertex_groups.clear()
    for o in list(scene.objects):
        if o not in meshes:
            bpy.data.objects.remove(o, do_unlink=True)
    # animation of the old rig no longer fits the new skeleton; the glTF exporter
    # would otherwise bake every one of these actions into the output
    n_act = len(bpy.data.actions)
    for act in list(bpy.data.actions):
        bpy.data.actions.remove(act)
    for o in meshes:
        if o.animation_data:
            o.animation_data_clear()
    if n_act:
        log(f"removed {n_act} old animation action(s)")
    nv = sum(len(o.data.vertices) for o in meshes)
    log(f"{len(meshes)} mesh object(s), {nv} vertices")
    return meshes


def mesh_verts(o):
    n = len(o.data.vertices)
    a = np.empty(n * 3, np.float64)
    o.data.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def all_verts(meshes):
    return np.concatenate([mesh_verts(o) for o in meshes])


def all_normals(meshes):
    out = []
    for o in meshes:
        a = np.empty(len(o.data.vertices) * 3, np.float64)
        o.data.vertices.foreach_get("normal", a)
        out.append(a.reshape(-1, 3))
    return np.concatenate(out)


FOLLOWERS = []  # objects split off the character (base, animal) that must turn with it


XFORM = [Matrix.Identity(4)]  # every transform applied to the meshes since import (replayed by --joints)


def transform_meshes(meshes, M):
    XFORM[0] = M @ XFORM[0]
    for o in list(meshes) + [f for f in FOLLOWERS if f not in meshes]:
        o.data.transform(M, shape_keys=True)
        o.data.update()


def rotate_about_center(meshes, deg):
    V = all_verts(meshes)
    c = 0.5 * (V.min(0) + V.max(0))
    c = Vector((c[0], c[1], 0.0))
    M = Matrix.Translation(c) @ Matrix.Rotation(math.radians(deg), 4, "Z") @ Matrix.Translation(-c)
    transform_meshes(meshes, M)


def rotate_axis(meshes, deg, axis):
    V = all_verts(meshes)
    c = Vector((0.5 * (V.min(0) + V.max(0))).tolist())
    M = Matrix.Translation(c) @ Matrix.Rotation(math.radians(deg), 4, axis) @ Matrix.Translation(-c)
    transform_meshes(meshes, M)


def apply_turn(meshes, a):
    """--turn: rotation chosen by the user in the GUI (row-major 3x3), about the bounding-box
    centre, keeping the model on its floor. Turns automatic orientation off."""
    if not getattr(a, "turn", None):
        return
    R = np.array([float(x) for x in a.turn.split(",")], float).reshape(3, 3)
    if np.allclose(R, np.eye(3)):
        return
    V = all_verts(meshes)
    c = 0.5 * (V.min(0) + V.max(0))
    z0 = V[:, 2].min()
    z1 = ((V - c) @ R.T + c)[:, 2].min()
    M = Matrix.Translation(Vector((0, 0, z0 - z1))) @ Matrix.Translation(Vector(c.tolist())) \
        @ Matrix(R.tolist()).to_4x4() @ Matrix.Translation(Vector((-c).tolist()))
    transform_meshes(meshes, M)
    a.no_orient = True
    log("orientation set by the user -> automatic orientation off")


def is_lying(meshes):
    V = all_verts(meshes)
    ext = V.max(0) - V.min(0)
    return ext[2] < 0.6 * max(ext[0], ext[1])


# ways to stand a lying model up (axis, degrees); a T-pose lying on its back has arm span ~ height,
# so the longest axis is not reliable -> try each until the joint detector accepts the result
STAND_UP = [("X", 90), ("X", -90), ("Y", -90), ("Y", 90)]


def detect_lying(meshes, res):
    """Model lying down (bind pose not upright): try the 4 ways of standing it up."""
    V = all_verts(meshes)
    ext = V.max(0) - V.min(0)
    order = STAND_UP if ext[1] >= ext[0] else STAND_UP[2:] + STAND_UP[:2]
    last, best = None, None
    for axis, deg in order:
        rotate_axis(meshes, deg, axis)
        log(f"model is lying -> trying to stand it up ({axis} {deg:+d} deg)")
        side = orient_side(meshes)
        try:
            vox = build_voxels(meshes, res)
            J, info = detect_joints(vox)
            nw = len(anatomy_check(J, vox["H"])[0]) + standing_check(J)
            off = off_skeleton_mass(J, vox)
            fg = np.linalg.norm(J["LeftFoot"] - J["RightFoot"]) / vox["H"]
            log(f"  -> skeleton found, {nw} anatomy warning(s), off-skeleton {off:.2f}, feet apart {fg:.2f} H")
            # compare all four: a wrong way up can also look plausible by proportions,
            # but leaves much of the body far from the bones
            key = (nw, round(off, 2))
            if best is None or key < best[0]:
                best = (key, axis, deg, side)
        except RigError as e:
            last = e
        if side:
            rotate_about_center(meshes, -90)
        rotate_axis(meshes, -deg, axis)
    if best is None:
        raise last
    _, axis, deg, side = best
    rotate_axis(meshes, deg, axis)
    if side:
        rotate_about_center(meshes, 90)
    vox = build_voxels(meshes, res)
    J, info = detect_joints(vox)
    return vox, J, info


def orient_side(meshes):
    V = all_verts(meshes)
    ext = V.max(0) - V.min(0)
    if ext[1] > ext[0] * 1.15:
        log("model seems side-facing -> rotating 90 deg")
        rotate_about_center(meshes, 90)
        return True
    return False


# ----------------------------------------------------------------------------
# Voxel tools (pure numpy)
# ----------------------------------------------------------------------------
class Grid:
    def __init__(self, bmin, bmax, v, pad=3):
        self.v = float(v)
        bmin = np.asarray(bmin, float)
        bmax = np.asarray(bmax, float)
        self.origin = bmin - pad * self.v
        self.shape = tuple(int(x) for x in (np.ceil((bmax - bmin) / self.v).astype(int) + 2 * pad + 1))
        self.axes = [self.origin[i] + (np.arange(self.shape[i]) + 0.5) * self.v for i in range(3)]

    def idx(self, P):
        I = np.floor((np.asarray(P, float) - self.origin) / self.v).astype(np.int64)
        return np.clip(I, 0, np.array(self.shape) - 1)

    def world(self, I):
        return self.origin + (np.asarray(I, float) + 0.5) * self.v


def sole_reach(solid, g, ankle, H, zmin):
    """how much further the sole of this foot reaches in +Y than in -Y, measured from the
    centre of the shin above it: toes reach far ahead of the shin, the heel only a little
    behind, so > 0 means the foot points +Y (model faces backwards). Returns (reach, far end y)."""
    def slab(z0, z1):
        k0, k1 = (int(g.idx([[0, 0, z]])[0, 2]) for z in (z0, z1))
        I = np.argwhere(solid[:, :, max(k0, 0):max(k1, k0 + 1)])
        if not len(I):
            return None
        I[:, 2] += max(k0, 0)
        W = g.world(I)
        return W[np.abs(W[:, 0] - ankle[0]) < 0.06 * H]
    shin = slab(zmin + 0.10 * H, zmin + 0.14 * H)
    sole = slab(zmin, zmin + 0.03 * H)
    if shin is None or sole is None or len(shin) < 4 or len(sole) < 4:
        return 0.0, None
    cy = float(np.median(shin[:, 1]))
    fwd, back = sole[:, 1].max() - cy, cy - sole[:, 1].min()
    return float(fwd - back), float(sole[:, 1].max() if fwd > back else sole[:, 1].min())


def _sl(ax, s):
    t = [slice(None)] * 3
    t[ax] = s
    return tuple(t)


def dilate26(b):
    for ax in range(3):
        n = b.shape[ax]
        c = b.copy()
        c[_sl(ax, slice(1, n))] |= b[_sl(ax, slice(0, n - 1))]
        c[_sl(ax, slice(0, n - 1))] |= b[_sl(ax, slice(1, n))]
        b = c
    return b


def dilate6(b):
    c = b.copy()
    for ax in range(3):
        n = b.shape[ax]
        c[_sl(ax, slice(1, n))] |= b[_sl(ax, slice(0, n - 1))]
        c[_sl(ax, slice(0, n - 1))] |= b[_sl(ax, slice(1, n))]
    return c


def flood_outside(free):
    out = np.zeros_like(free)
    out[0], out[-1] = True, True
    out[:, 0], out[:, -1] = True, True
    out[:, :, 0], out[:, :, -1] = True, True
    out &= free
    cnt = int(out.sum())
    while True:
        for _ in range(4):
            out = dilate6(out) & free
        c2 = int(out.sum())
        if c2 == cnt:
            return out
        cnt = c2


def distance_transform(solid):
    dt = np.zeros(solid.shape, np.int16)
    cur = solid.copy()
    k = 0
    while cur.any():
        k += 1
        dt[cur] = k
        cur = cur & ~dilate26(~cur)
    return dt


def geodesic(solid, seeds, max_steps=None):
    dist = np.full(solid.shape, -1, np.int32)
    front = seeds & solid
    dist[front] = 0
    visited = front.copy()
    step = 0
    while True:
        step += 1
        if max_steps is not None and step > max_steps:
            break
        nb = dilate26(front)
        nb &= solid
        nb &= ~visited
        if not nb.any():
            break
        dist[nb] = step
        visited |= nb
        front = nb
    return dist


def argmax_masked(val, mask):
    if not mask.any():
        return None
    m = np.where(mask, val, np.iinfo(np.int32).min if val.dtype.kind == "i" else -np.inf)
    i = int(np.argmax(m))
    return tuple(int(x) for x in np.unravel_index(i, val.shape))


def sample_surface(meshes, spacing, max_pts=4_000_000):
    rng = np.random.default_rng(0)
    tris = []
    total = 0.0
    for o in meshes:
        me = o.data
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        if nt == 0:
            continue
        t = np.empty(nt * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", t)
        V = mesh_verts(o)
        t = t.reshape(-1, 3)
        a, b, c = V[t[:, 0]], V[t[:, 1]], V[t[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        total += area.sum()
        tris.append((V, a, b, c, area))
    expected = total / spacing ** 2
    if expected > max_pts:
        spacing *= math.sqrt(expected / max_pts)
    pts = []
    for V, a, b, c, area in tris:
        cnt = np.floor(area / spacing ** 2 + rng.random(len(area))).astype(np.int64)
        idx = np.repeat(np.arange(len(area)), cnt)
        r1 = rng.random(len(idx))
        r2 = rng.random(len(idx))
        s = np.sqrt(r1)
        u, v, w = 1 - s, s * (1 - r2), s * r2
        pts.append(V)
        pts.append((a + b + c) / 3.0)
        pts.append((a + b) / 2.0)
        pts.append(a[idx] * u[:, None] + b[idx] * v[:, None] + c[idx] * w[:, None])
    return np.concatenate(pts)


def _pieces(bm):
    """connected pieces of a bmesh: list of vertex lists"""
    bm.verts.ensure_lookup_table()
    seen, out = set(), []
    for v in bm.verts:
        if v.index in seen:
            continue
        stack, part = [v], []
        seen.add(v.index)
        while stack:
            u = stack.pop()
            part.append(u)
            for e in u.link_edges:
                w = e.other_vert(u)
                if w.index not in seen:
                    seen.add(w.index)
                    stack.append(w)
        out.append(part)
    return out


def split_pieces(meshes, choose, suffix):
    """Move the connected pieces for which choose(P, ctx) is true into new objects."""
    V = np.concatenate([mesh_verts(o) for o in meshes])
    ctx = dict(z0=float(V[:, 2].min()), H=float(np.ptp(V[:, 2])), n=len(V), lo=V.min(0), hi=V.max(0), V=V)
    keep, taken = [], []
    for o in meshes:
        Vo = mesh_verts(o)
        # pieces on welded positions (glTF splits vertices at UV seams)
        key = np.round(Vo / (1e-5 * max(ctx["H"], 1e-9))).astype(np.int64)
        _, rep = np.unique(key, axis=0, return_inverse=True)
        rep = rep.reshape(-1)
        ne = len(o.data.edges)
        e = np.empty(ne * 2, np.int64)
        o.data.edges.foreach_get("vertices", e)
        comp = components(int(rep.max()) + 1, np.unique(np.sort(rep[e.reshape(-1, 2)], 1), axis=0))[rep]
        sel = np.zeros(len(Vo), bool)
        for c in np.unique(comp):
            m = comp == c
            if m.sum() >= 3 and choose(Vo[m], ctx):
                sel |= m
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bm.faces.ensure_lookup_table()
        faces = [f for f in bm.faces if sel[f.verts[0].index]] if sel.any() else []
        if not faces:
            bm.free()
            keep.append(o)
            continue
        if len(faces) == len(bm.faces):
            bm.free()
            taken.append(o)
            continue
        bm2 = bm.copy()
        idx = {f.index for f in faces}
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.index in idx], context="FACES")
        bm.to_mesh(o.data)
        bm.free()
        bm2.faces.ensure_lookup_table()
        bmesh.ops.delete(bm2, geom=[f for f in bm2.faces if f.index not in idx], context="FACES")
        me = bpy.data.meshes.new(o.name + suffix)
        bm2.to_mesh(me)
        bm2.free()
        for m in o.data.materials:
            me.materials.append(m)
        ob = bpy.data.objects.new(o.name + suffix, me)
        bpy.context.scene.collection.objects.link(ob)
        taken.append(ob)
        keep.append(o)
    keep = [o for o in keep if len(o.data.vertices)]
    return keep, taken


def _wraps(P, c):
    """True when the piece P wraps around the bottom of the rest of the model, as a
    bust's shoulders wrap around the neck (a base or an animal is stood on / beside)."""
    from mathutils.kdtree import KDTree
    V, H = c["V"], c["H"]
    zt = P[:, 2].max()
    inside = (V[:, 2] < zt) & np.all((V >= P.min(0)) & (V <= P.max(0)), axis=1)
    kd = KDTree(len(P))
    for i, q in enumerate(P):
        kd.insert(q.tolist(), i)
    kd.balance()
    Q = V[inside]
    rest = np.array([q for q in Q[:: max(1, len(Q) // 400)] if kd.find(q.tolist())[2] > 1e-6 * H])
    if len(rest) == 0:
        return False
    low = rest[rest[:, 2] <= np.quantile(rest[:, 2], 0.05)]
    covered = sum(any(P[j][2] > q[2] + 0.03 * H for (_, j, _) in kd.find_range(q.tolist(), 0.06 * H))
                  for q in low)
    if covered > 0.5 * len(low):
        log("bottom piece wraps around the part above it (bust shoulders?) -> kept with the character")
        return True
    return False


def split_base(meshes):
    """Detach a pedestal / ground plate / rock base: a separate, wide piece at the very
    bottom. It would otherwise be treated as part of the feet (and bend with the legs)."""
    def is_base(P, c):
        ext = np.ptp(P, axis=0)
        H, z0 = c["H"], c["z0"]
        flat = P[:, 2].max() - z0 < 0.12 * H and ext[2] < 0.1 * H
        rock = P[:, 2].min() - z0 < 0.03 * H and P[:, 2].max() - z0 < 0.4 * H
        if not ((flat or rock) and ext[0] > 0.3 * H and ext[1] > 0.2 * H):
            return False
        return not _wraps(P, c)
    keep, props = split_pieces(meshes, is_base, "_Base")
    if props:
        log(f"pedestal / base detached ({len(props)} piece(s)): kept static, not skinned")
    return keep, props


def split_animal(meshes):
    """A companion animal next to the character (a wolf, a horse): a big piece that is
    long and low and stands on the floor. Rigged separately as a four-legged animal."""
    def is_animal(P, c):
        ext = np.ptp(P, axis=0)
        H, z0 = c["H"], c["z0"]
        L = max(ext[0], ext[1])
        return (len(P) > 0.05 * c["n"] and L > 0.45 * H and L > 1.3 * ext[2]
                and P[:, 2].max() - z0 < 0.75 * H and P[:, 2].min() - z0 < 0.2 * H
                and not _wraps(P, c))
    keep, animal = split_pieces(meshes, is_animal, "_Animal")
    if animal:
        log(f"companion animal found ({sum(len(o.data.vertices) for o in animal)} vertices): "
            "rigged separately as a four-legged animal")
    return keep, animal


def build_voxels(meshes, res):
    V = all_verts(meshes)
    bmin, bmax = V.min(0), V.max(0)
    H = float(bmax[2] - bmin[2])
    if H <= 1e-6:
        raise RigError("model has zero height")
    v = H / res
    g = Grid(bmin, bmax, v)
    P = sample_surface(meshes, v * 0.5)
    I = g.idx(P)
    surf = np.zeros(g.shape, bool)
    surf[I[:, 0], I[:, 1], I[:, 2]] = True
    closed = dilate26(surf)
    outside = flood_outside(~closed)
    solid = ~outside
    dt = distance_transform(solid)
    log(f"voxel grid {g.shape}, voxel={v:.4f}, solid={int(solid.sum())}, samples={len(P)}")
    return dict(solid=solid, dt=dt, grid=g, bmin=bmin, bmax=bmax, H=H, V=V, N=all_normals(meshes))


# ----------------------------------------------------------------------------
# Path utilities
# ----------------------------------------------------------------------------
NB26 = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]


def trace(geo, dt, start):
    p = tuple(start)
    path = [p]
    while geo[p] > 0:
        g = geo[p]
        best, bd = None, -1
        for d in NB26:
            q = (p[0] + d[0], p[1] + d[1], p[2] + d[2])
            if geo[q] == g - 1 and dt[q] > bd:
                best, bd = q, dt[q]
        if best is None:
            break
        p = best
        path.append(p)
    return np.array(path)


def smooth1d(a, w=5):
    if len(a) < 3:
        return np.asarray(a, float)
    h = w // 2
    a = np.asarray(a, float)
    pad = np.concatenate([np.repeat(a[:1], h, 0), a, np.repeat(a[-1:], h, 0)])
    k = np.ones(w) / w
    if a.ndim == 1:
        return np.convolve(pad, k, mode="valid")
    return np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(a.shape[1])], axis=1)


def center_path(path, solid, dt, g, k=3):
    n = len(path)
    P = path.astype(float)
    out = P.copy()
    shp = np.array(solid.shape)
    for i in range(n):
        p = P[i]
        t = P[min(n - 1, i + k)] - P[max(0, i - k)]
        L = np.linalg.norm(t)
        r = float(dt[tuple(path[i])]) * 1.3 + 1.5
        R = int(math.ceil(r))
        lo = np.maximum(path[i] - R, 0)
        hi = np.minimum(path[i] + R + 1, shp)
        sub = solid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        loc = np.argwhere(sub) + lo
        if len(loc) == 0:
            continue
        d = loc - p
        if L > 1e-6:
            t = t / L
            along = d @ t
            perp = d - np.outer(along, t)
            m = (np.abs(along) <= 0.75) & (np.einsum("ij,ij->i", perp, perp) <= r * r)
        else:
            m = np.einsum("ij,ij->i", d, d) <= r * r
        if m.any():
            out[i] = loc[m].mean(0)
    out = smooth1d(out, 5)
    return g.world(out)


def at_arclen(P, frac):
    P = np.asarray(P, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    L = np.concatenate([[0.0], np.cumsum(seg)])
    if L[-1] < 1e-9:
        return P[0].copy()
    t = frac * L[-1]
    i = int(np.clip(np.searchsorted(L, t), 1, len(P) - 1))
    a = (t - L[i - 1]) / max(L[i] - L[i - 1], 1e-9)
    return P[i - 1] + (P[i] - P[i - 1]) * a


def cross_z(P, z, start=0):
    """first point along P (from start) whose z >= target, interpolated."""
    for i in range(max(start, 0), len(P)):
        if P[i][2] >= z:
            if i == 0:
                return P[0].copy(), 0
            a, b = P[i - 1], P[i]
            t = np.clip((z - a[2]) / max(b[2] - a[2], 1e-9), 0, 1)
            return a + (b - a) * t, i
    return P[-1].copy(), len(P) - 1


# ----------------------------------------------------------------------------
# Joint detection
# ----------------------------------------------------------------------------
def find_armpit(P, solid, g, r_arm, H):
    """Walk from the fingertip inward. Cast a ray 'below' the arm (perpendicular to
    the arm, towards -Z). Once that ray leaves the arm and hits the body again
    (or never leaves solid), we are at the armpit."""
    n = len(P)
    maxlen = 2.0 * r_arm * g.v + 0.03 * H
    steps = np.arange(0.0, maxlen, g.v * 0.5)
    # use the overall arm direction (the path itself bends into the torso near the end)
    t = P[int(0.4 * n)] - P[0]
    if np.linalg.norm(t) < 1e-9:
        return None
    t = t / np.linalg.norm(t)
    down = np.array([0.0, 0.0, -1.0]) + t[2] * t
    if np.linalg.norm(down) < 0.3:
        return None
    down /= np.linalg.norm(down)

    def hits_body(i):
        occ = solid[tuple(g.idx(P[i] + steps[:, None] * down).T)]
        free = ~occ
        if not free.any():
            return True
        return bool(occ[int(np.argmax(free)):].any())

    # require the hit to persist over several consecutive path points so that
    # local blobs near the hand do not count as the armpit
    k = max(3, int(round(0.06 * n)))
    run = 0
    for i in range(int(0.2 * n), n):
        run = run + 1 if hits_body(i) else 0
        if run >= k:
            return i - k + 1
    return None

def mesh_crotch(V, N, cx, zmin, H, z0):
    """Thighs pressed together: in the voxels the seam between them ends below the real
    crotch. On the mesh the inner thigh surfaces at the centre line still face sideways;
    the crotch is where the centre-line surface turns to face down."""
    mid = np.abs(V[:, 0] - cx) < 0.012 * H
    z, gaps = z0, 0
    while z < zmin + 0.58 * H:
        s = mid & (np.abs(V[:, 2] - z) < 0.01 * H)
        if s.sum() < 3:
            gaps += 1  # nothing on the centre line: the legs are apart here, not pressed
            if gaps > 1:
                return z0
        elif np.abs(N[s, 0]).mean() < 0.75:
            break
        z += 0.01 * H
    else:
        return z0
    if z - z0 > 0.04 * H:
        log(f"inner thighs face each other up to {(z - zmin) / H:.2f} H -> crotch there instead of {(z0 - zmin) / H:.2f} H")
        return z
    return z0


def detect_joints(vox):
    solid, dt, g = vox["solid"], vox["dt"], vox["grid"]
    bmin, bmax, H = vox["bmin"], vox["bmax"], vox["H"]
    zmin, zmax = float(bmin[2]), float(bmax[2])
    xs, ys, zs = g.axes
    X = xs[:, None, None]
    Z = zs[None, None, :]
    cx = 0.5 * (bmin[0] + bmax[0])
    # body centre from the feet, not the bounding box: a big one-sided accessory
    # (weapon, robot arm, cape) shifts the box centre off the body
    feet_cols = solid[:, :, : max(2, int(0.06 * solid.shape[2]))].any(axis=(1, 2))
    if feet_cols.any():
        fx = xs[feet_cols]
        fcx = 0.5 * (fx.min() + fx.max())
        # toes turned out shift the extent of the feet: use the two ankles instead
        k0_, k1_ = int(0.04 * solid.shape[2]), max(int(0.1 * solid.shape[2]), int(0.04 * solid.shape[2]) + 1)
        acols = np.nonzero(solid[:, :, k0_:k1_].any(axis=(1, 2)))[0]
        if len(acols) > 1:
            cut = np.nonzero(np.diff(acols) > 1)[0]
            if len(cut):
                big = cut[np.argmax(np.diff(acols)[cut])]
                fcx = 0.5 * (xs[acols[: big + 1]].mean() + xs[acols[big + 1:]].mean())
        # only when both feet stand on the floor (two separate runs of columns);
        # one lifted foot would put the "centre" under the other foot
        two_feet = len(fx) > 1 and np.diff(fx).max() > 1.5 * g.v
        if two_feet and abs(fcx - cx) > 0.03 * H:
            log(f"body centre taken from the feet ({fcx:.3f}) instead of the bounding box ({cx:.3f})")
            cx = fcx

    # crotch: bottom of the solid run in the centre column that continues up into the torso.
    # (not simply the lowest solid voxel: knees or ankles that touch each other close the
    #  gap lower down, which used to put the hips at knee height)
    ix = int(np.clip(np.searchsorted(xs, cx), 0, len(xs) - 1))
    occ = solid[ix].any(axis=0)
    if os.environ.get("AUTORIG_DEBUG"):
        ch = np.diff(np.concatenate([[0], occ.astype(int), [0]]))
        runs = list(zip(np.nonzero(ch == 1)[0], np.nonzero(ch == -1)[0]))
        log("centre column solid runs (z/H): " + ", ".join(
            f"{(zs[a] - zmin) / H:.2f}-{(zs[b - 1] - zmin) / H:.2f}" for a, b in runs))
    k0 = int(np.clip(np.searchsorted(zs, zmin + 0.6 * H), 0, len(zs) - 1))
    while k0 < len(zs) - 1 and not occ[k0]:
        k0 += 1
    # two legs pressed together (wide trousers, knock knees) stay 'solid' in the centre column,
    # but the thickness profile across X still shows two leg cores with a thin seam between
    prof = dt.max(axis=1).astype(float)  # (x, z)
    xl = (xs > cx + 0.025 * H) & (xs < cx + 0.2 * H)
    xr = (xs < cx - 0.025 * H) & (xs > cx - 0.2 * H)
    pl = prof[xl].max(axis=0) if xl.any() else np.zeros(len(zs))
    pr = prof[xr].max(axis=0) if xr.any() else np.zeros(len(zs))
    seam = (prof[ix] < 0.6 * np.minimum(pl, pr)) & (np.minimum(pl, pr) >= 3)
    k = k0
    pressed = False
    small_gap = max(2, int(0.04 * H / g.v))  # ribcage / neck gaps of hollow models are short
    seam_run = max(3, int(0.03 * H / g.v))
    while k > 0:
        if occ[k - 1] and seam[max(k - seam_run, 0):k].all() and zs[k] < zmin + 0.6 * H:
            log(f"legs pressed together below {(zs[k] - zmin) / H:.2f} H (seam between two leg cores)")
            pressed = True
            break
        if occ[k - 1]:
            k -= 1
            continue
        j = k - 1
        while j >= 0 and not occ[j]:
            j -= 1
        if j >= 0 and (k - 1 - j) < small_gap and zs[j] > zmin + 0.12 * H:
            k = j
            continue
        break
    crotch_z = float(zs[k]) if occ[k0] else zmin + 0.45 * H
    if pressed and "N" in vox:
        crotch_z = mesh_crotch(vox["V"], vox["N"], cx, zmin, H, crotch_z)
    colz = np.nonzero(occ)[0]
    if len(colz) and zs[colz.min()] < crotch_z - 0.02 * H:
        log(f"legs touch below the crotch (knees/ankles) -> crotch at {(crotch_z - zmin) / H:.2f} H "
            f"instead of {(zs[colz.min()] - zmin) / H:.2f} H")
    robe = False
    # a crotch above 0.58 H is the waist of a hollow model, not the legs
    if not (zmin + 0.15 * H < crotch_z < zmin + 0.58 * H):
        crotch_z = zmin + 0.45 * H
        robe = True
        log("legs not separated (robe/skirt?) -> using proportional crotch height")

    # root: thickest point of the lower torso
    torso = solid & (Z > crotch_z + 0.02 * H) & (Z < crotch_z + 0.25 * H) & (np.abs(X - cx) < 0.12 * H)
    root = argmax_masked(dt, torso) or argmax_masked(dt, solid)
    seed = np.zeros_like(solid)
    seed[root] = True
    geo = geodesic(solid, seed)
    reach = geo >= 0

    rx = xs[reach.any(axis=(1, 2))]
    xr_min, xr_max = float(rx.min()), float(rx.max())
    low = reach & (Z < zmin + 0.12 * H)
    upper = reach & (Z > zmin + 0.3 * H)
    ext = {
        "footL": argmax_masked(geo, low & (X > cx)),
        "footR": argmax_masked(geo, low & (X < cx)),
    }
    # hands: most lateral reachable point above the legs, refined to the fingertip
    Y3 = ys[None, :, None]
    for key, sgn in (("handL", 1.0), ("handR", -1.0)):
        lat = argmax_masked(np.broadcast_to(sgn * (X - cx), solid.shape).astype(np.float32), upper)
        if lat is None:
            ext[key] = None
            continue
        p = g.world(lat)
        near = upper & (((X - p[0]) ** 2 + (Y3 - p[1]) ** 2 + (Z - p[2]) ** 2) < (0.06 * H) ** 2)
        ext[key] = argmax_masked(geo, near)
    centre = reach & (np.abs(X - cx) < 0.15 * H)
    zk = np.nonzero(centre.any(axis=(0, 1)))[0].max()
    ext["head"] = argmax_masked(geo, centre & (Z >= zs[zk] - 0.03 * H))
    for k, e in ext.items():
        if e is None:
            raise RigError(f"could not locate '{k}'. The model must be a humanoid in T-pose or A-pose.")

    paths = {}
    for k, e in ext.items():
        raw = trace(geo, dt, e)
        P = center_path(raw, solid, dt, g)
        d = dt[tuple(g.idx(P).T)].astype(float)
        paths[k] = (P, d, g.world(e))

    J = {}
    toe_dirs = []
    # ---- legs
    for side, key in (("Left", "footL"), ("Right", "footR")):
        P, d, tip = paths[key]
        ankle_z = zmin + max(0.025 * H, 0.09 * (crotch_z - zmin))
        ankle, ia = cross_z(P, ankle_z)
        probe, ih = cross_z(P, crotch_z - 0.03 * H, ia)
        # hip joint sits above the crotch by ~1.5 thigh radii
        r_leg = float(d[min(ih, len(d) - 1)]) * g.v
        hip_z = crotch_z + min(1.5 * r_leg, 0.12 * H)
        hip = np.array([probe[0], probe[1], hip_z])
        seg = np.vstack([ankle[None], P[ia:ih], hip[None]])
        knee = at_arclen(seg, 0.5)
        fwd = tip[:2] - ankle[:2]
        reach, far = sole_reach(solid, g, ankle, H, zmin)
        # the geodesic tip can land on the heel of a boot: the sole's reach decides the facing
        toe_dirs.append(reach if abs(reach) > 0.03 * H else fwd[1])
        log(f"  facing {side}: sole reach {reach / H:+.3f} H, tip {fwd[1] / H:+.3f} H, ankle y {ankle[1]:.3f}")
        if np.linalg.norm(fwd) < 0.03 * H:
            fwd = np.array([0.0, -0.08 * H])
        fwd[1] = -abs(fwd[1])
        if far is not None and reach < -0.02 * H:  # facing -Y: toes reach the front of the sole
            fwd[1] = min(fwd[1], 0.9 * (far - ankle[1]))
        toe_z = zmin + 0.35 * (ankle_z - zmin)
        J[side + "UpLeg"] = hip
        J[side + "Leg"] = knee
        J[side + "Foot"] = ankle
        J[side + "ToeBase"] = np.array([ankle[0] + 0.62 * fwd[0], ankle[1] + 0.62 * fwd[1], toe_z])
        J[side + "ToeEnd"] = np.array([ankle[0] + fwd[0], ankle[1] + fwd[1], toe_z])

    # a skirt / robe fills the space between the thighs: both leg paths meet in the middle
    # and the two hip joints land on one point. Spread them to the usual hip spacing.
    hsep = 0.5 * abs(J["LeftUpLeg"][0] - J["RightUpLeg"][0])
    if robe and hsep < 0.035 * H:
        mid = 0.5 * (J["LeftUpLeg"] + J["RightUpLeg"])
        for side, sgn in (("Left", 1.0), ("Right", -1.0)):
            J[side + "UpLeg"] = mid + np.array([sgn * float(os.environ.get("AUTORIG_HIPSPREAD", "0.02")) * H, 0.0, 0.0])
            J[side + "Leg"][0] = J[side + "UpLeg"][0] + (J[side + "Foot"][0] - J[side + "UpLeg"][0]) * \
                (J[side + "UpLeg"][2] - J[side + "Leg"][2]) / max(J[side + "UpLeg"][2] - J[side + "Foot"][2], 1e-6) \
                if abs(J[side + "Leg"][0] - mid[0]) < 0.02 * H else J[side + "Leg"][0]
        log(f"hip joints {2 * hsep / H:.2f} H apart under the skirt -> spread apart")

    # ---- arms
    for side, key in (("Left", "handL"), ("Right", "handR")):
        P, d, tip = paths[key]
        n = len(P)
        a0, a1 = int(0.15 * n), max(int(0.45 * n), int(0.15 * n) + 1)
        r = float(np.median(d[a0:a1]))
        idx = find_armpit(P, solid, g, r, H)
        if idx is None:  # fallback: thickness jump when entering the torso
            thr = max(1.6 * r, r + 2)
            idx = next((i for i in range(int(0.3 * n), n) if d[i] >= thr), int(0.75 * n))
        # the path dives towards the root inside the torso: put the shoulder on the
        # line of the upper arm instead (fit through the upper-arm part of the path)
        j0, j1 = int(0.55 * idx), max(int(0.85 * idx), int(0.55 * idx) + 2)
        U = P[j0:j1]
        c0 = U.mean(0)
        ax = np.linalg.svd(U - c0)[2][0]
        if ax @ (P[idx] - P[0]) < 0:
            ax = -ax
        shoulder = c0 + ax * ((P[idx] - c0) @ ax)
        seg = np.vstack([tip[None], P[1:j1]])[::-1]
        seg = np.vstack([shoulder[None], seg])  # shoulder -> fingertip
        J[side + "Arm"] = shoulder
        J[side + "ForeArm"] = at_arclen(seg, 0.42)
        J[side + "Hand"] = at_arclen(seg, 0.75)
        J[side + "HandTip"] = tip

    # ---- neck / head
    P, d, top = paths["head"]
    Pa, da = P[::-1], smooth1d(d[::-1], 5)
    sz = 0.5 * (J["LeftArm"][2] + J["RightArm"][2])
    m = (Pa[:, 2] > sz + 0.01 * H) & (Pa[:, 2] < sz + 0.6 * (zmax - sz))
    if m.any():
        nz = float(Pa[int(np.argmin(np.where(m, da, np.inf))), 2])
    else:
        nz = sz + 0.3 * (zmax - sz)
    neck_start, _ = cross_z(Pa, sz + 0.5 * (nz - sz))
    head_j, _ = cross_z(Pa, nz + 0.12 * (zmax - nz))
    J["Neck"] = neck_start
    J["Head"] = head_j
    J["HeadTop"] = np.array([head_j[0], head_j[1], zmax])

    # ---- spine
    hip_c = 0.5 * (J["LeftUpLeg"] + J["RightUpLeg"])
    ns_z = float(neck_start[2])

    def torso_xy(z):
        k = int(np.clip(np.searchsorted(zs, z), 0, len(zs) - 1))
        sl = solid[:, :, k] & (np.abs(xs - cx) < 0.05 * H)[:, None]
        pts = np.argwhere(sl)
        if len(pts) == 0:
            return None
        return float(ys[pts[:, 1]].mean())

    J["Hips"] = hip_c.copy()
    for name, f in (("Spine", 0.15), ("Spine1", 0.45), ("Spine2", 0.72)):
        z = hip_c[2] + f * (ns_z - hip_c[2])
        y = torso_xy(z)
        if y is None:
            y = hip_c[1] + f * (neck_start[1] - hip_c[1])
        J[name] = np.array([cx, y, z])
    for side in ("Left", "Right"):
        sh = J[side + "Arm"]
        J[side + "Shoulder"] = np.array([cx + 0.12 * (sh[0] - cx), sh[1], 0.5 * (sz + ns_z)])

    info = dict(crotch_z=crotch_z, robe=robe, toe_forward=float(np.mean(toe_dirs)), H=H, cx=cx,
                root=[float(x) for x in g.world(root)])
    return J, info


def _bend_point(seg, lo=0.3, hi=0.7, default=0.5):
    """the most bent point of a polyline between arclength fractions lo..hi (a knee or
    elbow), or the default fraction when the limb is straight"""
    P = np.asarray(seg, float)
    L = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    if L[-1] < 1e-9 or len(P) < 5:
        return at_arclen(P, default)
    best, ang = None, 0.0
    for f in np.linspace(lo, hi, 21):
        a, m, b = at_arclen(P, max(f - 0.2, 0)), at_arclen(P, f), at_arclen(P, min(f + 0.2, 1))
        u, v = m - a, b - m
        c = u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12)
        t = math.degrees(math.acos(np.clip(c, -1, 1)))
        if t > ang:
            best, ang = m, t
    return best if ang > 20 else at_arclen(P, default)


def detect_joints_general(vox):
    """Pose-independent detector (sitting, running, crouching, monsters): grow a curve
    skeleton from the thickest point of the body by repeatedly adding the branch to the
    voxel that is geodesically farthest from the skeleton so far. Branch tips are
    then sorted into head, hands and feet by where they are, not by assuming a T-pose."""
    solid, dt, g = vox["solid"], vox["dt"], vox["grid"]
    bmin, H = vox["bmin"], vox["H"]
    zmin = float(bmin[2])
    zs = g.axes[2]
    Z = zs[None, None, :]
    core = solid & (Z > zmin + 0.25 * H) & (Z < zmin + 0.8 * H)
    root = argmax_masked(dt.astype(np.int32), core)
    if root is None:
        raise RigError("could not find the body")
    # big-headed (chibi) characters: the thickest point is the centre of the head.
    # The skeleton must grow from the torso, below it.
    r0 = float(dt[root]) * g.v
    rz = float(zs[root[2]])
    zmax_ = float(vox["bmax"][2])
    if zmax_ - rz < 2.2 * r0:
        below = solid & (Z < rz - 1.2 * r0) & (Z > zmin + 0.1 * H)
        r2 = argmax_masked(dt.astype(np.int32), below)
        if r2 is not None:
            log("thickest point is the head (big-headed character) -> skeleton grown from the torso")
            root = r2
    skel = np.zeros(solid.shape, bool)
    skel[root] = True
    branches = []
    min_len = 0.12 * H / g.v
    for _ in range(9):
        D = geodesic(solid, skel)
        e = argmax_masked(D, D > 0)
        if e is None or D[e] < min_len:
            break
        raw = trace(D, dt, e)
        skel[tuple(raw.T)] = True
        branches.append(dict(tip=g.world(np.array(e, float)), vox=e, len=float(D[e]) * g.v))
    if len(branches) < 3:
        raise RigError(f"only {len(branches)} limb(s) found")
    geo = geodesic(solid, _seed(solid.shape, root))
    for b in branches:
        raw = trace(geo, dt, b["vox"])
        P = center_path(raw, solid, dt, g)
        b["P"] = P  # tip -> root
        b["d"] = dt[tuple(g.idx(P).T)].astype(float) * g.v
    rootw = g.world(np.array(root, float))
    zmax = float(vox["bmax"][2])
    # head: a tip near the top, close above the root horizontally
    def head_score(b):
        t = b["tip"]
        return (t[2] - zmin) / H - 0.6 * np.linalg.norm((t - rootw)[:2]) / H
    head = max(branches, key=head_score)
    rest = [b for b in branches if b is not head]
    # feet: the two lowest tips; hands: the two longest of the others
    rest.sort(key=lambda b: b["tip"][2])
    feet = rest[:2]
    others = sorted(rest[2:], key=lambda b: -b["len"])
    if len(others) < 2:
        raise RigError("could not find two arms")
    hands = others[:2]
    cx = float(np.mean([b["tip"][0] for b in feet + hands]))
    feet.sort(key=lambda b: -b["tip"][0])   # +X = character's left (model faces -Y)
    hands.sort(key=lambda b: -b["tip"][0])

    def limb_root(b, k=1.6):
        """where the limb enters the torso: the thickness jumps"""
        P, d = b["P"], b["d"]
        n = len(P)
        r = float(np.median(d[int(0.15 * n):max(int(0.45 * n), int(0.15 * n) + 1)]))
        i = next((i for i in range(int(0.3 * n), n) if d[i] >= k * r), int(0.75 * n))
        return i, r

    J = {}
    toe_dirs = []
    for side, b in zip(("Left", "Right"), feet):
        i, r = limb_root(b)
        P = b["P"]
        seg = np.vstack([P[:i + 1][::-1]])  # hip -> toe
        hip = P[i]
        ankle = _bend_point(seg, 0.72, 0.95, 0.87)
        knee = _bend_point(np.vstack([hip[None], seg[(np.linalg.norm(seg - hip, axis=1) <
                                                     np.linalg.norm(ankle - hip))], ankle[None]]), 0.3, 0.7, 0.5)
        toe = b["tip"]
        J[side + "UpLeg"] = hip
        J[side + "Leg"] = knee
        J[side + "Foot"] = ankle
        J[side + "ToeBase"] = ankle + 0.62 * (toe - ankle)
        J[side + "ToeEnd"] = toe
        toe_dirs.append(toe[1] - ankle[1])
    for side, b in zip(("Left", "Right"), hands):
        i, r = limb_root(b)
        P = b["P"]
        seg = P[:i + 1][::-1]  # shoulder -> fingertip
        J[side + "Arm"] = seg[0]
        J[side + "ForeArm"] = _bend_point(seg, 0.3, 0.6, 0.42)
        J[side + "Hand"] = at_arclen(seg, 0.75)
        J[side + "HandTip"] = b["tip"]
    hips = 0.5 * (J["LeftUpLeg"] + J["RightUpLeg"])
    J["Hips"] = hips
    # neck: thinnest point of the head branch above the shoulders
    P, d = head["P"], head["d"]
    sh = 0.5 * (J["LeftArm"] + J["RightArm"])
    n = len(P)
    cand = [k for k in range(int(0.1 * n), n) if P[k][2] > sh[2] - 0.02 * H]
    k_neck = min(cand, key=lambda k: d[k]) if cand else int(0.6 * n)
    neck = P[k_neck]
    if neck[2] < sh[2]:
        neck = np.array([neck[0], neck[1], sh[2] + 0.02 * H])
    J["Neck"] = neck
    J["HeadTop"] = head["tip"]
    J["Head"] = neck + 0.3 * (head["tip"] - neck)
    for name, f in (("Spine", 0.15), ("Spine1", 0.45), ("Spine2", 0.72)):
        J[name] = hips + f * (neck - hips)
    for side in ("Left", "Right"):
        J[side + "Shoulder"] = J["Spine2"] + 0.15 * (J[side + "Arm"] - J["Spine2"])
        J[side + "Shoulder"][2] = 0.5 * (J[side + "Arm"][2] + neck[2])
    used = {id(head)} | {id(b) for b in feet + hands}
    extra = [b for b in branches if id(b) not in used]
    info = dict(crotch_z=float(hips[2]), robe=False, toe_forward=float(np.mean(toe_dirs)), H=H, cx=cx,
                root=[float(x) for x in rootw], detector="general",
                extra_branches=[[round(float(x), 4) for x in b["tip"]] for b in extra])
    log(f"pose-independent skeleton: {len(branches)} branches (head, 2 hands, 2 feet, {len(extra)} extra)")
    return J, info


def is_bust(vox):
    """A bust / statue cut off at the chest: the bottom of the model is as wide as the
    widest part of the body (open meshes are hollow, so compare slice widths, not areas)."""
    solid, H, g = vox["solid"], vox["H"], vox["grid"]
    xs = g.axes[0]
    occ = solid.any(axis=1)  # (x, z)
    width = np.array([np.ptp(xs[occ[:, k]]) if occ[:, k].any() else 0.0 for k in range(occ.shape[1])])
    nz = np.nonzero(width)[0]
    if len(nz) < 10:
        return False
    k0 = nz[0]
    kb = k0 + max(1, int(0.03 * H / g.v))
    # the bottom slice is one piece (no gap between two legs)
    col = occ[:, kb]
    runs = np.count_nonzero(np.diff(col.astype(int)) == 1) + int(col[0])
    log(f"bust test: bottom width {float(width[k0:kb + 1].mean()) / H:.2f} H, widest {float(width.max()) / H:.2f} H, "
        f"bottom pieces {runs}")
    bw = float(width[k0:kb + 1].mean())
    return bw > 0.4 * H and bw > 0.35 * float(width.max()) and runs <= 1


def detect_bust(vox):
    """Skeleton for a bust: spine from the cut at the bottom, neck at the narrowest
    slice between shoulders and head, clavicles to the shoulder tips. No arms or legs."""
    solid, H, g = vox["solid"], vox["H"], vox["grid"]
    xs, ys, zs = g.axes
    zmin, zmax = float(vox["bmin"][2]), float(vox["bmax"][2])
    width = np.array([np.ptp(xs[solid[:, :, k].any(1)]) if solid[:, :, k].any() else 0.0 for k in range(len(zs))])
    rel = (zs - zmin) / H
    # shoulders: the widest slice of the lower 60%; neck: narrowest slice above it, below the head
    low = (rel > 0.02) & (rel < 0.6)
    ks = int(np.argmax(np.where(low, width, -1)))
    up = (np.arange(len(zs)) > ks) & (rel < 0.85) & (width > 0)
    kn = int(np.argmin(np.where(up, width, np.inf)))
    cen = lambda k: (xs[solid[:, :, k].any(1)].mean(), ys[solid[:, :, k].any(0)].mean())
    cx, cy = cen(ks)
    nx, ny = cen(kn)
    J = {}
    J["Hips"] = np.array([cx, cy, zmin + 0.02 * H])
    J["Neck"] = np.array([nx, ny, zs[kn]])
    J["HeadTop"] = np.array([nx, ny, zmax])
    J["Head"] = J["Neck"] + 0.3 * (J["HeadTop"] - J["Neck"])
    for name, f in (("Spine", 0.25), ("Spine1", 0.5), ("Spine2", 0.75)):
        J[name] = J["Hips"] + f * (J["Neck"] - J["Hips"])
    xsk = xs[solid[:, :, ks].any(1)]
    half = 0.5 * np.ptp(xsk)
    for side, sg in (("Left", 1), ("Right", -1)):
        J[side + "Shoulder"] = np.array([cx + sg * 0.1 * half, cy, 0.5 * (zs[ks] + zs[kn])])
        J[side + "Arm"] = np.array([cx + sg * 0.75 * half, cy, zs[ks]])
    log(f"bust (cut off at the chest): spine + neck + head + clavicles, no arms/legs")
    info = dict(crotch_z=float(J["Hips"][2]), robe=False, toe_forward=0.0, H=H, cx=float(cx),
                root=[float(x) for x in J["Spine1"]], detector="bust")
    return J, info


def grow_branches(vox, root, n_max=10, min_frac=0.1):
    """curve skeleton: repeatedly add the path to the voxel farthest from the skeleton"""
    solid, dt, g, H = vox["solid"], vox["dt"], vox["grid"], vox["H"]
    skel = _seed(solid.shape, root)
    out = []
    for _ in range(n_max):
        D = geodesic(solid, skel)
        e = argmax_masked(D, D > 0)
        if e is None or D[e] < min_frac * H / g.v:
            break
        skel[tuple(trace(D, dt, e).T)] = True
        out.append(dict(vox=e, tip=g.world(np.array(e, float)), len=float(D[e]) * g.v))
    geo = geodesic(solid, _seed(solid.shape, root))
    for b in out:
        P = center_path(trace(geo, dt, b["vox"]), solid, dt, g)  # tip -> root
        b["P"] = P
        b["d"] = dt[tuple(g.idx(P).T)].astype(float) * g.v
    return out


def _limb_root(b, k=1.6):
    P, d = b["P"], b["d"]
    n = len(P)
    r = float(np.median(d[int(0.15 * n):max(int(0.45 * n), int(0.15 * n) + 1)]))
    return next((i for i in range(int(0.3 * n), n) if d[i] >= k * r), int(0.75 * n))


def detect_quadruped(vox):
    """Four-legged animal: legs = branches ending at the floor, head = the thickest of
    the other branches, tail = the remaining long one. Fore/hind legs by position along
    the body from tail to head; left/right relative to the direction the animal faces."""
    solid, dt, g, H = vox["solid"], vox["dt"], vox["grid"], vox["H"]
    zmin = float(vox["bmin"][2])
    root = argmax_masked(dt.astype(np.int32), solid)
    br = grow_branches(vox, root, 10, 0.08)
    if os.environ.get("AUTORIG_DEBUG"):
        for b in br:
            log(f"   animal branch tip={np.round((b['tip'] - vox['bmin']) / H, 2).tolist()} len={b['len'] / H:.2f} "
                f"thick={np.mean(b['d'][: max(2, len(b['d']) // 2)]) / H:.3f}")
    rz = float(g.world(np.array(root, float))[2])

    def is_leg(b):  # hangs down from the body (the ground may slope: no fixed height)
        top = b["P"][_limb_root(b)]
        drop = top[2] - b["tip"][2]
        return b["tip"][2] < rz - 0.15 * H and drop > 0.6 * np.linalg.norm(top - b["tip"])
    legs = sorted([b for b in br if is_leg(b)], key=lambda b: -b["len"])[:4]
    others = [b for b in br if all(b is not l for l in legs)]
    if len(legs) < 2 or not others:
        raise RigError(f"animal: {len(legs)} leg(s) and {len(others)} other branch(es) found")
    thick = lambda b: float(np.mean(b["d"][: max(2, len(b["d"]) // 2)]))
    head = max(others, key=thick)
    rest = sorted([b for b in others if b is not head], key=lambda b: -b["len"])
    tail = rest[0] if rest else None
    rootw = g.world(np.array(root, float))
    hroot = head["P"][_limb_root(head)]
    back = tail["P"][_limb_root(tail)] if tail is not None else rootw - (hroot - rootw)
    fwd = hroot - back
    fwd[2] = 0
    fwd /= max(np.linalg.norm(fwd), 1e-9)
    left = np.cross([0, 0, 1.0], fwd)
    J, table = {}, []
    roots = {id(b): b["P"][_limb_root(b)] for b in legs}
    s_along = {id(b): float((roots[id(b)] - rootw) @ fwd) for b in legs}
    order = sorted(legs, key=lambda b: s_along[id(b)])
    hind, fore = order[: len(order) // 2], order[len(order) // 2:]
    pelvis = np.mean([roots[id(b)] for b in hind], 0)
    chest = np.mean([roots[id(b)] for b in fore], 0)
    # spine runs through the middle of the body, above the leg roots
    zc = float(rootw[2])
    pelvis[2] = chest[2] = zc
    J["A_Hips"], J["A_Chest"] = pelvis, chest
    J["A_Spine"] = 0.5 * (pelvis + chest)
    J["A_Neck"] = hroot
    J["A_Head"] = at_arclen(head["P"][: _limb_root(head) + 1][::-1], 0.5)
    J["A_HeadTop"] = head["tip"]
    table += [("Animal_Hips", "A_Hips", "A_Spine", None, False),
              ("Animal_Spine", "A_Spine", "A_Chest", "Animal_Hips", True),
              ("Animal_Chest", "A_Chest", "A_Neck", "Animal_Spine", True),
              ("Animal_Neck", "A_Neck", "A_Head", "Animal_Chest", True),
              ("Animal_Head", "A_Head", "A_HeadTop", "Animal_Neck", True)]
    if tail is not None:
        seg = tail["P"][: _limb_root(tail) + 1][::-1]
        for i, f in enumerate((0.0, 0.33, 0.66)):
            J[f"A_Tail{i + 1}"] = at_arclen(seg, f)
        J["A_TailEnd"] = tail["tip"]
        table += [("Animal_Tail1", "A_Tail1", "A_Tail2", "Animal_Hips", False),
                  ("Animal_Tail2", "A_Tail2", "A_Tail3", "Animal_Tail1", True),
                  ("Animal_Tail3", "A_Tail3", "A_TailEnd", "Animal_Tail2", True)]
    for grp, par, fb in ((hind, "Animal_Hips", "B"), (fore, "Animal_Chest", "F")):
        for b in grp:
            lr = "L" if (roots[id(b)] - rootw) @ left > 0 else "R"
            k = f"Leg{fb}{lr}"
            seg = b["P"][: _limb_root(b) + 1][::-1]  # root -> paw
            J[f"A_{k}1"] = seg[0]
            J[f"A_{k}2"] = _bend_point(seg, 0.25, 0.55, 0.4)
            J[f"A_{k}3"] = _bend_point(seg, 0.6, 0.9, 0.75)
            J[f"A_{k}End"] = b["tip"]
            table += [(f"Animal_{k}1", f"A_{k}1", f"A_{k}2", par, False),
                      (f"Animal_{k}2", f"A_{k}2", f"A_{k}3", f"Animal_{k}1", True),
                      (f"Animal_{k}3", f"A_{k}3", f"A_{k}End", f"Animal_{k}2", True)]
    log(f"animal skeleton: {len(legs)} legs, head, {'tail, ' if tail is not None else ''}"
        f"{len(table)} bones")
    return J, table


def rig_animal(animal, res, falloff):
    """build, skin and return the animal's own armature (joined into the main one later)"""
    vox = build_voxels(animal, res)
    Ja, table = detect_quadruped(vox)
    arm = build_armature(Ja, vox["H"], table=table, name="AutoRig_Animal")
    names, Ws = voxel_weights(animal, arm, vox, falloff)
    Ws = [prune_weights(W) for W in Ws]
    write_weights(animal, arm, names, Ws)
    return arm, names, Ws


def join_armatures(main, other, meshes):
    """merge other's bones into main, point other's meshes at main"""
    bpy.ops.object.mode_set(mode="OBJECT") if bpy.context.object and bpy.context.object.mode != "OBJECT" else None
    bpy.ops.object.select_all(action="DESELECT")
    other.select_set(True)
    main.select_set(True)
    bpy.context.view_layer.objects.active = main
    bpy.ops.object.join()
    for o in meshes:
        for m in o.modifiers:
            if m.type == "ARMATURE":
                m.object = main
        o.parent = main
        o.matrix_parent_inverse = Matrix.Identity(4)


def _seed(shape, p):
    m = np.zeros(shape, bool)
    m[p] = True
    return m


def off_skeleton_mass(J, vox, accessory=None):
    """Fraction of the model's volume that lies far (> 0.12 H) from every bone: large for
    a rider on an animal, a scene, a big prop. A detected accessory is not counted."""
    g, solid, H = vox["grid"], vox["solid"], vox["H"]
    I = np.argwhere(solid)
    # big heads / helmets (chibi, robots) are fine: only look below the neck
    I = I[g.world(I)[:, 2] < J["Neck"][2]]
    if len(I) == 0:
        return 0.0
    if len(I) > 200000:
        I = I[np.random.default_rng(0).choice(len(I), 200000, replace=False)]
    P = g.world(I)
    d = np.full(len(P), np.inf)
    lim = np.full(len(P), 0.12 * H)
    dtw = vox["dt"].astype(float) * g.v
    for name, h, t, par, con in bone_table(J):
        if h in J and t in J and not is_finger(name):
            a, b = np.asarray(J[h], float), np.asarray(J[t], float)
            ds = seg_dist(P, a, b)
            # how thick the body is around this bone (a fat belly is not 'far')
            r = float(dtw[tuple(g.idx(a + (b - a) * np.linspace(0, 1, 7)[:, None]).T)].max())
            closer = ds < d
            d = np.where(closer, ds, d)
            lim = np.where(closer, max(0.12 * H, 1.6 * r), lim)
    far = d > lim
    if accessory is not None:
        far &= ~accessory(P)
    return float(far.mean())


def standing_check(J):
    """height-based proportions (the pre-pose-independent check): used only to decide
    which way up a lying model stands, where heights are exactly what matters."""
    z0 = min(J["LeftToeBase"][2], J["LeftFoot"][2])
    h = max(J["HeadTop"][2] - z0, 1e-9)
    hip = (J["Hips"][2] - z0) / h
    torso = (J["Neck"][2] - J["Hips"][2]) / h
    neck = (J["Neck"][2] - z0) / h
    leg = (np.linalg.norm(J["LeftUpLeg"] - J["LeftLeg"]) + np.linalg.norm(J["LeftLeg"] - J["LeftFoot"])) / h
    arm = (np.linalg.norm(J["LeftArm"] - J["LeftForeArm"]) + np.linalg.norm(J["LeftForeArm"] - J["LeftHand"])) / h
    return int(torso < 0.10) + int(hip < 0.3 * neck) + int(leg < 0.15) + int(leg > 0.7) + int(arm < 0.14)


def _chain(J, *names):
    return float(sum(np.linalg.norm(np.asarray(J[b]) - np.asarray(J[a])) for a, b in zip(names[:-1], names[1:])))


def anatomy_check(J, H, creature=False):
    """Sanity check of the detected skeleton against human proportions.
    The deformation score alone cannot see a skeleton that is simply in the wrong place.
    Proportions use bone lengths ('unfolded' height), so sitting / running poses compare
    the same way as a standing one."""
    spine = _chain(J, "Hips", "Spine", "Spine1", "Spine2", "Neck")
    head = _chain(J, "Neck", "Head", "HeadTop")
    w, feats = [], {}
    has_legs = "LeftUpLeg" in J
    if has_legs:
        legs = [_chain(J, s + "UpLeg", s + "Leg", s + "Foot") + max(0.0, J[s + "Foot"][2] - J[s + "ToeBase"][2])
                for s in ("Left", "Right")]
        leg_l = float(np.mean(legs))
        hip_off = float(np.mean([np.linalg.norm(J["Hips"] - J[s + "UpLeg"]) * 0.3 for s in ("Left", "Right")]))
        h = max(leg_l + hip_off + spine + head, 1e-9)
    else:
        h = max(spine + head, 1e-9)
        leg_l = 0.0
    torso = spine / h
    if has_legs:
        hip = (leg_l + hip_off) / h
        neck = hip + torso
        leg = leg_l / h
        if torso < 0.10:
            w.append(f"no torso between hips and neck ({torso:.2f} H): not a humanoid?")
        if hip < 0.3 * neck and not creature:  # relative to the neck so big-headed (chibi) characters pass
            w.append(f"hips very low ({hip:.2f} H): legs may not have been separated correctly")
        if leg < 0.15:
            w.append(f"legs very short ({leg:.2f} H)")
        if leg > 0.7:
            w.append(f"legs longer than the body allows ({leg:.2f} H): not a humanoid character?")
        zs = (J["HeadTop"][2] - min(J["LeftToeBase"][2], J["RightToeBase"][2])) / h
        if zs < 0.55:
            w.append(f"skeleton is not upright (height {zs:.2f} of its length): lying or upside down?")
        if not (J["LeftFoot"][2] < J["Hips"][2] < J["Neck"][2] < J["HeadTop"][2]):
            w.append("feet, hips, neck and head are not stacked bottom to top: upside down?")
        feats.update(hips=round(hip, 3), leg=round(leg, 3), upright=round(zs, 3))
    if "LeftForeArm" in J:
        arm = float(np.mean([_chain(J, s + "Arm", s + "ForeArm", s + "Hand") for s in ("Left", "Right")])) / h
        if arm < 0.14:
            w.append(f"arms very short ({arm:.2f} H): arms touching the body / not in T- or A-pose?")
        feats["arm"] = round(arm, 3)
    feats["torso"] = round(torso, 3)
    return w, feats


def fix_neck(J):
    """The neck is found above the voxel shoulders. When the arms were re-traced on the
    surface (arms down), the real shoulders can be above that neck: move neck, head and
    spine up to fit the new shoulders."""
    sz = 0.5 * (J["LeftArm"][2] + J["RightArm"][2])
    top = J["HeadTop"][2]
    if J["Neck"][2] >= sz or top <= sz:
        return
    nz, hz = sz + 0.12 * (top - sz), sz + 0.4 * (top - sz)
    log(f"neck was below the shoulders -> neck moved up to {nz:.3f}")
    J["Neck"] = np.array([J["Neck"][0], J["Neck"][1], nz])
    J["Head"] = np.array([J["Head"][0], J["Head"][1], max(J["Head"][2], hz)])
    hzp = J["Hips"][2]
    for name, f in (("Spine", 0.15), ("Spine1", 0.45), ("Spine2", 0.72)):
        J[name] = np.array([J[name][0], J[name][1], hzp + f * (nz - hzp)])
    for side in ("Left", "Right"):
        J[side + "Shoulder"] = np.array([J[side + "Shoulder"][0], J[side + "Shoulder"][1], 0.5 * (sz + nz)])


def fix_accessory_arm(J, vox, cx):
    """A big one-sided accessory (robot arm, wing, weapon) can be found instead of the
    real arm on that side. If one arm is much longer than the other and the mirror image
    of the shorter arm lies inside the model, the real arm is there: use the mirror."""
    if "LeftForeArm" not in J:
        return None
    H, g, solid = vox["H"], vox["grid"], dilate26(vox["solid"])
    chain = ("Arm", "ForeArm", "Hand", "HandTip")
    mir = lambda p: np.array([2 * cx - p[0], p[1], p[2]])

    def length(side):
        return sum(np.linalg.norm(J[side + chain[i + 1]] - J[side + chain[i]]) for i in range(3))

    def inside(side):  # fraction of the mirrored chain of `side` that lies in the model
        pts = []
        for i in range(3):
            a, b = mir(J[side + chain[i]]), mir(J[side + chain[i + 1]])
            pts += [a + (b - a) * t for t in np.linspace(0, 1, 12)]
        I = g.idx(np.array(pts))
        return float(solid[I[:, 0], I[:, 1], I[:, 2]].mean())
    lL, lR = length("Left"), length("Right")
    for good, bad, lg, lb in (("Left", "Right", lL, lR), ("Right", "Left", lR, lL)):
        if lb > 1.3 * lg and inside(good) > 0.9:
            log(f"{bad} arm is {lb / lg:.1f}x longer than the {good} arm and the mirrored "
                f"{good} arm fits inside the model -> {bad} 'arm' is an accessory, using the mirror")
            for k in list(J):
                if k.startswith(good) and not k[len(good):].startswith(("UpLeg", "Leg", "Foot", "Toe")):
                    J[bad + k[len(good):]] = mir(J[k])
            return bad
    return None


def accessory_weights(names, Ws, J, side, H):
    """Vertices of the accessory that was mistaken for an arm: they were weighted to the arm
    bones but lie far from the real arm -> make them follow the upper back rigidly."""
    col = {n: i for i, n in enumerate(names)}
    W = np.concatenate(Ws).astype(np.float64)
    V = np.concatenate([mesh_verts(o) for o in ACC_MESHES])
    chain = [c for n, c in col.items() if n.startswith(side) and n[len(side):].startswith(("Arm", "ForeArm", "Hand"))]
    segs = [(J[side + a], J[side + b]) for a, b in (("Arm", "ForeArm"), ("ForeArm", "Hand"), ("Hand", "HandTip"))]
    d = np.min([seg_dist(V, a, b) for a, b in segs], axis=0)
    w_arm = W[:, chain].sum(1)
    near = w_arm > 0.5
    r = float(np.percentile(d[near], 40)) if near.any() else 0.03 * H
    acc = (w_arm > 0.2) & (d > max(3.0 * r, 0.05 * H))
    if acc.any():
        log(f"{int(acc.sum())} accessory vertices follow Spine2 rigidly")
        W[acc] = 0
        W[acc, col["Spine2"]] = 1.0
    out, off = [], 0
    for Wm in Ws:
        out.append(W[off:off + len(Wm)].astype(np.float32))
        off += len(Wm)
    return out


ACC_MESHES = []
OFF_SKELETON_MAX = float(os.environ.get("AUTORIG_OFF_SKELETON_MAX", "0.25"))


def mesh_middle(V, H, cx):
    """X of the plane that mirrors the model onto itself, near `cx`; `cx` itself when the model is not symmetric (a
    pose, a bag on one side). The joints' own middle is off by what each of them is off, and a middle that is 1% of the
    height out puts the inside of one leg on the other leg's bones."""
    if len(V) < 50:
        return cx
    P = V[np.random.default_rng(0).choice(len(V), min(len(V), 1500), replace=False)]
    from mathutils.kdtree import KDTree
    tree = KDTree(len(V))
    for i, v in enumerate(V):
        tree.insert(v, i)
    tree.balance()

    def off(c):
        Q = P * np.array([-1.0, 1.0, 1.0]) + np.array([2 * c, 0.0, 0.0])
        return float(np.percentile([tree.find(q)[2] for q in Q], 60))
    here, best, step = off(cx), cx, 0.005 * H
    low = here
    for c in cx + np.arange(-6, 7) * step:
        d = off(c)
        if d < low:
            low, best = d, float(c)
    while step > 0.0004 * H:
        step *= 0.5
        for c in (best - step, best + step):
            d = off(c)
            if d < low:
                low, best = d, float(c)
    if low < 0.006 * H and low < 0.7 * here:
        log(f"middle of the body moved {(best - cx) / H * 100:+.1f}% of the height, onto the plane the model is symmetric about")
        return best
    return cx


def symmetrize(J, H=None, V=None):
    pairs = [k[4:] for k in J if k.startswith("Left")]
    cx = np.mean([0.5 * (J["Left" + p][0] + J["Right" + p][0]) for p in pairs])
    # asymmetric poses (one hand on the hip): do not average a limb whose mirror image
    # is far from the other side's
    skip = set()
    if H is not None:
        for what, limb in (("arms", ("Arm", "ForeArm", "Hand", "HandTip", "HandEnd")),
                           ("legs", ("Leg", "Foot", "ToeBase", "ToeEnd"))):  # a step / crossed legs
            d = [np.linalg.norm(J["Left" + p] - (J["Right" + p] * np.array([-1, 1, 1]) + np.array([2 * cx, 0, 0])))
                 for p in limb if "Left" + p in J and "Right" + p in J]
            if d and max(d) > (0.08 if what == "arms" else 0.12) * H:
                log(f"left/right {what} differ ({max(d) / H:.2f} H) -> {what} kept asymmetric")
                skip.update(limb)
    for p in pairs:
        if p in skip:
            continue
        L, R = J["Left" + p], J["Right" + p]
        dx = 0.5 * ((L[0] - cx) + (cx - R[0]))
        y = 0.5 * (L[1] + R[1])
        z = 0.5 * (L[2] + R[2])
        J["Left" + p] = np.array([cx + dx, y, z])
        J["Right" + p] = np.array([cx - dx, y, z])
    for k in J:
        if not (k.startswith("Left") or k.startswith("Right")):
            J[k] = np.array([cx, J[k][1], J[k][2]])
    if V is not None and H is not None and not skip:
        dx = mesh_middle(V, H, cx) - cx
        if dx:
            for k in J:
                J[k] = J[k] + np.array([dx, 0.0, 0.0])
    return J


# ----------------------------------------------------------------------------
# Arms along the mesh surface (arms down / hand on the hip / arm touching the body).
# In the voxel grid such an arm is fused with the torso, but on the mesh surface the
# only way from the hand to the body is still up the arm and over the shoulder.
# ----------------------------------------------------------------------------
def components(n, E):
    """connected-component label of every node (union-find)"""
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in E.tolist():
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(n)])


def bridge_components(U, E, H, gap=0.03):
    """Game models are often assembled from separate pieces (arms, head, legs).
    Join every piece to the rest by ONE bridge edge (minimum spanning tree over the
    pieces), at the highest point among its closest contacts: parts hang from where
    they attach (shoulder, hip, neck), not from where they merely touch (hand on hip)."""
    from mathutils.kdtree import KDTree
    comp = components(len(U), E)
    ids, cnt = np.unique(comp, return_counts=True)
    if len(ids) < 2:
        return E, comp
    kd = KDTree(len(U))
    for i, p in enumerate(U):
        kd.insert(p, i)
    kd.balance()
    rng = np.random.default_rng(0)
    pair = {}  # (a, b) -> (gap, node_a, node_b) best contact
    tol = 0.01 * H
    for c in ids:
        nodes = np.nonzero(comp == c)[0]
        if len(nodes) > 3000:
            nodes = rng.choice(nodes, 3000, replace=False)
        for a in nodes:
            for co, b, d in kd.find_n(U[a], 12):
                cb = comp[b]
                if cb == c or d > gap * H:
                    continue
                key = (min(c, cb), max(c, cb))
                z = max(U[a][2], U[b][2])
                old = pair.get(key)
                # within tolerance of the closest contact, prefer the higher one
                if old is None or d < old[0] - tol or (d < old[0] + tol and z > old[3]):
                    gmin = d if old is None else min(old[4], d)
                    pair[key] = (d, int(a), int(b), z, gmin)
                break
    # Kruskal over the pieces, closest contacts first
    parent = {int(c): int(c) for c in ids}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    extra = []
    for key, (d, a, b, z, g) in sorted(pair.items(), key=lambda kv: kv[1][4]):
        ra, rb = find(int(key[0])), find(int(key[1]))
        if ra != rb:
            parent[ra] = rb
            extra.append((a, b))
    if extra:
        log(f"surface graph: {len(ids)} separate pieces, {len(extra)} joined")
        E = np.vstack([E, np.array(extra, np.int64)])
    return E, components(len(U), E)


def surface_arms(G, J, H, cx, sides=("Left", "Right")):
    U, E = G["U"], G["E"]
    if len(E) == 0:
        return {}, {}
    comp0 = components(len(U), E)  # the separate pieces as modelled, before bridging
    E, _ = bridge_components(U, E, H)
    csr = sub_csr(U, E, np.arange(len(U)))
    comp = components(len(U), E)
    big = np.bincount(comp).argmax()  # the body is the largest connected piece
    d0 = np.linalg.norm(U - J["Spine1"], axis=1)
    d0[comp != big] = np.inf
    r0 = int(np.argmin(d0))
    dist, pred, _ = dijkstra(csr, [r0])
    fin = np.isfinite(dist)
    nbmax = np.full(len(U), -np.inf)
    dd = np.where(fin, dist, -np.inf)
    np.maximum.at(nbmax, E[:, 0], dd[E[:, 1]])
    np.maximum.at(nbmax, E[:, 1], dd[E[:, 0]])
    zmin = float(U[fin, 2].min())
    # the voxel neck is unreliable exactly when the arms were wrong -> use proportions
    neck_z = zmin + 0.86 * H
    hip_z = float(J["Hips"][2])
    cand = fin & (dist >= nbmax) & (U[:, 2] > zmin + 0.15 * H) & (U[:, 2] < zmin + 0.8 * H)
    out, masks = {}, {}
    for side in sides:
        sgn = 1.0 if side == "Left" else -1.0
        c = np.nonzero(cand & (sgn * (U[:, 0] - cx) > 0.04 * H))[0]
        best = None
        if os.environ.get("AUTORIG_DEBUG"):
            top = c[np.argsort(-dist[c])][:8]
            log(f"   {side} zmin={zmin:.2f} H={H:.2f} cx={cx:.2f} cand={np.round(U[top], 1).tolist()} d={np.round(dist[top] / H, 2).tolist()}")
        dtip = best_path = None
        for t in c[np.argsort(-dist[c])][:40]:
            if sgn * (U[t, 0] - cx) < 0.09 * H:  # hair / skirt hanging near the middle
                continue
            path = [int(t)]
            while pred[path[-1]] >= 0 and len(path) < 100000:
                path.append(int(pred[path[-1]]))
            P = U[path]
            # a hand reaches the body over the shoulder (below the neck), not over the head
            if P[:, 2].max() > neck_z + 0.05 * H:
                continue
            k_top = int(np.argmax(P[:, 2]))
            # the hand reaches the body over the shoulder: the highest point of the shortest
            # path from the hand tip to the chest is the top of the shoulder
            arm_len = float(dist[t] - dist[path[k_top]])
            if not (0.25 * H < arm_len < 0.65 * H):
                continue
            best, best_path = int(t), path
            break
        if best is None:
            log(f"{side} arm: no surface hand found ({len(c)} candidates)")
            continue
        top_node = best_path[k_top]
        if comp0[best] == comp0[r0]:
            # the path ended on the sleeve: a hand / glove modelled as a piece of its own and
            # touching the cuff is the real end of the arm (it may be bridged to the hip instead)
            near = np.nonzero((comp0 != comp0[r0]) & (np.linalg.norm(U - U[best], axis=1) < 0.05 * H))[0]
            hp, hd = None, np.inf
            for cpi in np.unique(comp0[near]):
                pc = comp0 == cpi
                dmin = float(np.linalg.norm(U[pc] - U[best], axis=1).min())
                if np.ptp(U[pc], axis=0).max() < 0.2 * H and dmin < hd:
                    hp, hd = cpi, dmin
            if hp is not None:
                ids = np.nonzero(comp0 == hp)[0]
                link = ids[int(np.argmin(np.linalg.norm(U[ids] - U[best], axis=1)))]
                far = ids[int(np.argmax(np.linalg.norm(U[ids] - P[k_top], axis=1)))]
                # its bridges to whatever else it touches (the hip) would leak the arm into the body
                ca, cb = comp0[E[:, 0]] == hp, comp0[E[:, 1]] == hp
                E = np.vstack([E[ca == cb], [[best, link]]])
                csr = sub_csr(U, E, np.arange(len(U)))
                log(f"{side} arm: separate hand piece ({len(ids)} vertices) at the end of the sleeve")
                best = int(far)
        dtip, _, _ = dijkstra(csr, [best])
        arm_len = float(dtip[top_node])
        step = 0.01 * H
        cs, rs, ss = [], [], []
        s = step
        while s < arm_len:
            ring = np.nonzero(np.abs(dtip - s) < 0.5 * step)[0]
            if len(ring) >= 4:
                q = U[ring]
                cc = q.mean(0)
                cs.append(cc)
                rs.append(float(np.median(np.linalg.norm(q - cc, axis=1))))
                ss.append(s)
            s += step
        if len(cs) < 10:
            continue
        cs, rs, ss = np.array(cs), np.array(rs), np.array(ss)
        r_arm = float(np.median(rs[(ss > 0.3 * arm_len) & (ss < 0.7 * arm_len)]))
        up = cs[(ss > 0.5 * arm_len) & (ss < arm_len - 1.5 * r_arm)]
        if len(up) < 2:
            continue
        c0 = up.mean(0)
        ax = np.linalg.svd(up - c0)[2][0]
        if ax @ (up[-1] - up[0]) < 0:
            ax = -ax
        shoulder = c0 + ax * ((up[-1] - c0) @ ax + 0.5 * r_arm)
        shoulder[2] = min(shoulder[2], P[k_top][2] - r_arm)
        line = cs[ss < arm_len - 1.5 * r_arm][::-1]
        seg = np.vstack([shoulder[None], line, U[best][None]])
        # the surface path can loop round inside a cuff / glove where a separate hand piece is
        # bridged to the sleeve: that adds length but no reach, and pushes the elbow down to the
        # wrist. Keep only the ring centres that get farther from the shoulder.
        dsh = np.linalg.norm(seg - shoulder, axis=1)
        keep, far = [0], 0.0
        for i in range(1, len(seg)):
            if dsh[i] > far + 0.005 * H or i == len(seg) - 1:
                keep.append(i)
                far = max(far, dsh[i])
        seg = seg[keep]
        out[side] = {side + "Arm": shoulder, side + "ForeArm": at_arclen(seg, 0.42),
                     side + "Hand": at_arclen(seg, 0.75), side + "HandTip": U[best].copy()}
        masks[side] = dtip < arm_len - 1.5 * r_arm  # surface nodes that belong to this arm
        # a hand / glove modelled as a piece of its own belongs to the arm as a whole, even
        # where it is bridged to the hip or the coat it touches
        pc = comp0 == comp0[best]
        if comp0[best] != comp0[r0] and np.ptp(U[pc], axis=0).max() < 0.2 * H:
            masks[side] |= pc
        log(f"{side} arm traced on the mesh surface: length {arm_len / H:.2f} H, radius {r_arm / H:.3f} H")
        if os.environ.get("AUTORIG_DEBUG"):
            log(f"   {side} seg {len(seg)} pts, joints " + " ".join(f"{k[len(side):]}={np.round(v, 1).tolist()}" for k, v in out[side].items()))
        if os.environ.get("AUTORIG_DEBUG"):
            log(f"   rings s/H={np.round(ss[::3] / H, 2).tolist()} r/H={np.round(rs[::3] / H, 3).tolist()} tip={np.round(U[best], 3).tolist()}")
    return out, masks


def arm_mask_weights(names, Ws, G, J, masks):
    """Arm vertices may only use arm bones, other vertices may not use forearm/hand bones:
    stops weights jumping between an arm and the hip/thigh it touches."""
    if not masks:
        return Ws
    col = {n: i for i, n in enumerate(names)}
    W = np.concatenate(Ws).astype(np.float64)
    V = G["U"][G["rep"]]
    for side, m in masks.items():
        vm = m[G["rep"]]
        if os.environ.get("AUTORIG_DEBUG"):
            log(f"   {side} arm mask: {int(vm.sum())} vertices, z {V[vm, 2].min() if vm.any() else 0:.1f}..{V[vm, 2].max() if vm.any() else 0:.1f}, x {V[vm, 0].min() if vm.any() else 0:.1f}..{V[vm, 0].max() if vm.any() else 0:.1f}")
        arm_b = [c for n, c in col.items() if n.startswith(side) and
                 (n[len(side):].startswith(("Arm", "ForeArm", "Hand")))]
        low_b = [c for n, c in col.items() if n.startswith(side) and
                 n[len(side):].startswith(("ForeArm", "Hand"))]
        allow = np.zeros(len(names), bool)
        allow[arm_b] = True
        allow[col.get(side + "Shoulder", arm_b[0])] = True
        W[np.ix_(vm, ~allow)] = 0
        W[np.ix_(~vm, low_b)] = 0
        # the torso / dress the arm rests against must not ride on the upper arm either,
        # below the shoulder joint (tested: cutting right at the joint bends best)
        if side + "Arm" in col and side + "Arm" in J:
            ua = col[side + "Arm"]
            Hm = float(np.ptp(V[:, 2]))
            below = ~vm & (V[:, 2] < J[side + "Arm"][2] - float(os.environ.get("AUTORIG_UA_CUT", "0.0")) * Hm)
            rest = W[below].sum(1) - W[below, ua]
            cut = np.nonzero(below)[0][rest > 0.05]
            W[cut, ua] = 0
        empty = vm & (W.sum(1) < 1e-6)
        if empty.any():
            segs = [(c, J[names[c]], J.get(side + {"Arm": "ForeArm", "ForeArm": "Hand"}.get(names[c][len(side):], "HandTip")))
                    for c in arm_b if names[c][len(side):] in ("Arm", "ForeArm", "Hand")]
            d = np.stack([seg_dist(V[empty], a, b) for _, a, b in segs], axis=1)
            w = (1.0 / (d / (0.02 * float(np.ptp(V[:, 2]))) + 1.0)) ** 4
            w /= w.sum(1, keepdims=True)
            W[np.ix_(empty, [c for c, _, _ in segs])] = w
        s = W.sum(1, keepdims=True)
        W = np.where(s > 1e-9, W / np.maximum(s, 1e-12), W)
    out, off = [], 0
    for Wm in Ws:
        out.append(prune_weights(W[off:off + len(Wm)].astype(np.float32)))
        off += len(Wm)
    return out


# ----------------------------------------------------------------------------
# Fingers (mesh-surface analysis: the voxel grid is too coarse for finger gaps)
# ----------------------------------------------------------------------------
def mesh_graph(meshes, H):
    """All mesh vertices welded by position (glTF splits vertices at UV seams)
    plus the undirected edge list on the welded nodes."""
    Vs = [mesh_verts(o) for o in meshes]
    V = np.concatenate(Vs)
    key = np.round(V / (1e-5 * H)).astype(np.int64)
    _, first, rep = np.unique(key, axis=0, return_index=True, return_inverse=True)
    rep = rep.reshape(-1)
    U = V[first]
    E, T = [], []
    off = 0
    for o, Vm in zip(meshes, Vs):
        me = o.data
        me.calc_loop_triangles()
        if len(me.loop_triangles):
            t = np.empty(len(me.loop_triangles) * 3, np.int64)
            me.loop_triangles.foreach_get("vertices", t)
            T.append(rep[t.reshape(-1, 3) + off])
        ne = len(o.data.edges)
        if ne:
            e = np.empty(ne * 2, np.int64)
            o.data.edges.foreach_get("vertices", e)
            E.append(rep[e.reshape(-1, 2) + off])
        off += len(Vm)
    E = np.concatenate(E) if E else np.zeros((0, 2), np.int64)
    E = E[E[:, 0] != E[:, 1]]
    E = np.unique(np.sort(E, axis=1), axis=0)
    T = np.concatenate(T) if T else np.zeros((0, 3), np.int64)
    return dict(U=U, rep=rep, E=E, T=T, sizes=[len(v) for v in Vs])


def sub_csr(U, E, ids):
    """CSR adjacency of the sub-graph induced by node ids (local numbering)."""
    loc = np.full(len(U), -1, np.int64)
    loc[ids] = np.arange(len(ids))
    m = (loc[E[:, 0]] >= 0) & (loc[E[:, 1]] >= 0)
    a, b = loc[E[m, 0]], loc[E[m, 1]]
    w = np.linalg.norm(U[E[m, 0]] - U[E[m, 1]], axis=1)
    src = np.concatenate([a, b])
    dst = np.concatenate([b, a])
    ww = np.concatenate([w, w])
    o = np.argsort(src, kind="stable")
    indptr = np.zeros(len(ids) + 1, np.int64)
    np.add.at(indptr, src + 1, 1)
    return np.cumsum(indptr), dst[o], ww[o]


def dijkstra(csr, seeds, labels=None):
    import heapq
    indptr, ind, wts = csr
    n = len(indptr) - 1
    ip, nb, wl = indptr.tolist(), ind.tolist(), wts.tolist()
    dist = [math.inf] * n
    pred = [-1] * n
    lab = [-1] * n
    h = []
    for k, s in enumerate(seeds):
        s = int(s)
        dist[s] = 0.0
        lab[s] = int(labels[k]) if labels is not None else 0
        h.append((0.0, s))
    heapq.heapify(h)
    while h:
        d, u = heapq.heappop(h)
        if d > dist[u]:
            continue
        for j in range(ip[u], ip[u + 1]):
            v = nb[j]
            nd = d + wl[j]
            if nd < dist[v]:
                dist[v] = nd
                pred[v] = u
                lab[v] = lab[u]
                heapq.heappush(h, (nd, v))
    return np.array(dist), np.array(pred), np.array(lab)


def _centre(p, t, P, R):
    """centroid of the finger cross-section through surface point p (tangent t)"""
    d = P - p
    along = d @ t
    m = (np.abs(along) < 0.35 * R) & ((d ** 2).sum(1) < R * R)
    if m.sum() < 3:
        return p
    c = P[m].mean(0)
    return c - ((c - p) @ t) * t


# arclength fractions (wrist -> fingertip along the surface) of joints 1..3
FINGER_FRAC = {
    "Thumb": (0.20, 0.47, 0.73),
    "Index": (0.47, 0.71, 0.86),
    "Middle": (0.46, 0.70, 0.86),
    "Ring": (0.48, 0.71, 0.86),
    "Pinky": (0.53, 0.74, 0.87),
}


def detect_fingers(G, J, side, H):
    """Returns (joints dict, info dict) or (None, reason)."""
    U, E = G["U"], G["E"]
    w0, tip0 = J[side + "Hand"], J[side + "HandTip"]
    L = float(np.linalg.norm(tip0 - w0))
    if L < 0.01 * H:
        return None, "hand too small"
    ax = (tip0 - w0) / L
    s_all = (U - w0) @ ax
    perp = np.linalg.norm(U - w0 - s_all[:, None] * ax, axis=1)
    ids = np.nonzero((s_all > -0.05 * L) & (s_all < 1.8 * L) & (perp < 1.0 * L))[0]
    if len(ids) < 30:
        return None, "too few hand vertices"
    P, s = U[ids], s_all[ids]
    csr = sub_csr(U, E, ids)
    seeds = np.nonzero(s < 0.04 * L)[0]
    if len(seeds) == 0:
        return None, "no wrist vertices"
    geo, pred, _ = dijkstra(csr, seeds)
    ok = np.isfinite(geo)
    gmax = float(geo[ok].max()) if ok.any() else 0.0
    if gmax < 0.5 * L:
        return None, "hand not connected to wrist"

    # local maxima of the wrist distance = extremities (finger tips)
    rho = 0.07 * L
    cand = []
    okidx = np.nonzero(ok)[0]
    Pk, gk = P[okidx], geo[okidx]
    for c0 in range(0, len(okidx), 256):
        Q = Pk[c0:c0 + 256]
        near = ((Q[:, None, :] - Pk[None, :, :]) ** 2).sum(-1) < rho * rho
        nbmax = np.where(near, gk[None, :], -np.inf).max(1)
        for j in np.nonzero(gk[c0:c0 + 256] >= nbmax - 1e-12)[0]:
            cand.append(okidx[c0 + j])
    cand = [c for c in cand if geo[c] > 0.3 * gmax]
    cand.sort(key=lambda c: -geo[c])
    tips = []
    for c in cand:
        if all(np.linalg.norm(P[c] - P[t]) > 0.06 * L for t in tips):
            tips.append(c)
    tips = tips[:8]
    if len(tips) < 3:
        return None, f"{len(tips)} finger tip(s) found (mitten / fist?)"
    # real fingers are separated by a gap: going tip->tip over the surface is much
    # longer than the straight line. Bumps on a mitten fail this test.
    # prominence: walking over the surface from a tip to the nearest *longer* tip,
    # how deep does the wrist distance dip? Between two real fingers the walk goes
    # down through the web; from a knuckle bump it barely dips at all.
    keep = [tips[0]]
    ratios = {}
    for t in tips[1:]:
        longer = [u for u in tips if geo[u] > geo[t]]
        u = min(longer, key=lambda u: np.linalg.norm(P[t] - P[u]))
        _, pt, _ = dijkstra(csr, [t])
        k, low, guard = u, geo[u], 0
        while k != t and k >= 0 and guard < len(P):
            low = min(low, geo[k])
            k = pt[k]
            guard += 1
        ratios[t] = (geo[t] - low) / L
        if ratios[t] > 0.12:
            keep.append(t)
    if os.environ.get("AUTORIG_DEBUG"):
        for t in tips:
            log(f"  tip {side} {np.round(P[t], 3).tolist()} geo/L={geo[t] / L:.2f} "
                f"ratio={ratios.get(t, 0):.2f} keep={t in keep}")
        log(f"  L={L:.3f} wrist={np.round(w0, 3).tolist()} ax={np.round(ax, 2).tolist()}")
    keep = sorted(keep, key=lambda c: -geo[c])[:5]
    if len(keep) < 3:
        return None, f"only {len(keep)} separated finger(s)"

    # palm normal (smallest principal axis of the palm), pointing to the palm side
    palm = (s > 0.1 * L) & (s < 0.45 * L) & ok
    if palm.sum() >= 10:
        Q = P[palm] - P[palm].mean(0)
        nrm = np.linalg.svd(Q, full_matrices=False)[2][2]
    else:
        nrm = np.array([0.0, 0.0, -1.0])
    nrm = nrm - (nrm @ ax) * ax
    nrm /= max(np.linalg.norm(nrm), 1e-9)
    sgn = 1.0 if side == "Left" else -1.0
    pref = np.array([-sgn, 0.0, -1.0])  # palms face down and/or towards the body
    # curled fingers reveal the palm side directly
    bend = np.mean([((P[t] - w0) - ((P[t] - w0) @ ax) * ax) @ nrm for t in keep]) / L
    if abs(bend) > 0.08:
        if bend < 0:
            nrm = -nrm
    elif nrm @ pref < 0:
        nrm = -nrm

    # order the tips across the width of the hand. The thumb is the end of that row
    # standing furthest from its neighbour (ties: the shorter one).
    wdir = np.cross(nrm, ax)
    if wdir[1] > 0:
        wdir = -wdir  # front (-Y) first when no thumb decides it
    order = sorted(keep, key=lambda t: -((P[t] - w0) @ wdir))
    gaps = np.array([np.linalg.norm(P[a] - P[b]) for a, b in zip(order[:-1], order[1:])])
    g_front, g_back = gaps[0], gaps[-1]
    if abs(g_front - g_back) < 0.1 * max(g_front, g_back):
        back_is_thumb = geo[order[-1]] < geo[order[0]]
    else:
        back_is_thumb = g_back > g_front
    if back_is_thumb:
        order = order[::-1]
        gaps = gaps[::-1]
    if len(order) == 5:
        thumb = True
    else:  # 3-4 tips: cartoon hand with a thumb, or a hand whose thumb was missed
        thumb = len(gaps) >= 2 and gaps[0] > 1.3 * np.median(gaps[1:])
        if not thumb and back_is_thumb:
            order = order[::-1]  # no thumb: keep index finger in front
        if not thumb:
            # the thumb leaves the palm plane (it points forward / down in a T-pose),
            # the fingers lie in it: a tip far off the plane is the thumb
            off = {t: abs(float((P[t] - w0) @ nrm)) for t in order}
            c = max(order, key=off.get)
            rest = [off[t] for t in order if t != c]
            if os.environ.get("AUTORIG_DEBUG"):
                log(f"  {side} palm-plane offsets/L: {[round(off[t] / L, 2) for t in order]} nrm={np.round(nrm, 2).tolist()} gaps={np.round(gaps / L, 2).tolist()}")
            if c in (order[0], order[-1]) and off[c] > 0.10 * L and off[c] > 3 * max(np.median(rest), 0.02 * L):
                lat = lambda t: float((P[t] - w0) @ wdir)
                others = sorted([t for t in order if t != c], key=lambda t: abs(lat(t) - lat(c)))
                order = [c] + others
                thumb = True
                log(f"{side} hand: thumb told apart by leaving the palm plane ({off[c] / L:.2f} L)")
    names = (["Thumb"] if thumb else []) + list(FINGERS[1:1 + len(order) - (1 if thumb else 0)])

    # the voxel fingertip can sit off-centre: re-aim the hand axis at the mean of the
    # finger tips and redo the wrist cut + surface paths with it
    ftips = [t for t, nm in zip(order, names) if nm != "Thumb"]
    ax2 = np.mean([P[t] for t in ftips], 0) - w0
    if np.linalg.norm(ax2) > 1e-9:
        ax = ax2 / np.linalg.norm(ax2)
        s = (P - w0) @ ax
        seeds2 = np.nonzero(s < 0.04 * L)[0]
        if len(seeds2):
            seeds = seeds2
            geo, pred, _ = dijkstra(csr, seeds)

    tip_pts = np.array([P[t] for t in order])
    out, rolls, paths = {}, {}, {}
    for nm, t in zip(names, order):
        chain = [t]
        while pred[chain[-1]] >= 0:
            chain.append(pred[chain[-1]])
        chain = chain[::-1]  # wrist -> tip
        C = P[chain]
        seg = np.linalg.norm(np.diff(C, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        dd = np.linalg.norm(tip_pts - P[t], axis=1)
        dd = dd[dd > 1e-9]
        spacing = float(dd.min()) if len(dd) else 0.2 * L
        R = float(np.clip(1.0 * spacing, 0.05 * L, 0.15 * L))
        k = side + "Hand" + nm
        eps = 0.02
        for i, f in enumerate(FINGER_FRAC[nm] + (0.96,), start=1):
            p = at_arclen(C, f)
            tg = at_arclen(C, min(f + eps, 1.0)) - at_arclen(C, max(f - eps, 0.0))
            tg /= max(np.linalg.norm(tg), 1e-9)
            out[f"{k}{i}"] = _centre(p, tg, P, R)
        for i in (1, 2, 3):
            rolls[f"{k}{i}"] = nrm.tolist()
        paths[nm] = (np.array(chain), arc / max(arc[-1], 1e-9))
    mids = [out[side + "Hand" + n + "1"] for n in names if n != "Thumb"]
    out[side + "HandEnd"] = out.get(side + "HandMiddle1", np.mean(mids, 0))
    info = dict(ids=ids, csr=csr, s=s, L=L, ax=ax, seeds=seeds, names=names, paths=paths, bend=abs(bend))
    return (out, rolls), info


def refine_wrist(G, J, side):
    """Wrist = thinnest cross-section of the mesh between the elbow and the
    fingertip (the proportional guess lands inside the palm on big hands)."""
    U = G["U"]
    e, tip = np.array(J[side + "ForeArm"]), np.array(J[side + "HandTip"])
    Lt = float(np.linalg.norm(tip - e))
    if Lt < 1e-6:
        return
    d = (tip - e) / Lt
    s = (U - e) @ d
    perp = np.linalg.norm(U - e - s[:, None] * d, axis=1)
    near = (s > 0.15 * Lt) & (s < 0.99 * Lt) & (perp < 0.3 * Lt)
    Us, ss, ps = U[near], s[near], perp[near]
    ts = np.linspace(0.25, 0.95, 36)
    rad, cen = [], []
    for t in ts:
        m = np.abs(ss - t * Lt) < 0.025 * Lt
        if m.sum() < 6:
            rad.append(np.inf)
            cen.append(None)
            continue
        c = Us[m].mean(0)
        c = c - ((c - e) @ d - t * Lt) * d
        rad.append(float(np.mean(np.linalg.norm(Us[m] - c - ((Us[m] - c) @ d)[:, None] * d, axis=1))))
        cen.append(c)
    rad = np.array(rad)
    if not np.isfinite(rad).any():
        return
    sm = rad.copy()
    fin = np.isfinite(rad)
    sm[fin] = smooth1d(rad[fin], 3)
    if os.environ.get("AUTORIG_DEBUG"):
        log(f"  {side} wrist profile: " + " ".join(f"{t:.2f}:{r * 1000:.0f}" for t, r in zip(ts, sm)))
    # palm = widest section in the distal half; forearm minimum proximal to it;
    # wrist = where the section has grown 20% of the way from forearm to palm
    fin = np.isfinite(sm)
    dist_half = fin & (ts >= 0.5)
    if not dist_half.any():
        return
    ip = int(np.argmax(np.where(dist_half, sm, -np.inf)))
    prox = fin & (ts >= 0.3) & (np.arange(len(ts)) < ip)
    if not prox.any():
        return
    im = int(np.argmin(np.where(prox, sm, np.inf)))
    thr = sm[im] + 0.2 * (sm[ip] - sm[im])
    i = next((k for k in range(im, ip + 1) if sm[k] >= thr), ip)
    if cen[i] is None:
        return
    old = J[side + "Hand"]
    J[side + "Hand"] = cen[i]
    log(f"{side} wrist refined: {np.round(old, 3).tolist()} -> {np.round(cen[i], 3).tolist()} (t={ts[i]:.2f})")


def _section_center(V, p, d, H, R=0.05, slab=0.012):
    """centre (and radius) of the mesh cross-section through p perpendicular to d:
    the middle of the section's extent, re-centred a few times so that only the limb
    around p counts, not the torso next to it"""
    d = d / np.linalg.norm(d)
    e1 = np.cross(d, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(d, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    Vn = V[np.abs((V - p) @ d) < slab * H]
    c, r, rad = p.copy(), R * H, None
    for _ in range(3):
        q = Vn - c
        a, b = q @ e1, q @ e2
        m = a * a + b * b < r * r
        if m.sum() < 4:
            return None, None
        c = c + e1 * 0.5 * (a[m].min() + a[m].max()) + e2 * 0.5 * (b[m].min() + b[m].max())
        rad = 0.5 * max(np.ptp(a[m]), np.ptp(b[m]))
        r = min(r, 1.6 * rad + 0.004 * H)
    return c, rad


SHOULDER_UP = float(os.environ.get("AUTORIG_SHOULDER_UP", "0.5"))
SHOULDER_TRIES = tuple(float(x) for x in os.environ.get("AUTORIG_SHOULDER_TRIES", "0.05,0.1,0.15").split(",") if x)


def refine_arm(V, J, side, H):
    """The voxel arm path is only a few voxels thick: it cuts the inside corner of the
    elbow and the armpit, so the elbow lands on the underside of the arm (or at a fixed
    fraction when the arm is bent) and the shoulder at the armpit. Follow the centre of
    the mesh cross-sections from the wrist up the arm instead: the elbow is where that
    centre line bends, the armpit where the section suddenly widens into the torso, and
    the shoulder joint sits on the upper-arm axis half an arm radius beyond the armpit"""
    W, S0, E0 = (np.asarray(J[side + k], float) for k in ("Hand", "Arm", "ForeArm"))
    L0 = float(np.linalg.norm(S0 - W))
    if L0 < 1e-6:
        return False
    d = (S0 - W) / L0
    c, r = _section_center(V, W, d, H)
    if c is None:
        return False
    P, R = [c], [r]
    for _ in range(80):
        c, r = _section_center(V, P[-1] + d * 0.01 * H, d, H)
        if c is None:
            break
        nd = c - P[-1]
        if np.linalg.norm(nd) < 1e-9:
            break
        d = 0.6 * d + 0.4 * nd / np.linalg.norm(nd)
        d /= np.linalg.norm(d)
        P.append(c)
        R.append(r)
        if r > 0.06 * H or np.linalg.norm(c - W) > 1.3 * L0:
            break
    P, R = np.array(P), np.array(R)
    if len(P) < 8:
        log(f"{side} arm: mesh centre line too short, voxel joints kept")
        return False
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    i0 = int(np.searchsorted(s, 0.35 * L0))
    ia = next((i for i in range(i0 + 3, len(P)) if R[i] > 1.45 * np.median(R[i0:i])), len(P) - 1)

    def turn(i, k=3):
        u, v = P[i] - P[max(i - k, 0)], P[min(i + k, len(P) - 1)] - P[i]
        return math.degrees(math.acos(np.clip(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12), -1, 1)))
    # a thick arm against the torso does not widen much at the armpit, but the centre line
    # turns sharply where it leaves the arm for the torso
    i1 = int(np.searchsorted(s, 0.5 * L0))
    ia = next((i for i in range(i1, ia) if turn(i) > 40), ia)
    # the elbow is about halfway between wrist and shoulder. The centre line also bends where a muscular upper arm
    # meets the shoulder, often more than at a nearly straight elbow: bends count less the further they are from halfway
    bend, ie, top = 0.0, None, 0.0
    for i in range(3, ia - 2):
        f = s[i] / s[ia]
        if 0.33 <= f <= 0.76:
            a = turn(i, 5)  # over a longer stretch than one dent of a low-poly arm
            worth = a * math.exp(-((f - 0.54) / 0.2) ** 2)
            if worth > top:
                bend, ie, top = a, i, worth
    if os.environ.get("AUTORIG_DEBUG"):
        log(f"  {side} arm bends: " + " ".join(f"{s[i] / s[ia]:.2f}:{turn(i, 5):.0f}" for i in range(3, ia - 2)) + f"  -> {bend:.0f} worth {top:.0f}")
    if np.linalg.norm(P[ia] - S0) > np.linalg.norm(P[ia] - E0):
        # the section widened / turned on the forearm (a sleeve, a bracer): not the armpit
        log(f"{side} arm: mesh centre line stopped before the shoulder, voxel joints kept")
        return False
    straight = ie is None or top < 10
    # arms held out to the side are free of the body: the voxel elbow is good there, and a bend far from it is the edge
    # of a glove or a sleeve
    held_out = abs(S0[2] - W[2]) < 0.35 * L0
    if not straight and held_out and np.linalg.norm(P[ie] - E0) > 0.03 * H:
        straight = True
    if straight:
        ie = int(np.searchsorted(s, 0.45 * s[ia]))
    if ie >= ia:
        return False
    j0 = ie + max(1, (ia - ie) // 5)
    U = P[j0:ia] if ia - j0 >= 2 else P[ie:ia + 1]
    cu = U.mean(0)
    ax = np.linalg.svd(U - cu)[2][0]
    if ax @ (P[ia] - P[ie]) < 0:
        ax = -ax
    droop = math.degrees(math.asin(float(np.clip(ax[2], -1, 1))))  # > 0: the arm hangs down from the shoulder
    if bend >= 50 or droop <= -15:  # the centre line wandered off the arm
        log(f"{side} arm: mesh centre line implausible (bend {bend:.0f} deg, upper arm {droop:.0f} deg), voxel joints kept")
        return False
    elbow = P[ie]
    if straight:  # no bend to go by: keep the proportional elbow, centred in the arm
        c, _ = _section_center(V, E0, S0 - W, H)
        elbow = E0 if c is None else c
    J[side + "ForeArm"] = elbow
    msg = f"{side} arm on the mesh: elbow {np.round(E0, 3).tolist()} -> {np.round(elbow, 3).tolist()} (bend {bend:.0f} deg)"
    shoulder = cu + ax * ((P[ia] - cu) @ ax) + ax * SHOULDER_UP * float(np.median(R[ie:ia]))
    cxb = float(J["Hips"][0]) if "Hips" in J else 0.0
    # T-pose: the armpit is the side of the torso and the voxel shoulder is already good.
    # The shoulder only ever moves in towards the body.
    if droop >= 25 and np.linalg.norm(shoulder - S0) < 0.16 * H and abs(shoulder[0] - cxb) <= abs(S0[0] - cxb) + 0.02 * H:
        J[side + "Arm"] = shoulder
        msg += f", shoulder {np.round(S0, 3).tolist()} -> {np.round(shoulder, 3).tolist()}"
    log(msg)
    return True


def refine_arms(meshes, J, H, symmetric, skip=()):
    """refine_arm for both arms, then keep the shoulders / elbows symmetric and the
    clavicles and neck in step with the new shoulders"""
    V = all_verts(meshes)
    keep = {k: np.array(J[k], float) for k in ("LeftArm", "LeftForeArm", "RightArm", "RightForeArm") if k in J}
    done = [s for s in ("Left", "Right") if s not in skip and s + "Hand" in J and refine_arm(V, J, s, H)]
    if symmetric and len(done) == 1:  # one arm went wrong on the mesh: trust neither
        J.update(keep)
        log("only one arm could be followed on the mesh -> voxel arm joints kept on both sides")
        return
    if not done:
        return
    if symmetric:
        cx = 0.5 * (J["LeftArm"][0] + J["RightArm"][0])
        for k in ("Arm", "ForeArm"):
            Lp, Rp = J["Left" + k], J["Right" + k]
            dx = 0.5 * ((Lp[0] - cx) + (cx - Rp[0]))
            y, z = 0.5 * (Lp[1] + Rp[1]), 0.5 * (Lp[2] + Rp[2])
            J["Left" + k], J["Right" + k] = np.array([cx + dx, y, z]), np.array([cx - dx, y, z])
    fix_neck(J)
    for side in ("Left", "Right"):
        if side + "Shoulder" in J and "Neck" in J:
            sh = J[side + "Shoulder"]
            J[side + "Shoulder"] = np.array([sh[0], J[side + "Arm"][1], 0.5 * (J[side + "Arm"][2] + J["Neck"][2])])


HEAD_HALF_WIDTH = 0.24  # of the body's height, up to the head: more than that is a big-headed character


def refine_body(meshes, J, vox, info):
    """Hips, knees, ankles, spine, neck and head where riggers put them.

    The voxel detector finds places it can see: the crotch, the middle of the foot, the middle of the neck. The joints
    are not there: the crotch of trousers or a coat hangs below the hip joints, the ankle is under the shin and not in
    the middle of the foot, and the neck and head turn at the back of the neck. Checked against characters that came
    with a skeleton (Mixamo, Ready Player Me, VRM and others)."""
    H, zmin, V = vox["H"], float(vox["bmin"][2]), vox["V"]
    if any(k not in J for k in ("LeftUpLeg", "RightUpLeg", "LeftFoot", "RightFoot", "Neck", "Head", "Hips")):
        return
    if (J["Neck"][2] - zmin) / H < 0.70:
        # a big-headed character, about which human proportions say nothing; or a person under a tall helmet or with
        # something held above the head: the arms are as long as a grown body's then
        tall = (float(J["Neck"][2]) - zmin) / 0.86
        arm = np.mean([np.linalg.norm(J[s + "ForeArm"] - J[s + "Arm"]) + np.linalg.norm(J[s + "Hand"] - J[s + "ForeArm"])
                       for s in ("Left", "Right")]) if all(s + p in J for s in ("Left", "Right") for p in ("Arm", "ForeArm", "Hand")) else 0.0
        above = V[V[:, 2] > float(J["Neck"][2]) + 0.03 * tall]
        head = float(np.percentile(np.abs(above[:, 0] - J["Head"][0]), 80)) / tall if len(above) else 1.0
        if os.environ.get("AUTORIG_DEBUG"):
            log(f"   low neck: arm {arm / tall:.2f}, half width of what is above it {head:.2f} of the body")
        if arm < 0.28 * tall or head > HEAD_HALF_WIDTH:
            return
        log(f"something above the head: the body itself is {tall / H:.2f} of the model's height")
        H = tall
    old_hip = 0.5 * (J["LeftUpLeg"][2] + J["RightUpLeg"][2])
    crotch = float(info.get("crotch_z", old_hip))
    hip = 0.35 * old_hip + 0.65 * (zmin + 0.535 * H)
    if crotch > zmin + 0.40 * H and not info.get("robe"):  # the legs are really seen to part here
        hip = float(np.clip(hip, crotch + 0.03 * H, crotch + 0.105 * H))
    for side in ("Left", "Right"):
        up, foot = J[side + "UpLeg"], J[side + "Foot"]
        J[side + "UpLeg"] = np.array([up[0], up[1], hip])
        ankle_z = zmin + 0.115 * (hip - zmin)
        # the lower shin, just above the foot
        z = zmin + 0.19 * (hip - zmin)
        near = V[(np.abs(V[:, 2] - z) < 0.012 * H) & (np.hypot(V[:, 0] - foot[0], V[:, 1] - foot[1]) < 0.09 * H)]
        y = foot[1]
        if len(near) >= 6:
            y = 0.5 * float(near[:, 1].min() + near[:, 1].max())
        if y > foot[1]:  # the foot points to -Y, so the shin is behind the middle of the foot
            foot = np.array([foot[0], min(y, foot[1] + 0.08 * H), foot[2]])
        J[side + "Foot"] = np.array([foot[0], foot[1], max(ankle_z, foot[2])])
        knee = J[side + "Leg"]
        J[side + "Leg"] = np.array([knee[0], knee[1], J[side + "Foot"][2] + 0.49 * (hip - J[side + "Foot"][2])])
    neck = J["Neck"]
    J["Neck"] = neck = np.array([neck[0], neck[1] + 0.018 * H, neck[2]])
    back = float(J["Head"][1])  # at most straight above the neck; a head further back than that stays there
    back = max(back, min(back + 0.028 * H, neck[1]))
    J["Head"] = np.array([J["Head"][0], back, J["Head"][2]])
    J["HeadTop"] = np.array([J["Head"][0], J["Head"][1], J["HeadTop"][2]])
    J["Hips"] = np.array([J["Hips"][0], J["Hips"][1], hip + 0.10 * (neck[2] - hip)])
    for name, f in (("Spine", 0.27), ("Spine1", 0.50), ("Spine2", 0.73)):
        if name in J:
            J[name] = np.array([J[name][0], J[name][1], hip + f * (neck[2] - hip)])
    log(f"hips {(old_hip - zmin) / H:.2f} -> {(hip - zmin) / H:.2f} H, ankles under the shins, head and neck at the back of the neck")


def raise_shoulders(J, H, skip=None):
    """The arm is followed along the middle of its flesh, but the shoulder joint sits in the upper part of it, under the
    collar bone's end: a little higher with the arms held out, more with hanging arms, whose deltoid lies below it."""
    for side in ("Left", "Right"):
        if side == skip or side + "Arm" not in J or side + "ForeArm" not in J:
            continue
        a, d = np.asarray(J[side + "Arm"], float), np.asarray(J[side + "ForeArm"], float) - J[side + "Arm"]
        hang = float(np.clip(-d[2] / max(np.linalg.norm(d), 1e-9) / 0.7, 0.0, 1.0))
        up = (0.009 + 0.016 * hang) * H
        up = min(up, max(0.0, float(J["Neck"][2]) - 0.01 * H - a[2])) if "Neck" in J else up
        J[side + "Arm"] = a + np.array([0.0, 0.0, up])
        if side + "Shoulder" in J:
            J[side + "Shoulder"] = np.asarray(J[side + "Shoulder"], float) + np.array([0.0, 0.0, up])


def mirror_fingers(J, rolls, src, dst, cx):
    for k in [k for k in J if k.startswith(src + "Hand") and k != src + "Hand"]:
        if k == src + "HandTip":
            continue
        p = J[k]
        J[dst + k[len(src):]] = np.array([2 * cx - p[0], p[1], p[2]])
    for k, v in list(rolls.items()):
        if k.startswith(src):
            rolls[dst + k[len(src):]] = [-v[0], v[1], v[2]]


FINGER_LEN = {"Index": 0.95, "Middle": 1.0, "Ring": 0.95, "Pinky": 0.8}


def complete_fingers(J, rolls, side, names):
    """Fill in fingers the surface analysis missed (merged pinky, thumb against the
    palm) from the spacing and shape of the fingers that were found."""
    have = [f for f in FINGERS[1:] if f in names]
    if len(have) < 2:
        return []
    k = lambda f, i: f"{side}Hand{f}{i}"
    pos = {f: FINGERS.index(f) for f in FINGERS[1:]}
    # step between neighbouring fingers, per joint
    steps = []
    for a, b in zip(have[:-1], have[1:]):
        n = pos[b] - pos[a]
        steps.append([(J[k(b, i)] - J[k(a, i)]) / n for i in (1, 2, 3, 4)])
    step = [np.mean([st[i] for st in steps], 0) for i in range(4)]
    added = []
    for f in FINGERS[1:]:
        if f in names:
            continue
        ref = min(have, key=lambda h: abs(pos[h] - pos[f]))
        n = pos[f] - pos[ref]
        base = J[k(ref, 1)] + n * step[0]
        sc = FINGER_LEN[f] / FINGER_LEN[ref]
        for i in (1, 2, 3, 4):
            J[k(f, i)] = base + (J[k(ref, i)] + n * step[i - 1] - base) * sc
            if i < 4:
                rolls[k(f, i)] = rolls[k(ref, i)]
        added.append(f)
    if "Thumb" not in names:
        w = J[side + "Hand"]
        i1 = J[k("Index", 1)]
        out = -step[0] / max(np.linalg.norm(step[0]), 1e-9)  # away from the middle finger
        flen = np.linalg.norm(J[k("Index", 4)] - i1) + np.linalg.norm(i1 - w)
        base = w + 0.35 * (i1 - w) + out * 1.2 * np.linalg.norm(step[0])
        d = (i1 - w) / max(np.linalg.norm(i1 - w), 1e-9)
        d = d * 0.75 + out * 0.66
        d /= np.linalg.norm(d)
        for i, f in enumerate((0.0, 0.38, 0.68, 1.0), start=1):
            J[k("Thumb", i)] = base + d * f * 0.5 * flen
            if i < 4:
                rolls[k("Thumb", i)] = rolls[k("Index", i)]
        added.insert(0, "Thumb")
    return added


def template_fingers(G, J, side, H):
    """Hands whose fingers are not modelled apart (mitten, fingers pressed together):
    lay out five fingers over the hand's own width and length."""
    U = G["U"]
    w0, tip0 = J[side + "Hand"], J[side + "HandTip"]
    L = float(np.linalg.norm(tip0 - w0))
    if L < 0.01 * H:
        return None
    ax = (tip0 - w0) / L
    s = (U - w0) @ ax
    perp = np.linalg.norm(U - w0 - s[:, None] * ax, axis=1)
    m = (s > 0) & (s < 1.15 * L) & (perp < 0.7 * L)
    if m.sum() < 30:
        return None
    P, s = U[m], s[m]
    pm = (s > 0.15 * L) & (s < 0.6 * L)
    Q = P[pm] - P[pm].mean(0) if pm.sum() >= 10 else P - P.mean(0)
    vt = np.linalg.svd(Q - np.outer(Q @ ax, ax), full_matrices=False)[2]
    nrm = vt[1]  # thinnest direction of the palm
    nrm = nrm - (nrm @ ax) * ax
    nrm /= max(np.linalg.norm(nrm), 1e-9)
    sgn = 1.0 if side == "Left" else -1.0
    if nrm @ np.array([-sgn, 0.0, -1.0]) < 0:
        nrm = -nrm
    wdir = np.cross(nrm, ax)
    wdir /= max(np.linalg.norm(wdir), 1e-9)
    if wdir[1] > 0:
        wdir = -wdir  # thumb on the front (-Y) side, as in a T- or A-pose
    tip_s = float(np.percentile(s, 99))
    band = (s > 0.45 * L) & (s < 0.65 * L)
    wv = (P[band] - w0) @ wdir if band.sum() >= 6 else (P - w0) @ wdir
    wlo, whi = np.percentile(wv, 5), np.percentile(wv, 95)
    width = whi - wlo
    nc = float(np.median((P - w0) @ nrm))
    out, rolls = {}, {}
    for j, f in enumerate(FINGERS[1:]):  # index at the thumb side
        wc = whi - (j + 0.5) * width / 4
        lane = np.abs((P - w0) @ wdir - wc) < width / 8
        ts = float(np.percentile(s[lane], 98)) if lane.sum() >= 4 else tip_s
        for i, fr in enumerate(FINGER_FRAC[f] + (0.96,), start=1):
            out[f"{side}Hand{f}{i}"] = w0 + ax * fr * ts + wdir * wc + nrm * nc
    d = 0.75 * ax + 0.66 * wdir
    d /= np.linalg.norm(d)
    base = w0 + ax * 0.18 * L + wdir * (whi - 0.1 * width) + nrm * nc
    for i, fr in enumerate((0.0, 0.38, 0.68, 1.0), start=1):
        out[f"{side}HandThumb{i}"] = base + d * fr * 0.5 * L
    for f in FINGERS:
        for i in (1, 2, 3):
            rolls[f"{side}Hand{f}{i}"] = nrm.tolist()
    out[side + "HandEnd"] = out[side + "HandMiddle1"]
    return out, rolls


def split_fingers(G, J, side, H, thumb_tip=None):
    """Hands whose fingers are modelled apart, also when a finger is built from loose
    segments (robots, armour): seen through the palm, past the webs every finger is its
    own blob. Fit a straight line through each blob and put the joints on it."""
    from scipy import ndimage
    U, T = G["U"], G.get("T")
    if T is None or not len(T):
        return None
    w0 = np.asarray(J[side + "Hand"], float)
    tip0 = np.asarray(J.get(side + "HandTip", w0), float)
    L = float(np.linalg.norm(tip0 - w0))
    if L < 0.02 * H:
        return None
    ax0 = (tip0 - w0) / L
    s0_ = (U - w0) @ ax0
    perp = np.linalg.norm(U - w0 - s0_[:, None] * ax0, axis=1)
    hand = (s0_ > -0.1 * L) & (s0_ < 1.8 * L) & (perp < 0.9 * L)
    if hand.sum() < 40:
        return None
    sgn = 1.0 if side == "Left" else -1.0
    pm = hand & (s0_ > 0.1 * L) & (s0_ < 0.5 * L)
    Q = U[pm] - U[pm].mean(0) if pm.sum() >= 10 else U[hand] - U[hand].mean(0)
    Q = Q - np.outer(Q @ ax0, ax0)
    cands = [np.linalg.svd(Q, full_matrices=False)[2][1], np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])]
    tt = np.asarray(thumb_tip, float) if thumb_tip is not None else None
    debug = os.environ.get("AUTORIG_DEBUG")

    def attempt(nrm):
        nrm = nrm - (nrm @ ax0) * ax0
        if np.linalg.norm(nrm) < 0.5:
            return None
        nrm = nrm / np.linalg.norm(nrm)
        if nrm @ np.array([-sgn, 0.0, -1.0]) < 0:
            nrm = -nrm  # towards the palm side
        h_ = (U - w0) @ nrm
        hp = float(np.median(h_[pm])) if pm.sum() else 0.0
        ax = ax0
        # thumb: vertices around the line from the palm to the detected thumb tip
        if tt is not None:
            tb = w0 + 0.25 * (tt - w0)
            tz = hand & (seg_dist(U, tb, tt) < 0.22 * L) & (np.abs(h_ - hp) > 0.07 * L)
        else:
            tz = hand & (s0_ > 0.1 * L) & (s0_ < 0.75 * L) & (np.abs(h_ - hp) > 0.16 * L)
        wdir = np.cross(nrm, ax)
        wdir /= max(np.linalg.norm(wdir), 1e-9)
        if wdir[1] > 0:
            wdir = -wdir  # thumb side (front, -Y) first
        s_ = (U - w0) @ ax
        lat = (U - w0) @ wdir
        r = 0.007 * L
        s_lo, l_lo = -0.1 * L, float(lat[hand].min()) - r
        ns, nl = int(1.9 * L / r) + 2, int((float(lat[hand].max()) - l_lo) / r) + 2
        img = np.zeros((ns, nl), bool)
        tri = T[hand[T].all(1) & ~tz[T].any(1)]
        A2 = np.stack([(s_[tri] - s_lo) / r, (lat[tri] - l_lo) / r], -1)
        for a2 in A2:
            lo, hi = np.floor(a2.min(0)).astype(int), np.ceil(a2.max(0)).astype(int) + 1
            gx, gy = np.mgrid[lo[0]:hi[0], lo[1]:hi[1]]
            pts = np.c_[gx.ravel(), gy.ravel()] + 0.5
            v0, v1, v2 = a2
            den = (v1[1] - v2[1]) * (v0[0] - v2[0]) + (v2[0] - v1[0]) * (v0[1] - v2[1])
            if abs(den) < 1e-12:
                continue
            l1 = ((v1[1] - v2[1]) * (pts[:, 0] - v2[0]) + (v2[0] - v1[0]) * (pts[:, 1] - v2[1])) / den
            l2 = ((v2[1] - v0[1]) * (pts[:, 0] - v2[0]) + (v0[0] - v2[0]) * (pts[:, 1] - v2[1])) / den
            q = pts[(l1 >= 0) & (l2 >= 0) & (1 - l1 - l2 >= 0)].astype(int)
            q = q[(q[:, 0] >= 0) & (q[:, 0] < ns) & (q[:, 1] >= 0) & (q[:, 1] < nl)]
            img[q[:, 0], q[:, 1]] = True
        img = ndimage.binary_closing(img, np.ones((2, 1)))  # pixel cracks along a finger
        best, best_s = [], None
        I, Jg = np.mgrid[0:ns, 0:nl]
        Sg, Lg = I * r + s_lo, Jg * r + l_lo  # grid in hand units
        lc = float(np.median(lat[hand]))
        for th in np.radians(np.arange(-40, 41, 10)):  # the knuckle line can be slanted
          u = Sg * math.cos(th) + (Lg - lc) * math.sin(th)
          for c0 in np.linspace(0.25 * L, 0.9 * L, 27):
            cut = img & (u > c0)
            lab, n = ndimage.label(cut)
            blobs = []
            for k in range(1, n + 1):
                ii, jj = np.nonzero(lab == k)
                if len(ii) >= 10 and np.hypot(np.ptp(ii), np.ptp(jj)) * r > 0.12 * L:
                    if tt is not None:  # a leftover of the thumb is no finger
                        c3 = w0 + ax * (ii.mean() * r + s_lo) + wdir * (jj.mean() * r + l_lo) + nrm * hp
                        if float(seg_dist(c3[None], w0 + 0.25 * (tt - w0), tt)[0]) < 0.15 * L:
                            continue
                    blobs.append((ii, jj))
            if len(best) < len(blobs) <= 4:
                best, best_s = blobs, c0
        return dict(nrm=nrm, ax=ax, wdir=wdir, s_=s_, lat=lat, h_=h_, hp=hp, tz=tz, r=r, s_lo=s_lo,
                    l_lo=l_lo, best=best, best_s=best_s, img=img)
    tries = [t for t in (attempt(n) for n in cands) if t is not None]
    if debug:
        log(f"  {side} silhouette finger blobs per view: {[len(t['best']) for t in tries]}")
    if not tries:
        return None
    R = max(tries, key=lambda t: len(t["best"]))
    best = R["best"]
    if len(best) < 3:
        return None
    nrm, ax, wdir, s_, lat, h_, hp, tz, r = (R[k] for k in ("nrm", "ax", "wdir", "s_", "lat", "h_", "hp", "tz", "r"))

    def h_at(p2, rad):  # middle of the finger thickness at this point
        m = hand & ~tz & ((s_ - p2[0]) ** 2 + (lat - p2[1]) ** 2 < rad * rad)
        return 0.5 * (h_[m].min() + h_[m].max()) if m.sum() >= 2 else hp
    fingers = []
    for ii, jj in best:
        P2 = np.c_[ii * r + R["s_lo"] + r / 2, jj * r + R["l_lo"] + r / 2]
        c = P2.mean(0)
        d = np.linalg.svd(P2 - c, full_matrices=False)[2][0]
        if d @ (c - np.array([0.0, float(np.median(lat[hand]))])) < 0:
            d = -d  # pointing away from the wrist
        t = (P2 - c) @ d
        fingers.append((c, d, float(t.min()), float(t.max()), float(np.ptp(jj) * r)))
    has_thumb = int(tz.sum()) >= 8
    tl = float(np.median(lat[tz])) if has_thumb else float(lat[hand].min())
    fingers.sort(key=lambda f: abs(float(f[0][1]) - tl))
    names = list(FINGERS[1:1 + len(fingers)])
    out, rolls = {}, {}
    for nm, (c, d, t0, t1, wid) in zip(names, fingers):
        a0 = c + d * (t0 - 0.35 * (t1 - t0))  # the knuckle sits in the palm, behind the web
        a1 = c + d * t1
        if a0[0] < 0.4 * L and d[0] > 0.3:  # ...but not back at the wrist
            a0 = a0 + d * ((0.4 * L - a0[0]) / d[0])
        for i, f in enumerate((0.0, 0.45, 0.75, 1.0), start=1):
            p2 = a0 + (a1 - a0) * f
            out[f"{side}Hand{nm}{i}"] = w0 + ax * p2[0] + wdir * p2[1] + nrm * h_at(p2, max(0.6 * wid, 0.04 * L))
            if i < 4:
                rolls[f"{side}Hand{nm}{i}"] = nrm.tolist()
    if has_thumb:
        C = U[tz]
        ctr = C.mean(0)
        d = np.linalg.svd(C - ctr, full_matrices=False)[2][0]
        far = C[np.argmax(np.linalg.norm(C - w0, axis=1))]
        if (far - ctr) @ d < 0:
            d = -d
        t = (C - ctr) @ d
        a0, a1 = ctr + d * t.min(), ctr + d * t.max()
        if tt is not None:
            a1 = tt  # the tip found on the surface
        a0 = a0 + (w0 - a0) * 0.3  # thumb base towards the wrist
        for i, f in enumerate((0.0, 0.38, 0.68, 1.0), start=1):
            out[f"{side}HandThumb{i}"] = a0 + (a1 - a0) * f
            if i < 4:
                rolls[f"{side}HandThumb{i}"] = nrm.tolist()
        names = ["Thumb"] + names
    out[side + "HandEnd"] = out[side + "HandMiddle1"]
    log(f"{side} hand: {len(names)} fingers from the hand silhouette (cut at {R['best_s'] / L:.2f} of the hand)")
    return out, rolls, names


def generic_fingers(J, side, H):
    """last resort (blob / low-poly hands, no usable mesh): five fingers laid out from the
    hand bone alone, palm facing down as in a T-pose, thumb at the front"""
    if side + "Hand" not in J:
        return None
    w0 = np.asarray(J[side + "Hand"], float)
    tip0 = np.asarray(J.get(side + "HandTip", J.get(side + "HandEnd", w0)), float)
    L = float(np.linalg.norm(tip0 - w0))
    if L < 0.02 * H:  # no hand length: use the forearm direction and a proportional hand
        fa = J.get(side + "ForeArm")
        if fa is None:
            return None
        d = w0 - np.asarray(fa, float)
        if np.linalg.norm(d) < 1e-6:
            return None
        L = 0.1 * H
        tip0 = w0 + d / np.linalg.norm(d) * L
    ax = (tip0 - w0) / L
    nrm = np.array([0.0, 0.0, -1.0]) - ax[2] * ax  # palm down
    if np.linalg.norm(nrm) < 0.3:  # hand pointing up / down: palm towards the body
        sgn = 1.0 if side == "Left" else -1.0
        nrm = np.array([-sgn, 0.0, 0.0]) - ax[0] * ax
    nrm /= np.linalg.norm(nrm)
    wdir = np.cross(nrm, ax)
    wdir /= max(np.linalg.norm(wdir), 1e-9)
    if wdir[1] > 0:
        wdir = -wdir  # thumb / index at the front
    width = 0.42 * L
    out, rolls = {}, {}
    for j, f in enumerate(FINGERS[1:]):
        wc = width / 2 - (j + 0.5) * width / 4
        ts = L * (0.92, 1.0, 0.95, 0.82)[j]
        for i, fr in enumerate(FINGER_FRAC[f] + (0.96,), start=1):
            out[f"{side}Hand{f}{i}"] = w0 + ax * fr * ts + wdir * wc
    d = 0.75 * ax + 0.66 * wdir
    d /= np.linalg.norm(d)
    base = w0 + ax * 0.18 * L + wdir * 0.4 * width
    for i, fr in enumerate((0.0, 0.38, 0.68, 1.0), start=1):
        out[f"{side}HandThumb{i}"] = base + d * fr * 0.5 * L
    for f in FINGERS:
        for i in (1, 2, 3):
            rolls[f"{side}Hand{f}{i}"] = nrm.tolist()
    out[side + "HandEnd"] = out[side + "HandMiddle1"]
    return out, rolls


def three_fingers(J, rolls, FI, found, real):
    """Keep thumb + 2 fingers. A hand modelled with 2 fingers besides the thumb keeps
    them as found; on a 4-finger hand the 2 fingers each take over a pair
    (index + middle, ring + pinky), so together they still cover the whole hand."""
    for side in ("Left", "Right"):
        k = lambda f, i: f"{side}Hand{f}{i}"
        if k("Index", 1) not in J:
            continue
        pair = len([f for f in real.get(side, []) if f != "Thumb"]) > 2 and k("Pinky", 1) in J
        if pair:
            for i in (1, 2, 3, 4):
                a = 0.5 * (np.asarray(J[k("Index", i)]) + np.asarray(J[k("Middle", i)]))
                b = 0.5 * (np.asarray(J[k("Ring", i)]) + np.asarray(J[k("Pinky", i)]))
                J[k("Index", i)], J[k("Middle", i)] = a, b
            FI.pop(side, None)  # surface paths belong to the old fingers
        for f in ("Ring", "Pinky"):
            for i in (1, 2, 3, 4):
                J.pop(k(f, i), None)
                rolls.pop(k(f, i), None)
        if side + "HandEnd" in J and k("Middle", 1) in J:
            J[side + "HandEnd"] = 0.5 * (np.asarray(J[k("Index", 1)]) + np.asarray(J[k("Middle", 1)]))
        if side in found:
            found[side] = [f for f in found[side] if f in ("Thumb", "Index", "Middle")]


def add_fingers(meshes, J, H, symmetric=True, count=5):
    G = mesh_graph(meshes, H)
    if "LeftHand" not in J:
        return G, {}, {}, {}
    rolls, FI, found, bends, real = {}, {}, {}, {}, {}
    for side in ("Left", "Right"):
        refine_wrist(G, J, side)
    if symmetric:
        # arms kept asymmetric (one hand on the hip): the hands are not mirror images, so
        # neither the wrists nor the fingers may be averaged or copied across
        cx = 0.5 * (J["LeftArm"][0] + J["RightArm"][0])
        mir = lambda p: np.array([2 * cx - p[0], p[1], p[2]])
        gap = max(float(np.linalg.norm(J["Left" + p] - mir(J["Right" + p])))
                  for p in ("Hand", "HandTip") if "Left" + p in J and "Right" + p in J)
        if gap > 0.08 * H:
            symmetric = False
            log(f"hands are not mirror images ({gap / H:.2f} H) -> each hand on its own")
    if symmetric:
        Lh, Rh = J["LeftHand"], J["RightHand"]
        dx = 0.5 * ((Lh[0] - cx) + (cx - Rh[0]))
        y, z = 0.5 * (Lh[1] + Rh[1]), 0.5 * (Lh[2] + Rh[2])
        J["LeftHand"], J["RightHand"] = np.array([cx + dx, y, z]), np.array([cx - dx, y, z])
    for side in ("Left", "Right"):
        res, info = detect_fingers(G, J, side, H)
        if res is None:
            log(f"{side} hand: no finger bones ({info})")
            continue
        fj, fr = res
        if len(info["names"]) < 5:  # fingers missed: try cutting the separate fingers apart
            th = fj.get(side + "HandThumb4") if "Thumb" in info["names"] else None
            sp = split_fingers(G, J, side, H, th)
            if sp is not None and len(sp[2]) > len(info["names"]):
                fj, fr = sp[0], sp[1]
                info = dict(info, names=sp[2])
                info.pop("paths", None)
        J.update(fj)
        rolls.update(fr)
        bends[side] = info["bend"]
        if "paths" in info:
            FI[side] = info  # surface paths: used to split the hand weights per finger
        found[side] = list(info["names"])
        real[side] = list(info["names"])
        log(f"{side} hand: {len(info['names'])} fingers {info['names']}")
        if len(found[side]) < 5:
            added = complete_fingers(J, rolls, side, found[side])
            if added:
                found[side] = [f for f in FINGERS if f in found[side] or f in added]
                FI.pop(side, None)  # surface paths exist only for the detected fingers
                log(f"{side} hand: added {added} from the spacing of the detected fingers")
    for side in ("Left", "Right"):
        if side in found or (symmetric and found):
            continue
        res = template_fingers(G, J, side, H)
        how = "fingers not modelled apart -> 5 fingers laid out over the hand"
        if res is None:
            res = generic_fingers(J, side, H)
            how = "no usable finger shape -> 5 fingers laid out from the hand bone"
        if res is not None:
            J.update(res[0])
            rolls.update(res[1])
            found[side] = list(FINGERS)
            log(f"{side} hand: {how}")
    if symmetric:
        cx = 0.5 * (J["LeftArm"][0] + J["RightArm"][0])
        if "Left" in found and "Right" in found and found["Left"] == found["Right"]:
            for k in [k for k in J if k.startswith("LeftHand") and k not in ("LeftHand", "LeftHandTip")]:
                k2 = "Right" + k[4:]
                L, R = J[k], J[k2]
                dx = 0.5 * ((L[0] - cx) + (cx - R[0]))
                y, z = 0.5 * (L[1] + R[1]), 0.5 * (L[2] + R[2])
                J[k] = np.array([cx + dx, y, z])
                J[k2] = np.array([cx - dx, y, z])
            # palm side must agree on both hands: trust the hand whose fingers are more
            # clearly curled (bend evidence), mirror its finger orientation to the other
            kL = "LeftHandMiddle1" if "LeftHandMiddle1" in rolls else next(k for k in rolls if k.startswith("Left"))
            kR = "Right" + kL[4:]
            mL = np.array(rolls[kL]) * np.array([-1, 1, 1])
            if kR in rolls and mL @ np.array(rolls[kR]) < 0:
                src = "Left" if bends.get("Left", 0) >= bends.get("Right", 0) else "Right"
                dst = "Right" if src == "Left" else "Left"
                for k, v in list(rolls.items()):
                    if k.startswith(src):
                        rolls[dst + k[len(src):]] = [-v[0], v[1], v[2]]
                log(f"finger orientation of the two hands disagreed -> using the {src} hand's")
        elif len(found) == 1:  # copy the detected hand to the other side
            src = next(iter(found))
            dst = "Right" if src == "Left" else "Left"
            mirror_fingers(J, rolls, src, dst, cx)
            log(f"{dst} hand: mirrored fingers from {src}")
    if count == 3:
        three_fingers(J, rolls, FI, found, real)
        log("3 fingers per hand: thumb, index, middle")
    return G, FI, rolls, {k: v for k, v in found.items()}


# ----------------------------------------------------------------------------
# Armature
# ----------------------------------------------------------------------------
def build_armature(J, H, rolls=None, table=None, name="AutoRig"):
    rolls = rolls or {}
    scene = bpy.context.scene
    data = bpy.data.armatures.new(name)
    arm = bpy.data.objects.new("Armature" if name == "AutoRig" else name, data)
    scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = data.edit_bones
    table = table or bone_table(J)
    for name, h, t, par, con in table:
        b = eb.new(name)
        head, tail = Vector(J[h]), Vector(J[t])
        mn = 0.001 * H if is_finger(name) else 0.005 * H
        if (tail - head).length < mn:
            tail = head + Vector((0, 0, 4 * mn))
        b.head, b.tail = head, tail
    for name, h, t, par, con in table:
        b = eb[name]
        if par:
            b.parent = eb[par]
            b.use_connect = con and (eb[par].tail - b.head).length < 1e-5 * H
    for b in eb:
        d = (b.tail - b.head).normalized()
        if b.name in rolls:  # fingers: local Z = palm normal, so +X rotation curls
            b.align_roll(Vector(rolls[b.name]))
            continue
        b.align_roll(Vector((0, 0, 1)) if abs(d.y) > 0.7 else Vector((0, -1, 0)))
    bpy.ops.object.mode_set(mode="OBJECT")
    data.display_type = "OCTAHEDRAL"
    arm.show_in_front = True
    return arm


# ----------------------------------------------------------------------------
# Skinning
# ----------------------------------------------------------------------------
def seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


THICK_K = float(os.environ.get("AUTORIG_THICK_K", "0.7"))


_VW_CACHE = {}


SMOOTH_REACH = float(os.environ.get("AUTORIG_SMOOTH_REACH", "0.02"))  # of the height; longer edges blend less


def voxel_weights(meshes, arm, vox, falloff=4.0, smooth_iter=3):
    solid, g, H = vox["solid"], vox["grid"], vox["H"]
    v = g.v
    names = [b.name for b in arm.data.bones]
    segs = [(np.array(b.head_local), np.array(b.tail_local)) for b in arm.data.bones]
    Vs = [mesh_verts(o) for o in meshes]
    V = np.concatenate(Vs)
    n, B = len(V), len(names)
    I = g.idx(V)
    ok = solid[I[:, 0], I[:, 1], I[:, 2]]
    if not ok.all():  # snap stray vertices to nearest solid voxel
        for vi in np.nonzero(~ok)[0]:
            p = I[vi]
            lo = np.maximum(p - 3, 0)
            hi = np.minimum(p + 4, np.array(solid.shape))
            loc = np.argwhere(solid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]) + lo
            if len(loc):
                I[vi] = loc[np.argmin(((loc - p) ** 2).sum(1))]
    solid_idx = None
    S = int(max(8, 0.5 * H / v))
    D = np.full((n, B), np.inf, np.float32)
    EU = np.zeros((n, B), np.float32)
    shp = np.array(solid.shape)
    ckey = (id(solid), n)
    if _VW_CACHE.get("key") != ckey:  # bone distances are reused while only some bones move
        _VW_CACHE.clear()
        _VW_CACHE["key"] = ckey
    for bi, (a, b) in enumerate(segs):
        if is_finger(names[bi]):  # fingers are split off the Hand later (finger_skin)
            EU[:, bi] = np.inf
            continue
        eu = seg_dist(V, a, b) / v
        EU[:, bi] = eu
        bkey = (names[bi], tuple(np.round(a, 7)), tuple(np.round(b, 7)))
        if bkey in _VW_CACHE:
            D[:, bi] = _VW_CACHE[bkey]
            continue
        m = int(np.linalg.norm(b - a) / (0.5 * v)) + 2
        pts = a + np.linspace(0, 1, m)[:, None] * (b - a)
        si = np.unique(g.idx(pts), axis=0)
        si = si[solid[si[:, 0], si[:, 1], si[:, 2]]]
        if len(si) == 0:
            if solid_idx is None:
                solid_idx = np.argwhere(solid)
            mid = g.idx(((a + b) / 2)[None])[0]
            si = solid_idx[np.argmin(((solid_idx - mid) ** 2).sum(1))][None]
        lo = np.maximum(si.min(0) - S - 1, 0)
        hi = np.minimum(si.max(0) + S + 2, shp)
        sub = solid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        seeds = np.zeros_like(sub)
        ls = si - lo
        seeds[ls[:, 0], ls[:, 1], ls[:, 2]] = True
        dist = geodesic(sub, seeds, max_steps=S)
        inside = np.all((I >= lo) & (I < hi), axis=1)
        li = I[inside] - lo
        gd = dist[li[:, 0], li[:, 1], li[:, 2]].astype(np.float32)
        col = np.full(n, np.inf, np.float32)
        good = gd >= 0
        tmp = np.full(len(gd), np.inf, np.float32)
        tmp[good] = np.maximum(gd[good], eu[inside][good])
        col[inside] = tmp
        # measure from the limb's surface rather than its axis, so thick parts
        # (a big head, the torso) keep their own vertices against thin neighbours
        mid = g.idx(((a + b) / 2)[None])[0]
        r_b = float(vox["dt"][tuple(mid)]) if solid[tuple(mid)] else 0.0
        D[:, bi] = np.maximum(col - THICK_K * r_b, 0.0)
        _VW_CACHE[bkey] = D[:, bi].copy()
    W = np.where(np.isfinite(D), (1.0 / (D + 1.0)) ** falloff, 0.0).astype(np.float32)
    empty = W.sum(1) <= 0
    if empty.any():
        log(f"{int(empty.sum())} vertices not reachable inside volume -> euclidean fallback")
        W[empty] = (1.0 / (EU[empty] + 1.0)) ** falloff
    W /= W.sum(1, keepdims=True)

    # split per mesh, smooth along mesh edges, prune to 4 influences
    out = []
    off = 0
    for o, Vm in zip(meshes, Vs):
        nm = len(Vm)
        Wm = W[off:off + nm].copy()
        off += nm
        ne = len(o.data.edges)
        if ne and smooth_iter:
            e = np.empty(ne * 2, np.int64)
            o.data.edges.foreach_get("vertices", e)
            e0, e1 = e[0::2], e[1::2]
            deg = np.bincount(e0, minlength=nm) + np.bincount(e1, minlength=nm)
            has = deg > 0
            # neighbours blend less the further they are: on a low-poly model one edge spans half the torso, and
            # blending across it put shoulder weight on the hips and thigh weight on the ankles
            near = np.minimum(1.0, (SMOOTH_REACH * H / np.maximum(np.linalg.norm(Vm[e0] - Vm[e1], axis=1), 1e-9)) ** 2)
            nsum = np.bincount(e0, weights=near, minlength=nm) + np.bincount(e1, weights=near, minlength=nm)
            keep = 1.0 - 0.5 * nsum[has] / deg[has]
            for _ in range(smooth_iter):
                Sm = np.zeros_like(Wm)
                for bi in range(B):
                    Sm[:, bi] = (np.bincount(e0, weights=near * Wm[e1, bi], minlength=nm)
                                 + np.bincount(e1, weights=near * Wm[e0, bi], minlength=nm))
                Wm[has] = keep[:, None] * Wm[has] + 0.5 * Sm[has] / deg[has, None]
        out.append(prune_weights(Wm))
    return names, out


def prune_weights(W, k=4, min_w=0.01):
    W = W.copy()
    if W.shape[1] > k:
        keep = np.argpartition(-W, k, axis=1)[:, :k]
        mask = np.zeros_like(W, bool)
        np.put_along_axis(mask, keep, True, axis=1)
        W[~mask] = 0
    W[W < min_w] = 0
    s = W.sum(1, keepdims=True)
    bad = s[:, 0] <= 0
    s[bad] = 1
    W /= s
    return W


def write_weights(meshes, arm, names, Ws):
    for o, W in zip(meshes, Ws):
        for nm in names:
            vg = o.vertex_groups.get(nm)
            if vg:
                o.vertex_groups.remove(vg)
        for bi, nm in enumerate(names):
            vg = o.vertex_groups.new(name=nm)
            col = W[:, bi]
            nz = np.nonzero(col > 0)[0]
            if len(nz) == 0:
                continue
            q = np.round(col[nz] * 2000).astype(np.int64)
            for val in np.unique(q):
                if val <= 0:
                    continue
                vg.add(nz[q == val].tolist(), float(val) / 2000.0, "REPLACE")
        if not any(m.type == "ARMATURE" for m in o.modifiers):
            mod = o.modifiers.new("Armature", "ARMATURE")
            mod.object = arm
        o.parent = arm
        o.matrix_parent_inverse = Matrix.Identity(4)


def read_weights(meshes, names):
    idx = {n: i for i, n in enumerate(names)}
    Ws = []
    for o in meshes:
        gmap = {g.index: idx.get(g.name) for g in o.vertex_groups}
        W = np.zeros((len(o.data.vertices), len(names)), np.float32)
        for v in o.data.vertices:
            for ge in v.groups:
                bi = gmap.get(ge.group)
                if bi is not None:
                    W[v.index, bi] = ge.weight
        Ws.append(W)
    return Ws


def heat_weights(meshes, arm):
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    names = [b.name for b in arm.data.bones]
    return names, read_weights(meshes, names)


def finger_skin(names, Ws, J, G, FI):
    """Split each hand vertex's Hand(+finger) weight among the Hand and finger bones.
    Vertices are first assigned to a finger by surface distance (multi-source Dijkstra
    from the finger centre paths), so touching fingers never share weights."""
    col = {n: i for i, n in enumerate(names)}
    U, rep = G["U"], G["rep"]
    W = np.concatenate(Ws).astype(np.float64)
    V = U[rep]
    for side in ("Left", "Right"):
        hand = col.get(side + "Hand")
        fnames = [f for f in FINGERS if f"{side}Hand{f}1" in col]
        if hand is None or not fnames:
            continue
        chains = [[col[f"{side}Hand{f}{i}"] for i in (1, 2, 3)] for f in fnames]
        fcols = [c for ch in chains for c in ch]
        allc = [hand] + fcols
        segs = {c: (np.array(J[names[c]]), np.array(J[names[c][:-1] + str(int(names[c][-1]) + 1)])) for c in fcols}
        segs[hand] = (np.array(J[side + "Hand"]), np.array(J[side + "HandEnd"]))
        w0 = np.array(J[side + "Hand"])
        tip = np.array(J[side + "HandTip"])
        L = float(np.linalg.norm(tip - w0))
        ax = (tip - w0) / max(L, 1e-9)
        node_lab = np.full(len(U), -1, np.int64)
        info = FI.get(side)
        if info is not None:
            ax = info["ax"]
            seeds, labs = list(info["seeds"]), [0] * len(info["seeds"])
            for li, f in enumerate(fnames, start=1):
                chain, fr = info["paths"][f]
                f1 = FINGER_FRAC[f][0]
                for node, q in zip(chain, fr):
                    if q >= f1 - 0.03:
                        seeds.append(node)
                        labs.append(li)
                    elif q < f1 - 0.12:
                        seeds.append(node)
                        labs.append(0)
            _, _, lab = dijkstra(info["csr"], seeds, labs)
            node_lab[info["ids"]] = lab
        else:  # mirrored hand: assign by nearest finger chain
            s_all = (U - w0) @ ax
            perp = np.linalg.norm(U - w0 - s_all[:, None] * ax, axis=1)
            ids = np.nonzero((s_all > -0.05 * L) & (s_all < 1.8 * L) & (perp < 1.0 * L))[0]
            D = [seg_dist(U[ids], *segs[hand])]
            for ch in chains:
                D.append(np.min([seg_dist(U[ids], *segs[c]) for c in ch], axis=0))
            node_lab[ids] = np.argmin(np.array(D), axis=0)
        vl = node_lab[rep]
        inside = (vl >= 0) & (((V - w0) @ ax) > 0)
        mass = W[:, allc].sum(1)
        out = ~inside
        W[out, hand] += W[out][:, fcols].sum(1)
        W[np.ix_(out, fcols)] = 0
        sc = 0.05 * L
        for li in range(len(fnames) + 1):
            r = np.nonzero(inside & (vl == li))[0]
            if len(r) == 0:
                continue
            cand = [hand] + ([ch[0] for ch in chains] if li == 0 else chains[li - 1])
            d = np.stack([seg_dist(V[r], *segs[c]) for c in cand], axis=1)
            w = (1.0 / (d / sc + 1.0)) ** 4
            w /= w.sum(1, keepdims=True)
            W[np.ix_(r, allc)] = 0
            W[np.ix_(r, cand)] = mass[r, None] * w
    out, off = [], 0
    for Wm in Ws:
        out.append(prune_weights(W[off:off + len(Wm)].astype(np.float32)))
        off += len(Wm)
    return out


CURLS = ((20, 35, 25), (50, 60, 40), (8, 12, 8))


def curl_stretch(V, E, W, names, bones):
    """Edges stretched or squashed (< 0.6x or > 1.6x) when the fingers curl: a relaxed hand, a fist, a slight bend."""
    col = {n: i for i, n in enumerate(names)}
    rel = W[:, [i for n, i in col.items() if is_finger(n)]].sum(1) > 0.01
    Er = E[rel[E[:, 0]] | rel[E[:, 1]]]
    if not len(Er):
        return 0
    L0 = np.linalg.norm(V[Er[:, 0]] - V[Er[:, 1]], axis=1)
    Ws = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
    bad = 0
    for curl in CURLS:
        R, T = np.repeat(np.eye(3)[None], len(names), 0), np.zeros((len(names), 3))
        for side in ("Left", "Right"):
            for f in FINGERS:
                Rb, tb = np.eye(3), np.zeros(3)
                for i, deg in zip((1, 2, 3), curl):
                    n = f"{side}Hand{f}{i}"
                    if n not in col or n not in bones:
                        break
                    j = np.array(bones[n].head_local)
                    Rl = np.array(Matrix.Rotation(math.radians(deg), 3, bones[n].matrix_local.to_3x3().col[0]))
                    tb = Rb @ (j - Rl @ j) + tb
                    Rb = Rb @ Rl
                    R[col[n]], T[col[n]] = Rb, tb
        P = _lbs(V, Ws, R, T)
        r = np.linalg.norm(P[Er[:, 0]] - P[Er[:, 1]], axis=1) / np.maximum(L0, 1e-9)
        bad += int(((r < 0.6) | (r > 1.6)).sum())
    return bad


def hand_seams(meshes, names, Ws, H, bones, rings=2, tries=(2, 4, 8)):
    """Fingers modelled as one piece (a mitten, a glove, a fist) are skin that joins two fingers, and where one finger's
    weight ends and the next one's begins the skin tears. Weights are blended there, and only there: fingers that are
    apart have no edge between them and keep their own."""
    hand = [i for i, n in enumerate(names) if is_finger(n) or n.endswith("Hand")]
    if not hand:
        return Ws
    # vertices at one place (a seam in the UV map, faces that do not share corners) count as one, or the seam opens
    V = np.concatenate([mesh_verts(o) for o in meshes])
    _, rep = np.unique(np.round(V / (1e-5 * H)).astype(np.int64), axis=0, return_inverse=True)
    rep = rep.ravel()
    E, off = [], 0
    for o in meshes:
        e = np.empty(len(o.data.edges) * 2, np.int64)
        o.data.edges.foreach_get("vertices", e)
        E.append(e.reshape(-1, 2) + off)
        off += len(o.data.vertices)
    E_all = np.concatenate(E)
    E = np.unique(np.sort(rep[E_all], axis=1), axis=0)
    E = E[E[:, 0] != E[:, 1]]
    if not len(E):
        return Ws
    e0, e1 = E[:, 0], E[:, 1]
    n = int(rep.max()) + 1
    W = np.concatenate(Ws).astype(np.float64)
    count = np.bincount(rep, minlength=n)[:, None]
    U = np.stack([np.bincount(rep, weights=W[:, b], minlength=n) for b in range(W.shape[1])], axis=1) / count
    in_hand = U[:, hand].sum(1) > 0.05
    torn = (in_hand[e0] | in_hand[e1]) & (np.abs(U[e0] - U[e1]).sum(1) > 1.0)
    if not torn.any():
        return Ws
    zone = np.zeros(n, bool)
    zone[e0[torn]] = zone[e1[torn]] = True
    for _ in range(rings):
        hit = zone[e0] | zone[e1]
        zone[e0[hit]] = zone[e1[hit]] = True
    deg = np.maximum(np.bincount(e0, minlength=n) + np.bincount(e1, minlength=n), 1)[zone, None]
    cols = np.nonzero(U[zone].any(0))[0]
    mine = zone[rep]
    raw = E_all[mine[E_all[:, 0]] | mine[E_all[:, 1]]]
    was = low = curl_stretch(V, raw, W, names, bones)
    best = None
    for k in range(1, max(tries) + 1):
        mean = np.stack([np.bincount(e0, weights=U[e1, b], minlength=n) + np.bincount(e1, weights=U[e0, b], minlength=n)
                         for b in cols], axis=1)[zone] / deg
        U[np.ix_(zone, cols)] = 0.5 * U[np.ix_(zone, cols)] + 0.5 * mean
        if k in tries:
            Wt, Uz = W.copy(), np.zeros_like(U)
            Uz[zone] = prune_weights(U[zone].astype(np.float32))
            Wt[mine] = Uz[rep[mine]]
            c = curl_stretch(V, raw, Wt, names, bones)
            if c < low:
                low, best = c, Wt
    log(f"skin between joined fingers: curling stretch {was} -> {low}" + ("" if best is not None else " (left as it was)"))
    if best is None:
        return Ws
    W = best
    out, off = [], 0
    for Wm in Ws:
        out.append(W[off:off + len(Wm)].astype(np.float32))
        off += len(Wm)
    return out


def weld_weights(meshes, Ws, H):
    """Vertices at the same position (split at UV seams / hard edges, or touching pieces)
    get the same weights, otherwise the mesh cracks open when it bends."""
    # only within one object: different objects that merely touch (a hand resting on a
    # knee) must keep their own weights
    V = np.concatenate([mesh_verts(o) for o in meshes])
    oid = np.concatenate([np.full(len(W), i) for i, W in enumerate(Ws)])
    key = np.column_stack([np.round(V / (1e-5 * H)).astype(np.int64), oid])
    _, rep = np.unique(key, axis=0, return_inverse=True)
    rep = rep.reshape(-1)
    if rep.max() + 1 == len(V):
        return Ws
    W = np.concatenate(Ws).astype(np.float64)
    S = np.zeros((rep.max() + 1, W.shape[1]))
    np.add.at(S, rep, W)
    W = S[rep]
    W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    out, off = [], 0
    for Wm in Ws:
        out.append(prune_weights(W[off:off + len(Wm)].astype(np.float32)))
        off += len(Wm)
    return out


def skin(meshes, arm, vox, method, falloff, J=None, G=None, FI=None, AM=(None, None), acc_side=None, write=True,
         elbows=True):
    if method == "voxel":
        names, Ws = voxel_weights(meshes, arm, vox, falloff)
    else:
        names, Ws = heat_weights(meshes, arm)
        missing = sum(int((W.sum(1) < 1e-4).sum()) for W in Ws)
        total = sum(len(W) for W in Ws)
        log(f"bone-heat: {missing}/{total} vertices got no weight")
        if method == "auto" or missing > 0:
            if missing:
                log("filling unweighted vertices with voxel weights")
                _, Wv = voxel_weights(meshes, arm, vox, falloff)
                for W, Vw in zip(Ws, Wv):
                    bad = W.sum(1) < 1e-4
                    W[bad] = Vw[bad]
        Ws = [prune_weights(W) for W in Ws]
    if AM[0] is not None and AM[1]:
        Ws = arm_mask_weights(names, Ws, AM[0], J, AM[1])
    if acc_side:
        Ws = accessory_weights(names, Ws, J, acc_side, vox["H"])
    if G is not None and any(is_finger(n) for n in names):
        Ws = finger_skin(names, Ws, J, G, FI or {})
        if not os.environ.get("AUTORIG_NO_HANDSEAM"):
            Ws = hand_seams(meshes, names, Ws, vox["H"], arm.data.bones)
    if not os.environ.get("AUTORIG_NO_BANDS"):
        Ws = joint_bands(meshes, arm, names, Ws)
    if elbows and SHOULDER_BANDS and not os.environ.get("AUTORIG_NO_SHOULDERBAND"):
        Ws = shoulder_bands(meshes, arm, names, Ws)
    if elbows and ELBOW_BANDS and not os.environ.get("AUTORIG_NO_ELBOWBAND"):
        Ws = elbow_bands(meshes, arm, names, Ws)
    if not os.environ.get("AUTORIG_NO_WELD"):
        Ws = weld_weights(meshes, Ws, vox["H"])
    if J is not None and not os.environ.get("AUTORIG_NO_HEADPURGE"):
        Ws = head_arm_purge(meshes, names, Ws, J)
    if write:
        write_weights(meshes, arm, names, Ws)
    return names, Ws


def arm_cost(meshes, names, Ws, bones):
    V = np.concatenate([mesh_verts(o) for o in meshes])
    E, off = [], 0
    for o in meshes:
        e = np.zeros(len(o.data.edges) * 2, np.int64)
        o.data.edges.foreach_get("vertices", e)
        E.append(e.reshape(-1, 2) + off)
        off += len(o.data.vertices)
    E = np.concatenate(E) if E else np.zeros((0, 2), np.int64)
    return arm_bend_stretch(V, E, np.concatenate(Ws).astype(np.float64), names, bones)


def drop_armature(arm):
    data = arm.data
    bpy.data.objects.remove(arm, do_unlink=True)
    bpy.data.armatures.remove(data)


def head_arm_purge(meshes, names, Ws, J):
    """Hair, ears and the sides of a helmet sit next to the shoulders and pick up a little
    upper-arm weight; any arm swing then tears them. Above the neck joint and well above
    the shoulder joints nothing but a raised arm itself rides on the arm bones."""
    if "Neck" not in J or "LeftArm" not in J or "RightArm" not in J:
        return Ws
    V = np.concatenate([mesh_verts(o) for o in meshes])
    W = np.concatenate(Ws).astype(np.float64)
    Hm = float(np.ptp(V[:, 2]))
    top = max(float(J["Neck"][2]), max(J["LeftArm"][2], J["RightArm"][2]) + 0.08 * Hm)
    zone = V[:, 2] > top
    armb = [i for i, n in enumerate(names) if n.startswith(("Left", "Right")) and
            n.split("Left")[-1].split("Right")[-1].startswith(("Arm", "ForeArm", "Hand"))]
    if not zone.any() or not armb:
        return Ws
    aw = W[np.ix_(zone, armb)].sum(1)
    # only stray traces: a raised hand, or hair that really hangs off the arm, keeps it
    sel = np.nonzero(zone)[0][aw < 0.35 * W[zone].sum(1)]
    if not len(sel):
        return Ws
    moved = int((W[np.ix_(sel, armb)].sum(1) > 1e-4).sum())
    # faded in over a short height: a hard cut leaves a seam that stretches when the neck bends
    keep = 1.0 - np.clip((V[sel, 2] - top) / (0.04 * Hm), 0.0, 1.0)
    W[np.ix_(sel, armb)] *= keep[:, None]
    W[sel] /= W[sel].sum(1, keepdims=True)
    if moved:
        log(f"head / neck: arm weights removed from {moved} vertices above the neck joint")
    out, off = [], 0
    for Wm in Ws:
        out.append(W[off:off + len(Wm)].astype(Wm.dtype))
        off += len(Wm)
    return out


# (parent, child, band half-width in limb radii): at these hinge joints the weight goes from
# the parent to the child bone across an even band centred on the joint, measured along the
# bisector of the two bones. Uneven blends (from distances on separate armour pieces, folds of
# clothing) crumple the mesh when the joint bends a lot (sitting, squatting).
JOINT_BANDS = [(s + p, s + c, k) for s in ("Left", "Right") for p, c, k in
               (("UpLeg", "Leg", 0.55), ("Leg", "Foot", 0.5))]




BAND_MIN = float(os.environ.get("AUTORIG_BAND_MIN", "0.18"))
ELBOW_MILD_TOL = float(os.environ.get("AUTORIG_ELBOW_MILD_TOL", "0.05"))
ELBOW_BANDS = tuple(float(x) for x in os.environ.get("AUTORIG_ELBOW_BANDS", "0.02,0.06,0.2").split(",") if x)


def _elbow_band(V, W, names, bones, side, b_frac):
    """Upper arm -> forearm across a band of +-b_frac x forearm length at the elbow, measured
    along the bisector of the two bones. None if the elbow can't be measured."""
    col = {n: i for i, n in enumerate(names)}
    pn, cn = side + "Arm", side + "ForeArm"
    if pn not in col or cn not in col or pn not in bones or cn not in bones:
        return None
    bp, bc = bones[pn], bones[cn]
    j = np.array(bc.head_local)
    up = np.array(bp.tail_local) - np.array(bp.head_local)
    uc = np.array(bc.tail_local) - j
    lp, lc = np.linalg.norm(up), np.linalg.norm(uc)
    if lp < 1e-6 or lc < 1e-6:
        return None
    up, uc = up / lp, uc / lc
    n = up + uc
    n = n / np.linalg.norm(n) if np.linalg.norm(n) > 1e-6 else uc
    ip, ic = col[pn], col[cn]
    pair = W[:, ip] + W[:, ic]
    s_ = (V - j) @ n
    lat = np.minimum(seg_dist(V, np.array(bp.head_local), j), seg_dist(V, j, np.array(bc.tail_local)))
    near = (pair > 0.5) & (np.abs(s_) < 0.25 * min(lp, lc))
    if near.sum() < 4:  # low-poly arms have only a ring or two at the elbow
        return None
    rad = float(np.median(lat[near]))
    b = b_frac * lc
    zone = (pair > 0.6 * W.sum(1)) & (lat < 2.5 * rad + b) & (s_ > -0.9 * lp) & (s_ < 0.9 * lc)
    t = np.clip((s_[zone] + b) / (2 * b), 0, 1)
    wc = t * t * (3 - 2 * t)
    tot = pair[zone]
    Wt = W.copy()
    Wt[zone, ic] = tot * wc
    Wt[zone, ip] = tot * (1 - wc)
    return Wt


def elbow_bands(meshes, arm, names, Ws):
    """Each elbow gets the blend from upper arm to forearm that bends best: the one from the
    distance weights (wide, smooth on clean meshes) or an even band of one of a few widths (a
    narrow one folds a sleeve or armour plate at the joint instead of crumpling the whole
    forearm), judged by the stretched edges of the arms swung down / up and bent at the elbow"""
    bones = arm.data.bones
    V = np.concatenate([mesh_verts(o) for o in meshes])
    W = np.concatenate(Ws).astype(np.float64)
    E, off = [], 0
    for o in meshes:
        e = np.zeros(len(o.data.edges) * 2, np.int64)
        o.data.edges.foreach_get("vertices", e)
        E.append(e.reshape(-1, 2) + off)
        off += len(o.data.vertices)
    E = np.concatenate(E) if E else np.zeros((0, 2), np.int64)
    cost0 = cost = arm_bend_stretch(V, E, W, names, bones)
    mild0 = mild = arm_mild_stretch(V, E, W, names, bones)
    msg = []
    for side in ("Left", "Right"):
        best = None
        for b in ELBOW_BANDS:
            Wt = _elbow_band(V, W, names, bones, side, b)
            if Wt is None:
                break
            c = arm_bend_stretch(V, E, Wt, names, bones)
            m = arm_mild_stretch(V, E, Wt, names, bones)
            if os.environ.get("AUTORIG_DEBUG"):
                log(f"   elbow band {side} {b}: {cost} -> {c}, mild {mild} -> {m}")
            # a mild bend (walking, the validation pose) must not get clearly worse for it
            if c < 0.99 * cost and m <= mild0 + max(2, ELBOW_MILD_TOL * mild0):
                best, cost, mild, Wb = b, c, m, Wt
        if best is not None:
            W = Wb
            msg.append(f"{side} {best:.2f}")
    if msg:
        log(f"elbow band ({', '.join(msg)} of the forearm): bent-arm stretch {cost0} -> {cost}, mild {mild0} -> {mild}")
    out, off = [], 0
    for Wm in Ws:
        out.append(prune_weights(W[off:off + len(Wm)].astype(np.float32)))
        off += len(Wm)
    return out


SHOULDER_BANDS = tuple(float(x) for x in os.environ.get("AUTORIG_SHOULDER_BANDS", "0.2,0.28,0.36").split(",") if x)
SHOULDER_BAND_TOL = float(os.environ.get("AUTORIG_SHOULDER_BAND_TOL", "1.0"))


def _shoulder_band(V, W, names, bones, side, b_frac):
    """Torso -> arm across a band of +-b_frac x upper arm length centred on the shoulder joint. The distance weights
    change over well outside the joint, because the shoulder bone ends there too: a lowered arm then leaves the
    deltoid behind and folds a deep crease under it. None if the shoulder can't be measured."""
    col = {n: i for i, n in enumerate(names)}
    a, f, c = side + "Arm", side + "ForeArm", side + "Shoulder"
    if not all(k in col and k in bones for k in (a, f, c)):
        return None
    j, e = np.array(bones[a].head_local), np.array(bones[f].head_local)
    up = e - j
    lp = np.linalg.norm(up)
    if lp < 1e-6:
        return None
    up = up / lp
    out = np.array([1.0 if side == "Left" else -1.0, 0.0, 0.0])
    if up @ out < 0.5:  # hanging arms lie against the ribs: a band across the joint would take them along
        return None
    n = up + out
    n /= np.linalg.norm(n)
    armc = [i for m, i in col.items() if m.startswith(side) and m[len(side):].startswith(("Arm", "ForeArm", "Hand"))]
    tot = np.maximum(W.sum(1), 1e-9)
    old = W[:, armc].sum(1) / tot
    s_ = (V - j) @ n
    lat = np.linalg.norm((V - j) - np.outer((V - j) @ up, up), axis=1)
    ring = (old > 0.6) & (s_ > 0.15 * lp) & (s_ < 0.6 * lp)
    if ring.sum() < 6:
        return None
    rad = float(np.percentile(lat[ring], 75))
    b = b_frac * lp
    t = np.clip((s_ + b) / (2 * b), 0, 1)
    want = t * t * (3 - 2 * t)
    fade = np.clip((2.6 * rad - lat) / (0.9 * rad), 0, 1)
    # beyond the joint only what already hangs on the arm a little: not the ribs or a collar next to it
    fade = fade * np.where(s_ > 0, np.clip((old - 0.03) / 0.07, 0, 1), 1.0) * (np.abs(s_) < 1.5 * b)
    new = old + fade * (want - old)
    # the half of the torso that stays is shared out as before; what was all arm gives to the shoulder bone
    Wt = W.copy()
    grow = np.where(old > 1e-4, new / np.maximum(old, 1e-4), 0.0)
    Wt[:, armc] *= grow[:, None]
    fresh = old <= 1e-4
    Wt[fresh, col[a]] = (new * tot)[fresh]
    rest = [i for i in range(W.shape[1]) if i not in armc]
    left = 1.0 - old
    shrink = np.where(left > 1e-4, (1.0 - new) / np.maximum(left, 1e-4), 0.0)
    Wt[:, rest] *= shrink[:, None]
    full = left <= 1e-4
    Wt[full, col[c]] += ((1.0 - new) * tot)[full]
    return Wt


def shoulder_bands(meshes, arm, names, Ws):
    """Moves the change from torso to arm onto the shoulder joint, unless that tears more edges than the distance
    weights do when the arms swing down / up."""
    bones = arm.data.bones
    V = np.concatenate([mesh_verts(o) for o in meshes])
    W = np.concatenate(Ws).astype(np.float64)
    E, off = [], 0
    for o in meshes:
        e = np.zeros(len(o.data.edges) * 2, np.int64)
        o.data.edges.foreach_get("vertices", e)
        E.append(e.reshape(-1, 2) + off)
        off += len(o.data.vertices)
    E = np.concatenate(E) if E else np.zeros((0, 2), np.int64)
    cost0 = cost = arm_bend_stretch(V, E, W, names, bones)
    mild0 = mild = arm_mild_stretch(V, E, W, names, bones)
    msg = []
    for side in ("Left", "Right"):
        best = None
        for b in SHOULDER_BANDS:
            Wt = _shoulder_band(V, W, names, bones, side, b)
            if Wt is None:
                break
            c, m = arm_bend_stretch(V, E, Wt, names, bones), arm_mild_stretch(V, E, Wt, names, bones)
            if os.environ.get("AUTORIG_DEBUG"):
                log(f"   shoulder band {side} {b}: {cost} -> {c}, mild {mild} -> {m}")
            if c <= SHOULDER_BAND_TOL * cost and m <= mild0 + max(2, 0.05 * mild0) and (best is None or c < best[1]):
                best = (b, c, m, Wt)
        if best is not None:
            cost, mild, W = best[1:]
            msg.append(f"{side} {best[0]:.2f}")
    if not msg:
        return Ws
    log(f"shoulder band ({', '.join(msg)} of the upper arm): bent-arm stretch {cost0} -> {cost}, mild {mild0} -> {mild}")
    out, off = [], 0
    for Wm in Ws:
        out.append(prune_weights(W[off:off + len(Wm)].astype(np.float32)))
        off += len(Wm)
    return out


LIMB_PART_PURITY = float(os.environ.get("AUTORIG_LIMB_PURITY", "0.75"))


def limb_chain(n):
    side = "Left" if n.startswith("Left") else "Right" if n.startswith("Right") else ""
    r = n[len(side):]
    if not side:
        return None
    if r in ("UpLeg", "Leg", "Foot", "ToeBase"):
        return side + "Leg"
    if r.startswith(("Shoulder", "Arm", "ForeArm", "Hand")):
        return side + "Arm"
    return None


def purge_far_bones(W, names, arm, comp, V):
    """Loose parts that belong to one leg (armour plates, boots, trouser legs) keep weights only
    from each vertex's main bone and the bones joined to it (parent, children). Stray weights from
    the spine, hips or the other leg on a thigh plate pull it back when the leg bends a lot, and
    the part crumples. Parts that span body and limbs (one-piece skin) keep their blends."""
    col = {n: i for i, n in enumerate(names)}
    bones = arm.data.bones
    top = np.argmax(W, 1)
    chain = np.array([limb_chain(n) or "" for n in names])[top]
    limb_part = np.zeros(len(W), bool)
    for c in np.unique(comp):
        idx = np.nonzero(comp == c)[0]
        vals, cnt = np.unique(chain[idx], return_counts=True)
        k = np.argmax(cnt)
        if vals[k] and cnt[k] >= LIMB_PART_PURITY * len(idx):
            limb_part[idx] = True
    n_bad = 0
    for n, i in col.items():
        b = bones.get(n)
        side = n[:4] if n.startswith("Left") else n[:5] if n.startswith("Right") else ""
        if b is None or not side or not (limb_chain(n) or "").endswith("Leg"):
            continue
        rows = np.nonzero(top == i)[0]
        if not len(rows):
            continue
        # on one-piece skin, fade stray weights out from 25% to 55% down the bone, so the
        # crotch / armpit keep their blend and the rest of the limb is clean
        h, t = np.array(b.head_local), np.array(b.tail_local)
        ax = t - h
        u = ((V[rows] - h) @ ax) / max(ax @ ax, 1e-12)
        root_bone = n[len(side):] in ("Shoulder", "Arm", "UpLeg")
        keep = np.where(limb_part[rows] | (not root_bone), 0.0, np.clip((0.55 - u) / 0.3, 0, 1))
        # keep the whole arm / leg chain (fingers, twist bones) and what the chain hangs from
        ch = limb_chain(n)
        ok = {j for m_, j in col.items() if limb_chain(m_) == ch}
        r = b
        while r.parent is not None and limb_chain(r.parent.name) == ch:
            r = r.parent
        if r.parent is not None and r.parent.name in col:
            ok.add(col[r.parent.name])
        drop = np.ones(W.shape[1], bool)
        drop[list(ok)] = False
        sub = W[rows]
        n_bad += int(((sub[:, drop] > 0).any(1) & (keep < 1)).sum())
        sub[:, drop] *= keep[:, None]
        sub /= np.maximum(sub.sum(1, keepdims=True), 1e-9)
        W[rows] = sub
    return n_bad


def _rot_x(deg):
    a = math.radians(deg)
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])


def _lbs(V, Ws, R, T):
    """linear blend skinning: sum over bones of w * (R v + t); only the bones that move"""
    P = V.copy()
    for b in np.nonzero((np.abs(R - np.eye(3)).reshape(len(R), -1).max(1) > 1e-12) | (np.abs(T).max(1) > 1e-12))[0]:
        w = Ws[:, b]
        m = w > 0
        if m.any():
            P[m] += w[m, None] * (V[m] @ (R[b] - np.eye(3)).T + T[b])
    return P


def leg_bend_stretch(V, E, W, names, bones, poses):
    """Edges stretched or squashed (< 0.6x or > 1.6x) when the legs bend: linear blend skinning
    in numpy for the given (thigh, knee, ankle) angles about world X (the model faces -Y); a pose of
    two such triples bends the left and the right leg differently."""
    col = {n: i for i, n in enumerate(names)}
    legs = [j for n, j in col.items() if (limb_chain(n) or "").endswith("Leg")]
    rel = (W[:, legs].sum(1) > 0.01) if legs else np.zeros(len(V), bool)
    Er = E[rel[E[:, 0]] | rel[E[:, 1]]]
    if not len(Er):
        return 0
    L0 = np.linalg.norm(V[Er[:, 0]] - V[Er[:, 1]], axis=1)
    bad = 0
    for pose in poses:
        R = np.repeat(np.eye(3)[None], len(names), 0)
        T = np.zeros((len(names), 3))
        for side in ("Left", "Right"):
            a_thigh, a_knee, a_ankle = pose[side == "Right"] if isinstance(pose[0], tuple) else pose
            up, lg = side + "UpLeg", side + "Leg"
            if up not in col or lg not in col or up not in bones or lg not in bones:
                continue
            h1, h2 = np.array(bones[up].head_local), np.array(bones[lg].head_local)
            R1 = _rot_x(a_thigh)
            t1 = h1 - R1 @ h1
            R2 = R1 @ _rot_x(a_knee)
            t2 = R1 @ (h2 - _rot_x(a_knee) @ h2) + t1
            ft = side + "Foot"
            R3, t3 = R2, t2
            if ft in bones:
                h3 = np.array(bones[ft].head_local)
                Ra = _rot_x(a_ankle)
                R3 = R2 @ Ra
                t3 = R2 @ (h3 - Ra @ h3) + t2
            for n, (Rb, tb) in ((up, (R1, t1)), (lg, (R2, t2)), (ft, (R3, t3)), (side + "ToeBase", (R3, t3))):
                if n in col:
                    R[col[n]], T[col[n]] = Rb, tb
        Ws = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
        P = _lbs(V, Ws, R, T)
        r = np.linalg.norm(P[Er[:, 0]] - P[Er[:, 1]], axis=1) / np.maximum(L0, 1e-9)
        bad += int(((r < 0.6) | (r > 1.6)).sum())
    return bad


def _rot_between(a, b):
    """smallest rotation turning direction a onto direction b"""
    a = a / max(np.linalg.norm(a), 1e-12)
    b = b / max(np.linalg.norm(b), 1e-12)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:
        p = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


# arm test poses as (upper arm, forearm) world directions for the left arm (x mirrored for the
# right), model facing -Y: arms hanging at the sides, raised overhead, elbow bent forward 90+ deg
ARM_POSES = (((0.34, -0.05, -0.94), (0.3, -0.1, -0.95)),
             ((0.3, -0.05, 0.95), (0.25, -0.05, 0.97)),
             ((0.15, -0.05, -0.99), (0.1, -0.87, 0.5)))


def arm_bend_stretch(V, E, W, names, bones, poses=ARM_POSES, chain=("Arm", "ForeArm", "Hand")):
    """Edges stretched or squashed (< 0.6x or > 1.6x) when the arms swing and the elbows bend
    (linear blend skinning in numpy, like leg_bend_stretch); with chain=("UpLeg", "Leg", "Foot")
    the same for the legs"""
    col = {n: i for i, n in enumerate(names)}
    c0, c1, c2 = chain
    lower = (c1, c2, "ToeBase", "ToeEnd") if c0 == "UpLeg" else (c1, c2)
    limb = [j for n, j in col.items() if n.startswith(("Left", "Right")) and
            n.split("Left")[-1].split("Right")[-1].startswith((c0,) + lower)]
    rel = (W[:, limb].sum(1) > 0.01) if limb else np.zeros(len(V), bool)
    Er = E[rel[E[:, 0]] | rel[E[:, 1]]]
    if not len(Er):
        return 0
    L0 = np.linalg.norm(V[Er[:, 0]] - V[Er[:, 1]], axis=1)
    Ws = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
    bad = 0
    for tu, tf in poses:
        R = np.repeat(np.eye(3)[None], len(names), 0)
        T = np.zeros((len(names), 3))
        for side, sx in (("Left", 1.0), ("Right", -1.0)):
            a, f, h = side + c0, side + c1, side + c2
            if not all(k in bones and k in col for k in (a, f, h)):
                continue
            s0, e0, w0 = (np.array(bones[k].head_local) for k in (a, f, h))
            R1 = _rot_between(e0 - s0, np.array([sx * tu[0], tu[1], tu[2]]))
            t1 = s0 - R1 @ s0
            e1 = R1 @ e0 + t1
            R2 = _rot_between(R1 @ (w0 - e0), np.array([sx * tf[0], tf[1], tf[2]])) @ R1
            t2 = e1 - R2 @ e0
            for n, j in col.items():
                if n == a:
                    R[j], T[j] = R1, t1
                elif n.startswith(side) and n[len(side):].startswith(lower) and not n[len(side):].startswith(c0):
                    R[j], T[j] = R2, t2
        P = _lbs(V, Ws, R, T)
        r = np.linalg.norm(P[Er[:, 0]] - P[Er[:, 1]], axis=1) / np.maximum(L0, 1e-9)
        bad += int(((r < 0.6) | (r > 1.6)).sum())
    return bad


def _rot_axis(ax, deg):
    a = math.radians(deg)
    c, s_ = math.cos(a), math.sin(a)
    i = "XYZ".index(ax)
    R = np.eye(3)
    j, k = [x for x in range(3) if x != i]
    R[j, j], R[j, k], R[k, j], R[k, k] = c, -s_, s_, c
    if i == 1:  # right-handed rotation about Y
        R[j, k], R[k, j] = s_, -s_
    return R


def arm_mild_stretch(V, E, W, names, bones):
    """Stretched edges in the validation pose's arms (upper arm swung in the frontal plane,
    elbow bent 45-60 deg forward): what a narrow elbow band may spoil"""
    col = {n: i for i, n in enumerate(names)}
    armc = [j for n, j in col.items() if n.startswith(("Left", "Right")) and
            n.split("Left")[-1].split("Right")[-1].startswith(("Arm", "ForeArm", "Hand"))]
    rel = (W[:, armc].sum(1) > 0.01) if armc else np.zeros(len(V), bool)
    Er = E[rel[E[:, 0]] | rel[E[:, 1]]]
    if not len(Er):
        return 0
    L0 = np.linalg.norm(V[Er[:, 0]] - V[Er[:, 1]], axis=1)
    Ws = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
    R = np.repeat(np.eye(3)[None], len(names), 0)
    T = np.zeros((len(names), 3))
    for side in ("Left", "Right"):
        a, f = side + "Arm", side + "ForeArm"
        if a not in POSE_A or f not in POSE_A or not all(k in bones and k in col for k in (a, f)):
            continue
        s0, e0 = np.array(bones[a].head_local), np.array(bones[f].head_local)
        R1 = _rot_axis(POSE_A[a][0], POSE_A[a][1])
        t1 = s0 - R1 @ s0
        R2 = R1 @ _rot_axis(POSE_A[f][0], POSE_A[f][1])
        t2 = R1 @ (e0 - _rot_axis(POSE_A[f][0], POSE_A[f][1]) @ e0) + t1
        for n, j in col.items():
            if n == a:
                R[j], T[j] = R1, t1
            elif n.startswith(side) and n[len(side):].startswith(("ForeArm", "Hand")):
                R[j], T[j] = R2, t2
    P = _lbs(V, Ws, R, T)
    r = np.linalg.norm(P[Er[:, 0]] - P[Er[:, 1]], axis=1) / np.maximum(L0, 1e-9)
    return int(((r < 0.6) | (r > 1.6)).sum())


# sitting with the thighs level and the shins hanging, and a squat (model facing -Y)
LEG_AIM_POSES = (((0.1, -1.0, 0.0), (0.05, 0.0, -1.0)),
                 ((0.35, -0.9, 0.25), (0.15, 0.55, -0.82)))


def leg_aim_stretch(V, E, W, names, bones):
    return arm_bend_stretch(V, E, W, names, bones, LEG_AIM_POSES, ("UpLeg", "Leg", "Foot"))


# sitting (as in the Sit Down clip, both ways round), the validation's mild step,
# and a deep squat with the foot flat on the floor (Squat clip)
BEND_POSES = ((92, -73, 19), (-92, 73, -19), (-35, 50, 0), (-74, 110, -34))
MILD_POSE = ((-35, 50, 0), (35, -50, 0))
# one leg forward, the other back: shows weight of one leg on the other, which no pose with both legs alike can
STRIDE_POSES = (((-35, 50, 0), (15, 20, 0)), ((15, 20, 0), (-35, 50, 0)))


# centre below the hip joint and half width of the change from pelvis to thigh, in thigh radii; the best one is taken
HIP_BANDS = ((0.5, 0.8), (0.3, 1.1), (0.1, 1.3))


def hip_bands(V, W, names, bones, band=HIP_BANDS[0]):
    """Pelvis -> thigh: the thigh takes over across an even band a little below the hip joint
    (measured along the thigh), and gives up the weight it got above the joint (waist,
    buttock). Distance-based weights let the thigh reach up into the pelvis, which tears
    the groin and the buttock when the leg is raised (sitting, squatting)."""
    col = {n: i for i, n in enumerate(names)}
    if "Hips" not in col or "Hips" not in bones:
        return None
    ih = col["Hips"]
    isp = col.get("Spine")
    cx = float(bones["Hips"].head_local[0])
    W = W.copy()
    changed = False
    for side in ("Left", "Right"):
        un = side + "UpLeg"
        if un not in col or un not in bones:
            continue
        b = bones[un]
        hj, tl = np.array(b.head_local), np.array(b.tail_local)
        L = float(np.linalg.norm(tl - hj))
        if L < 1e-6:
            continue
        u = (tl - hj) / L
        iu = col[un]
        d = V - hj
        s = d @ u
        lat = np.linalg.norm(d - np.outer(s, u), axis=1)
        thigh = (W[:, iu] > 0.7) & (s > 0.3 * L) & (s < 0.6 * L)
        if thigh.sum() < 10:
            continue
        r = float(np.median(lat[thigh]))
        sgn = 1.0 if hj[0] >= cx else -1.0
        par = W[:, ih] + (W[:, isp] if isp is not None else 0.0)
        tot = par + W[:, iu]
        zone = ((tot > 0.6 * W.sum(1)) & ((V[:, 0] - cx) * sgn > -0.02 * L) & (s > -3.0 * r) & (s < 0.9 * L)
                & (lat < 3.0 * r))
        if not zone.any():
            continue
        c, bw = band[0] * r, band[1] * r
        t = np.clip((s[zone] - c + bw) / (2 * bw), 0, 1)
        wc = t * t * (3 - 2 * t)
        tz, pz = tot[zone], par[zone]
        fh = np.where(pz > 1e-9, W[zone, ih] / np.maximum(pz, 1e-9), 1.0)
        W[zone, iu] = tz * wc
        W[zone, ih] = tz * (1 - wc) * fh
        if isp is not None:
            W[zone, isp] = tz * (1 - wc) * (1 - fh)
        changed = True
    return W if changed else None


SPINE_CHAIN = ("Hips", "Spine", "Spine1", "Spine2")


def part_legs(V, W, names, bones, width):
    """Takes the weight of one leg off the other. Where thighs or knees touch, distance through the body leads from one
    leg into the other, and a few percent of a leg that strides away tear the skin. `width` is the half width of the
    strip between the legs, as a share of the body height, across which one leg hands over to the other."""
    col = {n: i for i, n in enumerate(names)}
    side = {}
    for s in ("Left", "Right"):
        side[s] = [i for n, i in col.items() if limb_chain(n) == s + "Leg"]
    if not side["Left"] or not side["Right"]:
        return None
    # which leg a vertex belongs to: the one whose bones are nearer, whatever the stance
    away = {}
    for s in side:
        parts = [bones[names[i]] for i in side[s] if names[i] in bones]
        away[s] = np.min([seg_dist(V, np.array(b.head_local), np.array(b.tail_local)) for b in parts], axis=0)
    H = float(np.ptp(V[:, 2]))
    x = 0.5 * (away["Right"] - away["Left"])
    t = np.clip((x / max(width * H, 1e-9) + 1) / 2, 0, 1)
    left = t * t * (3 - 2 * t)
    both = W[:, side["Left"]].sum(1), W[:, side["Right"]].sum(1)
    Wt = W.copy()
    mixed = np.minimum(*both) > 1e-6
    for own, other, keep in (("Left", "Right", left), ("Right", "Left", 1 - left)):
        mine, theirs = (both[0], both[1]) if own == "Left" else (both[1], both[0])
        # on its own side a leg takes over what the other one had, in the proportions it has there itself
        gain = np.where(mixed & (keep > 0.5), theirs * (2 * keep - 1), 0.0)
        Wt[:, side[own]] *= (1 + gain / np.maximum(mine, 1e-9))[:, None]
        Wt[:, side[other]] *= np.where(mixed & (keep > 0.5), 2 - 2 * keep, 1.0)[:, None]
    return Wt


def spine_bands(V, W, names, bones):
    """Shares the torso's weight out again among pelvis and spine so that each takes over from the one below at its own
    joint. Distance weights change over halfway along the bones, which lets the lowest spine bone reach down over the
    hips. How much of a vertex belongs to the torso at all (and not to an arm, a leg or the neck) stays as it is."""
    col = {n: i for i, n in enumerate(names)}
    if not all(n in col and n in bones for n in SPINE_CHAIN):
        return None
    ends = [np.array(bones[n].head_local) for n in SPINE_CHAIN] + [np.array(bones["Spine2"].tail_local)]
    axis = ends[-1] - ends[0]
    if np.linalg.norm(axis) < 1e-6 or axis[2] < 0.8 * np.linalg.norm(axis):  # sitting, crawling: up is not along the spine
        return None
    axis = axis / np.linalg.norm(axis)
    at = [float((e - ends[0]) @ axis) for e in ends]
    if min(b - a for a, b in zip(at, at[1:])) <= 1e-6:
        return None
    s = (V - ends[0]) @ axis
    rise = []
    for i in (1, 2, 3):
        half = 0.7 * min(at[i] - at[i - 1], at[i + 1] - at[i])
        t = np.clip((s - at[i] + half) / (2 * half), 0, 1)
        rise.append(t * t * (3 - 2 * t))
    share = (1 - rise[0], rise[0] * (1 - rise[1]), rise[0] * rise[1] * (1 - rise[2]), rise[0] * rise[1] * rise[2])
    idx = [col[n] for n in SPINE_CHAIN]
    total = W[:, idx].sum(1)
    Wt = W.copy()
    for i, w in zip(idx, share):
        Wt[:, i] = total * w
    return Wt


def torso_stretch(V, E, W, names, bones, poses=(("X", 14), ("X", -9), ("Y", 10), ("Z", 14))):
    """Edges stretched or squashed (< 0.6x or > 1.6x) when the spine bends forward, back, sideways and twists; the
    angle is that of each of the three spine joints."""
    col = {n: i for i, n in enumerate(names)}
    rel = W[:, [col[n] for n in SPINE_CHAIN]].sum(1) > 0.01
    Er = E[rel[E[:, 0]] | rel[E[:, 1]]]
    if not len(Er):
        return 0
    L0 = np.linalg.norm(V[Er[:, 0]] - V[Er[:, 1]], axis=1)
    Ws = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
    below = {n for n in names if n == "Hips" or (limb_chain(n) or "").endswith("Leg") or n.startswith("Animal")}
    bad = 0
    for ax, deg in poses:
        R = np.repeat(np.eye(3)[None], len(names), 0)
        T = np.zeros((len(names), 3))
        Rb, tb = np.eye(3), np.zeros(3)
        for n in SPINE_CHAIN[1:]:
            j = np.array(bones[n].head_local)
            Rl = _rot_axis(ax, deg)
            tb = Rb @ (j - Rl @ j) + tb
            Rb = Rb @ Rl
            R[col[n]], T[col[n]] = Rb, tb
        for n, i in col.items():
            if n not in below and n not in SPINE_CHAIN:
                R[i], T[i] = Rb, tb
        P = _lbs(V, Ws, R, T)
        r = np.linalg.norm(P[Er[:, 0]] - P[Er[:, 1]], axis=1) / np.maximum(L0, 1e-9)
        bad += int(((r < 0.6) | (r > 1.6)).sum())
    return bad


def joint_bands(meshes, arm, names, Ws):
    col = {n: i for i, n in enumerate(names)}
    bones = arm.data.bones
    V = np.concatenate([mesh_verts(o) for o in meshes])
    W = np.concatenate(Ws).copy()
    E, off = [], 0
    for o in meshes:
        e = np.zeros(len(o.data.edges) * 2, np.int64)
        o.data.edges.foreach_get("vertices", e)
        E.append(e.reshape(-1, 2) + off)
        off += len(o.data.vertices)
    E = np.concatenate(E) if E else np.zeros((0, 2), np.int64)
    cost = leg_bend_stretch(V, E, W, names, bones, BEND_POSES)
    cost0 = cost
    kept = []
    # every change is tried, and kept only if the bent legs stretch fewer edges than before
    if not os.environ.get("AUTORIG_NO_PURGE"):
        Wt = W.copy()
        n_purged = purge_far_bones(Wt, names, arm, components(len(V), E), V)
        c = leg_bend_stretch(V, E, Wt, names, bones, BEND_POSES)
        if n_purged and c < cost:
            W, cost = Wt, c
            kept.append(f"stray weights ({n_purged} vertices)")
    if not os.environ.get("AUTORIG_NO_HIPBAND"):
        m0 = leg_bend_stretch(V, E, W, names, bones, MILD_POSE)
        best = None
        for band in HIP_BANDS:
            Wt = hip_bands(V, W, names, bones, band)
            if Wt is None:
                break
            c = leg_bend_stretch(V, E, Wt, names, bones, BEND_POSES)
            m1 = leg_bend_stretch(V, E, Wt, names, bones, MILD_POSE)
            log(f"hip band {band}: bent-leg stretch {cost} -> {c}, mild step {m0} -> {m1}")
            # deep bends gain far more than a mild step may lose
            if c + m1 < (cost + m0 if best is None else best[0]):
                best = (c + m1, c, Wt)
        if best is not None:
            cost, W = best[1:]
            kept.append("hips")
    if not os.environ.get("AUTORIG_NO_SPINEBAND"):
        Wt = spine_bands(V, W, names, bones)
        if Wt is not None:
            t0, t1 = torso_stretch(V, E, W, names, bones), torso_stretch(V, E, Wt, names, bones)
            c = leg_bend_stretch(V, E, Wt, names, bones, BEND_POSES)
            log(f"spine bands: bent-torso stretch {t0} -> {t1}, bent-leg stretch {cost} -> {c}")
            if t1 + c < t0 + cost:
                W, cost = Wt, c
                kept.append("spine")
    if not os.environ.get("AUTORIG_NO_LEGPART"):
        s0 = s1 = leg_bend_stretch(V, E, W, names, bones, STRIDE_POSES)
        for width in (0.01, 0.025):
            Wt = part_legs(V, W, names, bones, width)
            if Wt is None:
                break
            st, c = leg_bend_stretch(V, E, Wt, names, bones, STRIDE_POSES), leg_bend_stretch(V, E, Wt, names, bones, BEND_POSES)
            if os.environ.get("AUTORIG_DEBUG"):
                log(f"   legs apart {width}: striding {s0} -> {st}, bent legs {cost} -> {c}")
            if st < s1 and c <= 1.02 * cost + 5:
                s1, best = st, (c, Wt)
        if s1 < s0:
            cost, W = best
            kept.append("legs apart")
            log(f"weight of one leg on the other removed: striding stretch {s0} -> {s1}")
    for pn, cn, k in JOINT_BANDS:
        if pn not in col or cn not in col or pn not in bones or cn not in bones:
            continue
        bp, bc = bones[pn], bones[cn]
        j = np.array(bc.head_local)
        up = np.array(bp.tail_local - bp.head_local)
        uc = np.array(bc.tail_local - bc.head_local)
        lp, lc = np.linalg.norm(up), np.linalg.norm(uc)
        if lp < 1e-6 or lc < 1e-6:
            continue
        up, uc = up / lp, uc / lc
        n = up + uc
        n = n / np.linalg.norm(n) if np.linalg.norm(n) > 1e-6 else uc
        ip, ic = col[pn], col[cn]
        pair = W[:, ip] + W[:, ic]
        d = V - j
        s_ = d @ n
        # limb radius at the joint: distance to the bone line of the vertices around it
        near = (pair > 0.5) & (np.abs(s_) < 0.25 * min(lp, lc))
        if near.sum() < 10:
            continue
        rad = float(np.median(np.linalg.norm(d[near] - np.outer(d[near] @ n, n), axis=1)))
        b = max(k * rad, BAND_MIN * min(lp, lc))
        # the whole limb: no stray parent weight down the shin, no child weight up the thigh
        ph, ct = np.array(bp.head_local), np.array(bc.tail_local)
        lat = np.minimum(seg_dist(V, ph, j), seg_dist(V, j, ct))
        zone = (pair > 0.6 * W.sum(1)) & (lat < 2.5 * rad + b) & (s_ > -0.9 * lp) & (s_ < 0.9 * lc)
        t = np.clip((s_[zone] + b) / (2 * b), 0, 1)
        wc = t * t * (3 - 2 * t)
        tot = pair[zone]
        Wt = W.copy()
        Wt[zone, ic] = tot * wc
        Wt[zone, ip] = tot * (1 - wc)
        # the band is made for deep bends, which a few test poses can't fully judge: it is kept
        # unless it makes a mild step clearly worse (that is what spoils the validation)
        m0 = leg_bend_stretch(V, E, W, names, bones, MILD_POSE)
        m1 = leg_bend_stretch(V, E, Wt, names, bones, MILD_POSE)
        if m1 <= 1.2 * m0 + 5:
            W = Wt
            kept.append(cn)
    cost = leg_bend_stretch(V, E, W, names, bones, BEND_POSES)
    out, off = [], 0
    for Wm in Ws:
        out.append(W[off:off + len(Wm)])
        off += len(Wm)
    log(f"leg joints: bent-leg stretch {cost0} -> {cost} edges ({', '.join(kept) or 'no change'})")
    return out


# ----------------------------------------------------------------------------
# Test pose / validation / preview
# ----------------------------------------------------------------------------
POSE_A = {
    "LeftArm": ("Y", 60), "LeftForeArm": ("Z", -60),
    "RightArm": ("Y", 25), "RightForeArm": ("Z", 45),
    "LeftUpLeg": ("X", -35), "LeftLeg": ("X", 50),
    "RightUpLeg": ("X", 15), "RightLeg": ("X", 20),
    "Spine": ("X", 8), "Spine1": ("Z", 15), "Neck": ("X", 10), "Head": ("Z", 12),
    # companion animal (only present when one was found)
    "Animal_Neck": ("X", -20), "Animal_Head": ("Z", 20), "Animal_Tail1": ("Z", 30),
    "Animal_LegFL1": ("X", 35), "Animal_LegFL2": ("X", -40), "Animal_LegBR1": ("X", -30),
    # finger curl, in the bone's own axes ("lX"): local Z = palm normal, so a
    # positive local-X rotation bends towards the palm (same sign on both hands)
    "LeftHandThumb2": ("lX", 20), "LeftHandThumb3": ("lX", 25),
    **{f"LeftHand{f}{i}": ("lX", a) for f in ("Index", "Middle", "Ring", "Pinky")
       for i, a in ((1, 30), (2, 45), (3, 30))},
}


def mirror_pose(p):
    out = {}
    for k, spec in p.items():
        if k == "_root":
            out[k] = (-spec[0], spec[1], spec[2])
            continue
        k2 = k.replace("Left", "#").replace("Right", "Left").replace("#", "Right")
        one = isinstance(spec[0], str)
        m = [(ax, a if ax in ("X", "lX") else -a) for ax, a in ([spec] if one else spec)]
        out[k2] = m[0] if one else m
    return out


def apply_pose(arm, pose, s=1.0):
    """pose: bone -> (axis, degrees) or a list of them applied in order. Axes X/Y/Z are the
    armature axes at rest (X+ = character's left, -Y = front, Z up); lX/lY/lZ are the bone's own.
    '_root': (dx, dy, dz) moves the Hips in armature units."""
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
    for name, spec in pose.items():
        if name == "_root":
            pb = arm.pose.bones.get("Hips")
            if pb:
                pb.location = pb.bone.matrix_local.to_3x3().inverted() @ Vector(spec) * s
            continue
        pb = arm.pose.bones.get(name)
        if not pb:
            continue
        M = pb.bone.matrix_local.to_3x3()
        Q = Matrix.Identity(3)
        for ax, deg in ([spec] if isinstance(spec[0], str) else spec):
            R = Matrix.Rotation(math.radians(deg * s), 3, ax[-1])
            Q = (Q @ R) if ax.startswith("l") else (M.inverted() @ R @ M @ Q)
        pb.rotation_quaternion = Q.to_quaternion()
    bpy.context.view_layer.update()


# ---------------------------------------------------------------- test animation library
# key, display name; every clip loops and stays in place
CLIPS = autorig_anim.CLIPS
_BAKED = {}  # (armature, clip) -> (n, quaternions, hips location, deltas)


def anim_rest(arm):
    bones = list(arm.data.bones)
    ix = {b.name: i for i, b in enumerate(bones)}
    if os.environ.get("AUTORIG_DUMP_REST"):  # for testing the animation library outside Blender
        np.savez(os.environ["AUTORIG_DUMP_REST"], names=[b.name for b in bones],
                 parents=[ix[b.parent.name] if b.parent else -1 for b in bones],
                 heads=[tuple(b.head_local) for b in bones], tails=[tuple(b.tail_local) for b in bones],
                 mats=[np.array(b.matrix_local) for b in bones])
    return autorig_anim.Rest([b.name for b in bones], [ix[b.parent.name] if b.parent else -1 for b in bones],
                             [tuple(b.head_local) for b in bones], [tuple(b.tail_local) for b in bones],
                             [np.array(b.matrix_local) for b in bones])


def baked_clip(arm, key):
    """solves a library clip once per armature"""
    k = (arm.name, key)
    if k not in _BAKED:
        t = time.time()
        r = anim_rest(arm)
        n, poses = autorig_anim.build(key, r)
        Q, loc, D = autorig_anim.bake(r, poses)
        _BAKED[k] = (n, Q, loc, D)
        if os.environ.get("AUTORIG_DEBUG"):
            log(f"clip {key}: {n} frames in {time.time() - t:.2f}s")
    return _BAKED[k]


def _clip_keys(key, dims):
    """the Bend Test (used by validation); every other clip comes from autorig_anim"""
    if key == "test":
        return 60, [(0, {}), (15, POSE_A), (30, {}), (45, mirror_pose(POSE_A)), (60, {})]
    raise RigError(f"unknown animation {key}")


def _rig_dims(arm):
    bones = arm.data.bones
    pts = [b.head_local for b in bones] + [b.tail_local for b in bones]
    H = max(p.z for p in pts) - min(p.z for p in pts)

    def ln(n, d):
        b = bones.get(n)
        return b.length if b else d
    return dict(H=H, thigh=ln("LeftUpLeg", 0.24 * H), shin=ln("LeftLeg", 0.24 * H))


def add_clip(arm, key):
    """creates (or reuses) the action of one clip and makes it the armature's active action"""
    name = "AutoRig_" + dict(CLIPS)[key].replace(" ", "")
    arm.animation_data_create()
    act = bpy.data.actions.get(name)
    if act is None and key != "test":
        n, Q, loc, _ = baked_clip(arm, key)
        act = bpy.data.actions.new(name)
        act.use_fake_user = True
        frames = np.arange(1, len(Q) + 1, dtype=np.float32)
        for i, b in enumerate(arm.data.bones):
            pb = arm.pose.bones[b.name]
            pb.rotation_mode = "QUATERNION"
            pb.location = (0, 0, 0)
            dp = f'pose.bones["{b.name}"]'
            chans = [(dp + ".rotation_quaternion", c, Q[:, i, c]) for c in range(4)]
            if b.name == "Hips":
                chans += [(dp + ".location", c, loc[:, c]) for c in range(3)]
            for path, c, vals in chans:
                fc = act.fcurves.new(path, index=c, action_group=b.name)
                fc.keyframe_points.add(len(vals))
                co = np.empty(2 * len(vals), np.float32)
                co[0::2], co[1::2] = frames, vals
                fc.keyframe_points.foreach_set("co", co)
                fc.keyframe_points.foreach_set("interpolation", [1] * len(vals))  # LINEAR: one key per frame
                fc.update()
        act.use_frame_range = True
        act.frame_start, act.frame_end = 1, 1 + n
        act["autorig_len"] = n
    elif act is None:
        n, keys = _clip_keys(key, _rig_dims(arm))
        act = bpy.data.actions.new(name)
        act.use_fake_user = True
        arm.animation_data.action = act
        hips = arm.pose.bones.get("Hips")
        for f, pose in keys:
            apply_pose(arm, pose)
            for pb in arm.pose.bones:
                pb.keyframe_insert("rotation_quaternion", frame=1 + f)
            if hips:
                hips.keyframe_insert("location", frame=1 + f)
        act.use_frame_range = True
        act.frame_start, act.frame_end = 1, 1 + n
        act["autorig_len"] = n
    arm.animation_data.action = act
    return act


def add_test_animation(arm, clips=("test",)):
    """adds the clips as actions (the first one active) for export"""
    acts = [add_clip(arm, k) for k in clips]
    arm.animation_data.action = acts[0]
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, int(acts[0].frame_end)
    sc.frame_set(1)
    return acts


def seam_cracks(meshes, H):
    """vertices that sit on top of each other at rest (UV seams, flat shading) but drift
    apart in the test pose: visible cracks that edge stretch cannot see"""
    dg = bpy.context.evaluated_depsgraph_get()
    groups = cracked = 0
    for o in meshes:
        V0 = mesh_verts(o)
        if len(V0) < 2:
            continue
        key = np.round(V0 / (1e-5 * H)).astype(np.int64)
        _, rep, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        rep = rep.reshape(-1)
        dup = cnt[rep] > 1
        if not dup.any():
            continue
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        V1 = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", V1)
        ev.to_mesh_clear()
        V1 = V1.reshape(-1, 3)
        if len(V1) != len(V0):
            continue
        r = rep[dup]
        lo = np.full((rep.max() + 1, 3), np.inf)
        hi = np.full((rep.max() + 1, 3), -np.inf)
        np.minimum.at(lo, r, V1[dup])
        np.maximum.at(hi, r, V1[dup])
        g = np.unique(r)
        spread = np.linalg.norm(hi[g] - lo[g], axis=1)
        groups += len(g)
        cracked += int((spread > 0.003 * H).sum())
    return cracked, groups


def edge_stretch(meshes):
    dg = bpy.context.evaluated_depsgraph_get()
    bad = total = 0
    worst = 1.0
    for o in meshes:
        ne = len(o.data.edges)
        if ne == 0:
            continue
        e = np.empty(ne * 2, np.int64)
        o.data.edges.foreach_get("vertices", e)
        e = e.reshape(-1, 2)
        V0 = mesh_verts(o)
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        V1 = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", V1)
        ev.to_mesh_clear()
        V1 = V1.reshape(-1, 3)
        if len(V1) != len(V0):
            continue
        l0 = np.linalg.norm(V0[e[:, 0]] - V0[e[:, 1]], axis=1)
        l1 = np.linalg.norm(V1[e[:, 0]] - V1[e[:, 1]], axis=1)
        ok = l0 > 1e-7
        r = l1[ok] / l0[ok]
        bad += int(((r > 1.8) | (r < 0.4)).sum())
        total += int(ok.sum())
        if os.environ.get("AUTORIG_DEBUG") and len(r):
            badv = e[ok][(r > 1.8) | (r < 0.4)].reshape(-1)
            grp = {}
            for vi in badv[:4000]:
                gs = sorted(o.data.vertices[int(vi)].groups, key=lambda g: -g.weight)
                if gs:
                    nm = o.vertex_groups[gs[0].group].name
                    grp[nm] = grp.get(nm, 0) + 1
            log(f"   stretched in {o.name}: {sorted(grp.items(), key=lambda x: -x[1])[:6]}")
        if len(r):
            worst = max(worst, float(r.max()))
    return bad, total, worst


PALETTE = np.array([
    [0.90, 0.30, 0.30], [0.95, 0.60, 0.20], [0.95, 0.85, 0.25], [0.55, 0.85, 0.30],
    [0.25, 0.75, 0.55], [0.25, 0.70, 0.90], [0.35, 0.45, 0.95], [0.65, 0.40, 0.95],
    [0.90, 0.40, 0.80], [0.85, 0.55, 0.55], [0.60, 0.80, 0.80], [0.80, 0.80, 0.50],
], np.float32)


def build_preview_objects(arm, meshes, Ws, H):
    added = []
    for o, W in zip(meshes, Ws):
        me = o.data
        prev_active = me.color_attributes.active_color.name if me.color_attributes.active_color else None
        attr = me.color_attributes.new("_autorig_preview", "FLOAT_COLOR", "POINT")
        pal = PALETTE[np.arange(W.shape[1]) % len(PALETTE)]
        C = np.ones((len(W), 4), np.float32)
        C[:, :3] = W @ pal
        attr.data.foreach_set("color", C.ravel())
        me.color_attributes.active_color = attr
        added.append((o, prev_active))
    # bone sticks (skinned, so they follow the pose)
    bm = bmesh.new()
    groups = []
    for bi, b in enumerate(arm.data.bones):
        h, t = b.head_local, b.tail_local
        d = t - h
        L = d.length
        if L < 1e-6:
            continue
        u = d.orthogonal().normalized()
        w = d.normalized().cross(u)
        r = max(0.07 * L, 0.004 * H)
        c = h + d * 0.18
        vs = [bm.verts.new(h), bm.verts.new(t)] + [bm.verts.new(c + (u * math.cos(a) + w * math.sin(a)) * r)
                                                   for a in (0, math.pi / 2, math.pi, 1.5 * math.pi)]
        ring = vs[2:]
        for i in range(4):
            bm.faces.new((vs[0], ring[i], ring[(i + 1) % 4]))
            bm.faces.new((vs[1], ring[(i + 1) % 4], ring[i]))
        groups.append((b.name, len(bm.verts) - 6))
    sme = bpy.data.meshes.new("_autorig_bones")
    bm.to_mesh(sme)
    bm.free()
    sobj = bpy.data.objects.new("_autorig_bones", sme)
    bpy.context.scene.collection.objects.link(sobj)
    for name, start in groups:
        vg = sobj.vertex_groups.new(name=name)
        vg.add(list(range(start, start + 6)), 1.0, "REPLACE")
    mod = sobj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    sobj.show_in_front = True
    a = sme.color_attributes.new("_autorig_preview", "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", np.tile([1.0, 1.0, 1.0, 1.0], len(sme.vertices)).astype(np.float32))
    sme.color_attributes.active_color = a
    return added, sobj


def remove_preview_objects(added, sobj):
    for o, prev in added:
        me = o.data
        a = me.color_attributes.get("_autorig_preview")
        if a:
            me.color_attributes.remove(a)
        if prev and me.color_attributes.get(prev):
            me.color_attributes.active_color = me.color_attributes[prev]
    me = sobj.data
    bpy.data.objects.remove(sobj, do_unlink=True)
    bpy.data.meshes.remove(me)


def render_preview(meshes, H, out_png):
    sc = bpy.context.scene
    try:
        sc.render.engine = "BLENDER_WORKBENCH"
    except TypeError:
        pass
    sh = sc.display.shading
    sh.light = "STUDIO"
    sh.color_type = "VERTEX"
    sh.show_shadows = False
    try:
        sh.show_cavity = True
    except Exception:
        pass
    if sc.world is None:
        sc.world = bpy.data.worlds.new("AutoRigWorld")
    sc.world.color = (0.13, 0.14, 0.16)
    V = all_verts(meshes)
    bmin, bmax = V.min(0), V.max(0)
    c = Vector(((bmin + bmax) / 2).tolist())
    size = max(bmax[0] - bmin[0], bmax[2] - bmin[2]) * 1.12
    cam_d = bpy.data.cameras.get("_autorig_cam") or bpy.data.cameras.new("_autorig_cam")
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = size
    cam_d.clip_start = H * 0.05  # tiny (mm-scale) models would vanish behind the default 0.1 m
    cam_d.clip_end = H * 50
    cam = bpy.data.objects.get("_autorig_cam") or bpy.data.objects.new("_autorig_cam", cam_d)
    if cam.name not in sc.collection.objects:
        sc.collection.objects.link(cam)
    ang = math.radians(25)
    cam.location = c + Vector((math.sin(ang), -math.cos(ang), 0.08)) * (H * 10)
    cam.rotation_euler = (math.radians(90 - 0.46), 0, ang)
    cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam
    sc.render.resolution_x = sc.render.resolution_y = 720
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.filepath = out_png
    bpy.ops.render.render(write_still=True)


def compose_images(paths, out):
    imgs = [bpy.data.images.load(p) for p in paths]
    w, h = imgs[0].size
    arrs = []
    for im in imgs:
        a = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(a)
        arrs.append(a.reshape(h, w, 4))
    big = np.concatenate(arrs, axis=1)
    new = bpy.data.images.new("_autorig_preview", w * len(imgs), h, alpha=False)
    new.pixels.foreach_set(big.ravel())
    new.filepath_raw = out
    new.file_format = "PNG"
    new.save()
    for im in imgs + [new]:
        bpy.data.images.remove(im)
    for p in paths:
        try:
            os.remove(p)
        except OSError:
            pass


def validate(arm, meshes, Ws, H, outdir, base, do_preview):
    total_v = sum(len(W) for W in Ws)
    unweighted = sum(int((W.sum(1) < 1e-6).sum()) for W in Ws)
    per_bone = np.sum([(W > 0).sum(0) for W in Ws], axis=0)
    names = [b.name for b in arm.data.bones]
    preview = None
    added = sobj = None
    if do_preview:
        added, sobj = build_preview_objects(arm, meshes, Ws, H)
    apply_pose(arm, POSE_A)
    bad, total_e, worst = edge_stretch(meshes)
    cracked, seams = seam_cracks(meshes, H)
    if do_preview:
        try:
            p_rest = os.path.join(outdir, f"_{base}_rest.png")
            p_pose = os.path.join(outdir, f"_{base}_pose.png")
            apply_pose(arm, {})
            render_preview(meshes, H, p_rest)
            apply_pose(arm, POSE_A)
            render_preview(meshes, H, p_pose)
            preview = os.path.join(outdir, f"{base}_preview.png")
            compose_images([p_rest, p_pose], preview)
        except Exception as e:
            log(f"preview render failed: {e}")
            preview = None
        remove_preview_objects(added, sobj)
        cam = bpy.data.objects.get("_autorig_cam")
        if cam:
            bpy.data.objects.remove(cam, do_unlink=True)
    apply_pose(arm, {})
    stretch_pct = 100.0 * bad / max(total_e, 1)
    crack_pct = 100.0 * cracked / max(seams, 1)
    score = max(0.0, 100.0 - stretch_pct * 10 - 100.0 * unweighted / max(total_v, 1) - crack_pct * 0.5)
    rep = dict(vertices=total_v, unweighted_vertices=unweighted,
               stretched_edges_pct=round(stretch_pct, 3), worst_stretch=round(worst, 2),
               cracked_seams_pct=round(crack_pct, 2),
               quality_score=round(score, 1),
               influenced_vertices_per_bone={n: int(c) for n, c in zip(names, per_bone)},
               preview=preview)
    log(f"validation: unweighted={unweighted}, stretched edges={stretch_pct:.2f}%, "
        f"cracked seams={crack_pct:.2f}%, score={score:.1f}")
    return rep


# ----------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------
def export(arm, meshes, outdir, base, formats, anim):
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = arm
    files = []
    if "fbx" in formats:
        p = os.path.join(outdir, base + "_rigged.fbx")
        bpy.ops.export_scene.fbx(filepath=p, use_selection=True, object_types={"ARMATURE", "MESH"},
                                 add_leaf_bones=False, bake_anim=anim, bake_anim_use_all_actions=anim,
                                 bake_anim_use_nla_strips=False, path_mode="COPY", embed_textures=True,
                                 apply_scale_options="FBX_SCALE_ALL", armature_nodetype="NULL")
        files.append(p)
    if "glb" in formats:
        p = os.path.join(outdir, base + "_rigged.glb")
        kw = dict(filepath=p, export_format="GLB", use_selection=True, export_skins=True, export_animations=anim)
        try:  # one glTF animation per action
            bpy.ops.export_scene.gltf(**kw, export_animation_mode="ACTIONS")
        except TypeError:
            bpy.ops.export_scene.gltf(**kw)
        files.append(p)
    if "blend" in formats:
        p = os.path.join(outdir, base + "_rigged.blend")
        bpy.context.preferences.filepaths.save_version = 0  # no .blend1 backups
        bpy.ops.wm.save_as_mainfile(filepath=p, copy=True)
        files.append(p)
    for f in files:
        log(f"saved {f}")
    return files


# ----------------------------------------------------------------------------
# Sample character generator (for testing)
# ----------------------------------------------------------------------------
def make_sample(path, apose=False, style="human"):
    clear_scene()
    bm = bmesh.new()

    def ell(c, r, rot=None):
        M = Matrix.Translation(Vector(c))
        if rot is not None:
            M = M @ rot
        M = M @ Matrix.Diagonal((r[0], r[1], r[2], 1.0))
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=1.0, matrix=M)

    def limb(a, b, r1, r2):
        a, b = Vector(a), Vector(b)
        d = b - a
        rot = Vector((0, 0, 1)).rotation_difference(d.normalized()).to_matrix().to_4x4()
        M = Matrix.Translation((a + b) / 2) @ rot
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=20,
                              radius1=r1, radius2=r2, depth=d.length, matrix=M)
        ell(a, (r1, r1, r1))
        ell(b, (r2, r2, r2))

    if style == "chibi":
        H = 1.0
        ell((0, 0, 0.74), (0.24, 0.22, 0.25))
        limb((0, 0, 0.48), (0, 0, 0.56), 0.05, 0.05)
        ell((0, 0, 0.40), (0.13, 0.10, 0.13))
        ell((0, 0, 0.29), (0.12, 0.09, 0.08))
        sh, el, wr, hd = (0.11, 0, 0.47), (0.24, 0, 0.47), (0.35, 0, 0.47), (0.40, 0, 0.47)
        hand_r, ar = (0.05, 0.03, 0.045), (0.042, 0.036, 0.034, 0.03)
        hip, knee, ank = (0.065, 0, 0.26), (0.07, 0, 0.15), (0.07, 0, 0.055)
        lr = (0.055, 0.047, 0.045, 0.04)
        foot = ((0.07, 0.015, 0.035), (0.07, -0.085, 0.028), 0.042, 0.034)
    else:
        H = 1.75
        ell((0, 0, 1.60), (0.085, 0.095, 0.11))
        limb((0, 0, 1.42), (0, 0, 1.53), 0.048, 0.045)
        ell((0, 0, 1.30), (0.16, 0.10, 0.17))
        ell((0, 0, 1.10), (0.14, 0.09, 0.14))
        ell((0, 0, 0.95), (0.16, 0.10, 0.11))
        sh, el, wr, hd = (0.19, 0, 1.40), (0.46, 0, 1.40), (0.71, 0, 1.40), (0.79, 0, 1.40)
        hand_r, ar = (0.07, 0.025, 0.042), (0.048, 0.04, 0.036, 0.028)
        hip, knee, ank = (0.09, 0, 0.92), (0.10, 0, 0.50), (0.10, 0, 0.085)
        lr = (0.078, 0.052, 0.048, 0.033)
        foot = ((0.10, 0.025, 0.05), (0.10, -0.15, 0.032), 0.042, 0.032)

    for s in (1, -1):
        rot = Matrix.Rotation(math.radians(45 * s), 4, "Y") if apose else Matrix.Identity(4)
        S = Vector((sh[0] * s, sh[1], sh[2]))

        def P(p):
            return S + rot @ (Vector((p[0] * s, p[1], p[2])) - S)

        limb(P(sh), P(el), ar[0], ar[1])
        limb(P(el), P(wr), ar[2], ar[3])
        ell(P(hd), hand_r, rot.to_3x3().to_4x4())
        th0 = (wr[0] + (hd[0] - wr[0]) * 0.3, -0.02, wr[2])
        th1 = (wr[0] + (hd[0] - wr[0]) * 0.8, -hand_r[0] * 0.9, wr[2] - 0.005)
        limb(P(th0), P(th1), hand_r[1] * 0.55, hand_r[1] * 0.45)
        limb((hip[0] * s, hip[1], hip[2]), (knee[0] * s, knee[1], knee[2]), lr[0], lr[1])
        limb((knee[0] * s, knee[1], knee[2]), (ank[0] * s, ank[1], ank[2]), lr[2], lr[3])
        limb((foot[0][0] * s, foot[0][1], foot[0][2]), (foot[1][0] * s, foot[1][1], foot[1][2]), foot[2], foot[3])

    me = bpy.data.meshes.new("Body_parts")
    bm.to_mesh(me)
    bm.free()
    body = bpy.data.objects.new("Body", me)
    bpy.context.scene.collection.objects.link(body)
    mod = body.modifiers.new("Remesh", "REMESH")
    mod.mode = "VOXEL"
    mod.voxel_size = H / 170
    sm = body.modifiers.new("Smooth", "SMOOTH")
    sm.iterations = 4
    dg = bpy.context.evaluated_depsgraph_get()
    new_me = bpy.data.meshes.new_from_object(body.evaluated_get(dg))
    body.modifiers.clear()
    body.data = new_me
    for p in body.data.polygons:
        p.use_smooth = True
    mat = bpy.data.materials.new("Skin")
    mat.diffuse_color = (0.85, 0.65, 0.55, 1)
    body.data.materials.append(mat)

    # separate (non-watertight-joined) accessory: eyes
    bm = bmesh.new()
    if style == "chibi":
        er, ez, ey, ex = 0.035, 0.74, -0.2, 0.08
    else:
        er, ez, ey, ex = 0.014, 1.62, -0.085, 0.035
    for s in (1, -1):
        bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=er,
                                  matrix=Matrix.Translation((ex * s, ey, ez)))
    me2 = bpy.data.meshes.new("Eyes")
    bm.to_mesh(me2)
    bm.free()
    eyes = bpy.data.objects.new("Eyes", me2)
    bpy.context.scene.collection.objects.link(eyes)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".glb" or ext == ".gltf":
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLB" if ext == ".glb" else "GLTF_SEPARATE")
    elif ext == ".fbx":
        bpy.ops.export_scene.fbx(filepath=path)
    elif ext == ".obj":
        _call_first(["wm.obj_export", "export_scene.obj"], filepath=path)
    else:
        raise RigError("sample output must be .glb/.fbx/.obj")
    log(f"sample saved: {path} ({len(new_me.vertices)} verts)")
    print("@@DONE " + json.dumps({"sample": path}), flush=True)



# ----------------------------------------------------------------------------
# Data for the GUI's 3D viewport (numpy archive, Blender world space, Z up)
# ----------------------------------------------------------------------------
def _vertex_colors(o):
    """per-vertex display colour: base colour texture sampled at the UVs, else the
    material colour, else light grey"""
    n = len(o.data.vertices)
    col = np.full((n, 3), 0.75, np.float32)
    me = o.data
    try:
        mats = [s.material for s in o.material_slots]
        if not mats or me.polygons is None:
            return col
        pmat = np.zeros(len(me.polygons), np.int64)
        me.polygons.foreach_get("material_index", pmat)
        loop_v = np.zeros(len(me.loops), np.int64)
        me.loops.foreach_get("vertex_index", loop_v)
        loop_p = np.repeat(np.arange(len(me.polygons)), [p.loop_total for p in me.polygons])
        uv = None
        if me.uv_layers.active:
            uv = np.zeros(len(me.loops) * 2, np.float32)
            me.uv_layers.active.data.foreach_get("uv", uv)
            uv = uv.reshape(-1, 2)
        lcol = np.full((len(me.loops), 3), 0.75, np.float32)
        for mi, m in enumerate(mats):
            sel = pmat[loop_p] == mi
            if m is None or not sel.any():
                continue
            base = np.array(list(m.diffuse_color)[:3], np.float32)
            tex = None
            if m.use_nodes and m.node_tree:
                bsdf = next((nd for nd in m.node_tree.nodes if nd.type == "BSDF_PRINCIPLED"), None)
                if bsdf is not None:
                    inp = bsdf.inputs["Base Color"]
                    base = np.array(list(inp.default_value)[:3], np.float32)
                    if inp.is_linked:
                        stack = [inp.links[0].from_node]
                        while stack and tex is None:
                            nd = stack.pop()
                            if nd.type == "TEX_IMAGE" and nd.image is not None:
                                tex = nd.image
                            else:
                                stack += [l.from_node for i in nd.inputs if i.is_linked for l in i.links]
                        if tex is not None:
                            base = np.ones(3, np.float32)
            lcol[sel] = base
            if tex is not None and uv is not None:
                im = tex.copy()
                try:
                    if max(im.size) > 256:
                        im.scale(256, 256)
                    w, h = im.size
                    if w and h:
                        px_ = np.empty(w * h * 4, np.float32)
                        im.pixels.foreach_get(px_)
                        px_ = px_.reshape(h, w, 4)[:, :, :3]
                        u = (np.mod(uv[sel, 0], 1.0) * (w - 1)).astype(int)
                        v = (np.mod(uv[sel, 1], 1.0) * (h - 1)).astype(int)
                        lcol[sel] = px_[v, u]
                finally:
                    bpy.data.images.remove(im)
        acc = np.zeros((n, 3), np.float64)
        cnt = np.bincount(loop_v, minlength=n).astype(np.float64)
        for k in range(3):
            acc[:, k] = np.bincount(loop_v, weights=lcol[:, k], minlength=n)
        col = (acc / np.maximum(cnt, 1)[:, None]).astype(np.float32)
        # linear -> sRGB for display
        col = np.where(col <= 0.0031308, col * 12.92, 1.055 * np.power(np.clip(col, 0, 1), 1 / 2.4) - 0.055)
    except Exception as e:
        log(f"view colours: {e}")
    return col.astype(np.float32)


def write_view(path, objs, arm=None, names=None, Ws=None, frames=60, J=None, clips=True):
    """objs: meshes (skinned, matching Ws) followed by static objects"""
    Vs, Ts, Cs, idx, wt = [], [], [], [], []
    off = 0
    order = [b.name for b in arm.data.bones] if arm else []
    col_of = {n: i for i, n in enumerate(order)}
    nsk = len(Ws) if Ws is not None else 0
    nskin = 0  # vertices of the skinned meshes (they come first)
    for k, o in enumerate(objs):
        me = o.data
        n = len(me.vertices)
        if n == 0:
            continue
        V = np.empty(n * 3, np.float32)
        me.vertices.foreach_get("co", V)
        M = np.array(o.matrix_world, np.float32)
        V = V.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        me.calc_loop_triangles()
        T = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", T)
        Vs.append(V)
        Ts.append(T.reshape(-1, 3) + off)
        Cs.append(_vertex_colors(o))
        if arm is not None and k < nsk:
            W = Ws[k]
            remap = np.array([col_of.get(nm, -1) for nm in names])
            top = np.argsort(-W, axis=1)[:, :4]
            tw = np.take_along_axis(W, top, 1).astype(np.float32)
            ti = remap[top].astype(np.int16)
            ti[tw <= 0] = -1
            idx.append(ti)
            wt.append(tw)
            nskin += n
        else:
            idx.append(np.full((n, 4), -1, np.int16))
            wt.append(np.zeros((n, 4), np.float32))
        off += n
    out = dict(V=np.concatenate(Vs), T=np.concatenate(Ts), C=np.concatenate(Cs),
               idx=np.concatenate(idx), w=np.concatenate(wt), nskin=np.int64(nskin))
    if arm is not None:
        mw = arm.matrix_world
        bones = arm.data.bones
        out["names"] = np.array(order)
        out["head"] = np.array([list(mw @ b.head_local) for b in bones], np.float32)
        out["tail"] = np.array([list(mw @ b.tail_local) for b in bones], np.float32)
        out["parent"] = np.array([order.index(b.parent.name) if b.parent else -1 for b in bones], np.int32)
        if J:  # editable joints: which joint each bone starts / ends at
            ht = {e[0]: (e[1], e[2]) for e in bone_table(J)}
            jn = sorted({k for b in bones if b.name in ht for k in ht[b.name] if k in J})
            ji = {k: i for i, k in enumerate(jn)}
            out["jnames"] = np.array(jn)
            out["jpos"] = np.array([J[k] for k in jn], np.float32)
            out["bhj"] = np.array([ji.get(ht.get(b.name, ("", ""))[0], -1) for b in bones], np.int32)
            out["btj"] = np.array([ji.get(ht.get(b.name, ("", ""))[1], -1) for b in bones], np.int32)
        if not clips:  # joints only (before rigging): no skin, no animation
            np.savez_compressed(path, **out)
            return
        # test animations: per frame, the matrix that takes a rest-pose point to the pose
        sc = bpy.context.scene
        inv = mw.inverted()
        rest_inv = [b.matrix_local.inverted() for b in bones]
        pbs = [arm.pose.bones[b.name] for b in bones]
        clips, lens = [], []
        for key, _ in CLIPS:
            act = add_clip(arm, key)
            n = int(act["autorig_len"])
            A = np.zeros((n, len(bones), 3, 4), np.float32)
            if key != "test":  # straight from the solver: same result as evaluating the action
                D = baked_clip(arm, key)[3][:n]
                M4 = np.array(mw, float)
                Mi = np.array(inv, float)
                D4 = np.zeros((n, len(bones), 4, 4))
                D4[..., :3, :] = D
                D4[..., 3, 3] = 1
                A[:] = (M4 @ D4 @ Mi)[..., :3, :]
                autorig_extras.twist_fix(arm, act, A)
                if os.environ.get("AUTORIG_DEBUG"):  # the action must give the same pose
                    err = 0.0
                    for f in (0, n // 3, n - 1):
                        sc.frame_set(1 + f)
                        for i, pb in enumerate(pbs):
                            B = np.array(mw @ pb.matrix @ rest_inv[i] @ inv, np.float32)[:3]
                            e_ = float(np.abs(B - A[f, i]).max())
                            err = max(err, e_)
                    log(f"clip {key}: solver vs action max diff {err:.2e}")
            else:
                for f in range(n):
                    sc.frame_set(1 + f)
                    for i, pb in enumerate(pbs):
                        A[f, i] = np.array(mw @ pb.matrix @ rest_inv[i] @ inv, np.float32)[:3]
            clips.append(A)
            lens.append(n)
        out["anim"] = clips[0]
        out["anims"] = np.concatenate(clips)
        out["clip_len"] = np.array(lens, np.int32)
        out["clip_keys"] = np.array([k for k, _ in CLIPS])
        out["clip_names"] = np.array([n for _, n in CLIPS])
        arm.animation_data.action = None
        for key, _ in CLIPS:  # export adds the chosen ones again
            act = bpy.data.actions.get("AutoRig_" + dict(CLIPS)[key].replace(" ", ""))
            if act:
                bpy.data.actions.remove(act)
        sc.frame_set(1)
        apply_pose(arm, {})
    np.savez_compressed(path, **out)
    log(f"viewport data: {len(out['V'])} vertices, {len(out['T'])} triangles -> {path}")


def view_only(a):
    """GUI: show a model before rigging"""
    clear_scene()
    import_model(a.input)
    meshes = prepare_meshes()
    write_view(a.view, meshes)  # unturned: the GUI applies the turn itself
    print("@@DONE " + json.dumps({"view": a.view}), flush=True)

# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(prog="autorig_core")
    p.add_argument("--input")
    p.add_argument("--outdir")
    p.add_argument("--name")
    p.add_argument("--formats", default="fbx")
    p.add_argument("--skin", default="voxel", choices=["voxel", "heat", "auto"])
    p.add_argument("--res", type=int, default=128)
    p.add_argument("--falloff", type=float, default=4.0)
    p.add_argument("--no-orient", action="store_true")
    p.add_argument("--no-symmetry", action="store_true")
    p.add_argument("--test-anim", action="store_true")
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--no-fingers", action="store_true")
    p.add_argument("--fingers", type=int, default=5, choices=[0, 3, 5], help="finger bones per hand: 5, 3 (thumb, index, middle) or 0")
    p.add_argument("--make-sample")
    p.add_argument("--view", help="write viewport data (.npz) for the GUI")
    p.add_argument("--view-only", action="store_true", help="only write the viewport data of --input")
    p.add_argument("--anims", help="test animations to export, comma separated: " + ",".join(k for k, _ in CLIPS))
    p.add_argument("--detect-only", action="store_true", help="only detect the joints (with --view: for editing in the GUI)")
    p.add_argument("--joints", help="re-rig with these joints (the *_rig.json written by a GUI run, edited)")
    p.add_argument("--turn", help="user rotation: 9 comma-separated numbers (row-major 3x3)")
    p.add_argument("--apose", action="store_true")
    # optional rig parts
    p.add_argument("--twist", action="store_true", help="add upper arm / forearm twist bones")
    p.add_argument("--face", action="store_true", help="add Jaw, LeftEye, RightEye bones")
    p.add_argument("--chains", action="store_true", help="add bone chains to hanging hair / capes / tails")
    # export options
    p.add_argument("--preset", default="unity", choices=["unity", "unreal", "generic"],
                   help="unreal: adds a 'root' bone that carries the root motion")
    p.add_argument("--in-place", action="store_true", help="remove the travel from walk / run / jump")
    # tools on a finished rig (.blend from a rig run)
    p.add_argument("--rigged", help="a *_rigged.blend: retarget / set weights / re-export it")
    p.add_argument("--retarget", help="animation file (FBX, BVH, GLB) to copy onto --rigged")
    p.add_argument("--set-weights", help="npz of painted weights for --rigged")
    p.add_argument("--dest-only", action="store_true", help="with --rigged: do not save the changes into it")
    p.add_argument("--sample-style", default="human", choices=["human", "chibi"])
    a = p.parse_args(argv)
    if a.fingers == 0:
        a.no_fingers = True
    return a


def _detect_any(vox):
    try:
        return detect_joints(vox)
    except RigError as e:  # not a standing T/A-pose humanoid: other detectors
        log(f"standard detector failed ({e})")
        if is_bust(vox):
            return detect_bust(vox)
        return detect_joints_general(vox)


def analyse(meshes, res, a, pre=None):
    """voxelise + choose the most plausible skeleton among the detectors.
    Returns a dict; 'rot' is any extra rotation applied to the meshes (180 when the
    model faced backwards)."""
    rot = 0
    if pre is not None:
        vox, J, info = pre
    else:
        vox = build_voxels(meshes, res)
        J, info = _detect_any(vox)
        if not a.no_orient and info["toe_forward"] > 0.01 * vox["H"]:
            log("model seems to face +Y (backwards) -> rotating 180 deg and re-analysing")
            rotate_about_center(meshes, 180)
            rot = 180
            vox = build_voxels(meshes, res)
            J, info = _detect_any(vox)
    # touching parts (legs pressed together, arm against the body) fuse in a coarse grid:
    # retry once with a finer grid if the skeleton looks implausible
    warns, _ = anatomy_check(J, vox["H"])
    if warns and res < 256 and info.get("detector") is None:
        r2 = min(256, res * 2)
        log(f"skeleton looks implausible ({len(warns)} warning(s)) -> retrying with voxel resolution {r2}")
        try:
            vox2 = build_voxels(meshes, r2)
            J2, info2 = detect_joints(vox2)
            w2, _ = anatomy_check(J2, vox2["H"])
            if len(w2) < len(warns):
                vox, J, info, warns, res = vox2, J2, info2, w2, r2
                log(f"  finer grid accepted ({len(w2)} warning(s))")
        except RigError as e:
            log(f"  finer grid failed: {e}")
    if info.get("detector") is None and (warns or off_skeleton_mass(J, vox) > 0.12) and is_bust(vox):
        J, info = detect_bust(vox)
        warns = []
    # sitting / running / creature: the standard detector assumes a standing T/A-pose.
    # Try the pose-independent one and keep whichever skeleton is more plausible.
    off = off_skeleton_mass(J, vox)
    if (warns or off > 0.12) and info.get("detector") is None:
        try:
            Jg, infog = detect_joints_general(vox)
            wg, _ = anatomy_check(Jg, vox["H"], creature=True)
            og = off_skeleton_mass(Jg, vox)
            log(f"  standard: {len(warns)} warning(s), off-skeleton {off:.2f}; "
                f"pose-independent: {len(wg)} warning(s), off-skeleton {og:.2f}")
            # arm warnings of the standard skeleton are repaired later (surface arms)
            ns = sum("arm" not in w for w in warns)
            ng = sum("arm" not in w for w in wg)
            if (ng, round(og, 2)) < (ns, round(off, 2)):
                J, info, warns, off = Jg, infog, wg, og
                log("  -> using the pose-independent skeleton")
        except RigError as e:
            log(f"  pose-independent detector failed: {e}")
    nonarm = sum("arm" not in w for w in warns)  # arms are fixed later on the surface
    # the two hip joints sit side by side: one behind the other means the model is turned
    # sideways (hips, not feet: a stride or a robe makes the feet unreliable)
    # (standard detector only: in a sitting/running pose the hip joints say little)
    t = (J["LeftUpLeg"] - J["RightUpLeg"])[:2] if "LeftUpLeg" in J and info.get("detector") is None else np.zeros(2)
    sideways = int(abs(t[1]) > abs(t[0]) and np.linalg.norm(t) > 0.03 * vox["H"])
    return dict(vox=vox, J=J, info=info, warns=warns, res=res, rot=rot,
                key=(nonarm + int(off > OFF_SKELETON_MAX), sideways, round(off, 2)))


def rig(a):
    formats = {f.strip().lower() for f in a.formats.split(",") if f.strip()}
    base = a.name or os.path.splitext(os.path.basename(a.input))[0]
    a.input = os.path.abspath(a.input)
    outdir = os.path.abspath(a.outdir or os.path.dirname(a.input))
    os.makedirs(outdir, exist_ok=True)
    res = int(np.clip(a.res, 48, 320))

    clear_scene()
    stage("import")
    import_model(a.input)
    meshes = prepare_meshes()
    XFORM[0] = Matrix.Identity(4)
    E = None
    if a.joints:  # re-rig with joints edited in the GUI: same transform, no detection
        with open(a.joints, encoding="utf-8") as f:
            E = json.load(f)
    else:
        apply_turn(meshes, a)

    meshes, props = split_base(meshes)
    meshes, animal = split_animal(meshes)
    FOLLOWERS[:] = props + animal

    tune_shoulders = False  # joints from the GUI are kept as they are
    if E is not None:
        stage("orient")
        transform_meshes(meshes, Matrix(E["xform"]))
        rotated = E.get("rotated", 0)
        res = int(E.get("res", res))
        stage("voxel")
        vox = build_voxels(meshes, res)
        stage("joints")
        info = E.get("info") or {}
        J = {k: np.array(v, float) for k, v in E["joints"].items()}
        log(f"joints edited by the user: {len(J)} joints, detection skipped")
        warns = []
        GA, arm_masks = None, {}
        if info.get("surface_arms"):  # keep the arm / body weight split of a fused arm
            GA = mesh_graph(meshes, vox["H"])
            _, arm_masks = surface_arms(GA, {k: v.copy() for k, v in J.items()}, vox["H"], info["cx"])
        acc_side = info.get("acc_side")
        general = info.get("detector") == "general"
        G, FI, rolls = None, {}, {}
        if not a.no_fingers and "LeftHand" in J:
            Jf = {k: v.copy() for k, v in J.items() if not is_finger(k)}
            G, FI, rolls, info["fingers"] = add_fingers(meshes, Jf, vox["H"], not a.no_symmetry and not general, a.fingers)
            for k, v in J.items():  # the user's finger joints win
                if a.fingers == 3 and ("Ring" in k or "Pinky" in k):
                    continue
                Jf[k] = v
            J = Jf
        elif a.no_fingers:
            J = {k: v for k, v in J.items() if not is_finger(k)}
    else:
        stage("orient")
        rotated = 0
        lying = not a.no_orient and is_lying(meshes)
        if not lying and not a.no_orient and orient_side(meshes):
            rotated += 90

        stage("voxel")
        stage("joints")
        if lying:
            r = analyse(meshes, res, a, detect_lying(meshes, res))
        else:
            r = analyse(meshes, res, a)
            if rotated == 90:
                # depth > width can also be a big hat, a stride or an arm reaching forward:
                # compare with the original orientation and keep the more plausible skeleton
                rotate_about_center(meshes, -r["rot"])
                rotate_about_center(meshes, -90)
                r0 = analyse(meshes, res, a)
                log(f"orientation check: turned 90 deg {r['key']} vs as modelled {r0['key']} (warnings, hips sideways, off-skeleton)")
                # tie on the first two: models are usually exported facing the front
                if r0["key"][:2] < r["key"][:2] or (r0["key"][:2] == r["key"][:2] and r0["key"][2] <= r["key"][2] + 0.02):
                    r, rotated = r0, 0
                    log("  -> keeping the original orientation")
                else:
                    rotate_about_center(meshes, -r0["rot"])
                    rotate_about_center(meshes, 90 + r["rot"])
        rotated += r["rot"]
        vox, J, info, warns, res = r["vox"], r["J"], r["info"], r["warns"], r["res"]
        # arms still fused with the body: trace them on the mesh surface instead
        GA, arm_masks = None, {}
        if any("arm" in w for w in warns):
            GA = mesh_graph(meshes, vox["H"])
            A, arm_masks = surface_arms(GA, J, vox["H"], info["cx"])
            for d in A.values():
                J.update(d)
            info["surface_arms"] = sorted(A)
            if A:
                fix_neck(J)
        acc_side = fix_accessory_arm(J, vox, info["cx"])
        info["acc_side"] = acc_side
        general = info.get("detector") == "general"
        if not a.no_symmetry and not general:  # a sitting / running pose is not symmetric
            J = symmetrize(J, vox["H"], vox["V"])
        if not general and info.get("detector") is None:
            refine_body(meshes, J, vox, info)
        for k in ("Hips", "Neck", "Head", "LeftArm", "LeftForeArm", "LeftHand", "LeftUpLeg", "LeftLeg", "LeftFoot"):
            if k in J:
                log(f"  {k:12s} {np.round(J[k], 3).tolist()}")
        G, FI, rolls = None, {}, {}
        info["fingers"] = {}
        if not a.no_fingers:
            G, FI, rolls, info["fingers"] = add_fingers(meshes, J, vox["H"], not a.no_symmetry and not general, a.fingers)
        if not general and os.environ.get("AUTORIG_ARMFIX", "1") != "0":
            refine_arms(meshes, J, vox["H"], not a.no_symmetry, skip=list(info.get("surface_arms") or ()) + [acc_side])
        if not general and info.get("detector") is None:
            raise_shoulders(J, vox["H"], acc_side)
        tune_shoulders = not general

    def save_joints(path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(joints={k: [float(x) for x in v] for k, v in J.items()},
                           xform=[list(r) for r in XFORM[0]], info=info, res=res, rotated=rotated),
                      f, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    stage("armature")
    ACC_MESHES[:] = meshes
    if tune_shoulders and a.skin == "voxel" and SHOULDER_TRIES and all(k in J for k in ("LeftArm", "RightArm")):
        # where the upper arm pivots decides how the armpit folds and is hard to see on the
        # mesh: rig with the shoulder joints a little further out along the upper arm too, and
        # keep the one whose arms swing down / up and bend at the elbow with the fewest torn edges
        def try_rig(f):
            Jt = dict(J)
            for s in ("Left", "Right"):
                if s != acc_side and s + "ForeArm" in Jt:
                    Jt[s + "Arm"] = np.asarray(J[s + "Arm"], float) + f * (np.asarray(J[s + "ForeArm"], float) - J[s + "Arm"])
            at = build_armature(Jt, vox["H"], rolls)
            nm, W = skin(meshes, at, vox, a.skin, a.falloff, Jt, G, FI, (GA, arm_masks), acc_side, write=False)
            c = arm_cost(meshes, nm, W, at.data.bones)
            drop_armature(at)
            return c, f, Jt, nm, W
        best = try_rig(0.0)
        for f in SHOULDER_TRIES:
            t = try_rig(f)
            if t[0] >= 0.97 * best[0]:
                break
            best = t
        log(f"shoulder joints {best[1]:.2f} of the upper arm further out: bent-arm stretch {best[0]}")
        J = best[2]
    arm = build_armature(J, vox["H"], rolls)

    if a.detect_only:  # GUI step 1: show the detected joints for editing, rig later with --joints
        rig_json = os.path.join(outdir, base + "_joints.json")
        save_joints(rig_json)
        if a.view:
            write_view(a.view, meshes + props + animal, arm, J=J, clips=False)
        log(f"joints detected: {len(J)} (rotated {rotated % 360} deg), rigging skipped")
        print("@@DONE " + json.dumps({"view": a.view, "rig": rig_json, "joints_only": True,
                                      "warnings": warns}), flush=True)
        return

    stage("skin")
    ACC_MESHES[:] = meshes
    names, Ws = skin(meshes, arm, vox, a.skin, a.falloff, J, G, FI, (GA, arm_masks), acc_side)
    animal_bones = 0
    if animal:
        try:
            arm_a, names_a, Ws_a = rig_animal(animal, res, a.falloff)
            join_armatures(arm, arm_a, animal)
            allnames = [b.name for b in arm.data.bones]
            col = {n: i for i, n in enumerate(allnames)}

            def widen(W, nm):
                out = np.zeros((len(W), len(allnames)), np.float32)
                out[:, [col[n] for n in nm]] = W
                return out
            Ws = [widen(W, names) for W in Ws] + [widen(W, names_a) for W in Ws_a]
            names = allnames
            meshes = meshes + animal
            animal_bones = len(names_a)
        except RigError as e:
            log(f"animal could not be rigged ({e}) -> kept as a static object")
            props = props + animal

    if a.chains or a.face or a.twist:
        if a.chains:
            names, Ws = autorig_extras.add_chain_bones(arm, meshes, names, Ws, J, vox["H"])
        if a.face:
            names, Ws = autorig_extras.add_face_bones(arm, meshes, names, Ws, J, vox["H"])
        if a.twist:
            names, Ws = autorig_extras.add_twist_bones(arm, meshes, names, Ws)
        write_weights(meshes, arm, names, Ws)
    for k, o in enumerate(meshes):  # skinned meshes in the order of the weights (GUI weight painting)
        o["autorig_skin"] = k

    stage("validate")
    report = validate(arm, meshes, Ws, vox["H"], outdir, base, not a.no_preview)

    rig_json = None
    if a.view:
        try:
            write_view(a.view, meshes + props, arm, names, Ws, J=J)
            rig_json = os.path.join(outdir, base + "_rig.json")
            save_joints(rig_json)
        except Exception as e:
            log(f"viewport data failed: {e}")
            a.view = None

    stage("export")
    clips = [k for k in (a.anims or "").split(",") if k in dict(CLIPS)] or (["test"] if a.test_anim else [])
    if clips:
        add_test_animation(arm, clips)
        log("test animations: " + ", ".join(dict(CLIPS)[k] for k in clips))
    a.test_anim = bool(clips)
    if a.in_place and clips:
        autorig_extras.make_in_place(arm)
    if a.preset == "unreal":
        autorig_extras.add_root_bone(arm)
    for o in props:  # static pieces follow the rig object, not a bone
        o.parent = arm
        o.matrix_parent_inverse = Matrix.Identity(4)
    files = export(arm, meshes + props, outdir, base, formats, a.test_anim)

    warnings, feats = anatomy_check(J, vox["H"], creature=general)
    acc_fn = None
    if acc_side:
        sg = 1 if acc_side == "Left" else -1
        acc_fn = lambda P: sg * (P[:, 0] - info["cx"]) > 0.1 * vox["H"]
    feats["off_skeleton"] = round(off_skeleton_mass(J, vox, acc_fn), 3)
    if feats["off_skeleton"] > OFF_SKELETON_MAX and info.get("detector") != "bust":
        warnings.append(f"{feats['off_skeleton'] * 100:.0f}% of the model is far from any bone: "
                        "a rider on an animal, a scene or a large prop rather than one character?")
    for wmsg in warnings:
        log("WARNING: " + wmsg)
    if warnings:  # deformation looked fine, but the skeleton itself is implausible
        report["deform_score"] = report["quality_score"]
        report["quality_score"] = round(min(report["quality_score"], 60.0 - 5 * (len(warnings) - 1)), 1)
    report.update(dict(warnings=warnings, proportions=feats, animal_bones=animal_bones))
    report.update(dict(input=a.input, outputs=files, skin_method=a.skin, voxel_res=res,
                       rotated_deg=rotated % 360, detection=info,
                       joints={k: [round(float(x), 5) for x in v] for k, v in J.items()},
                       seconds=round(time.time() - T0, 1)))
    rp = os.path.join(outdir, base + "_report.json")
    with open(rp, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("@@DONE " + json.dumps({"outputs": files, "preview": report.get("preview"), "report": rp, "view": a.view,
                                  "rig": rig_json, "score": report["quality_score"], "warnings": warnings}), flush=True)


def main():
    a = parse_args()
    autorig_extras.init(sys.modules[__name__])
    try:
        if a.make_sample:
            make_sample(os.path.abspath(a.make_sample), a.apose, a.sample_style)
        elif a.rigged:
            autorig_extras.tool(a)
        elif a.input and a.view_only:
            view_only(a)
        elif a.input:
            rig(a)
        else:
            raise RigError("nothing to do: give --input or --make-sample")
    except RigError as e:
        print(f"@@ERROR {e}", flush=True)
        sys.exit(1)
    except Exception as e:
        traceback.print_exc()
        print(f"@@ERROR internal error: {e}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
