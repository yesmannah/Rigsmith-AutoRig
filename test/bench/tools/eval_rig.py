"""Tool-neutral rig evaluation, run inside Blender:

    blender -b --factory-startup --python-exit-code 1 -P eval_rig.py -- <rigged file> <out.json> [render_dir]

Imports a rigged character made by any auto-rigger (AutoRig, AccuRIG, ...), finds the main body bones by
name, puts the skeleton in the same set of test poses (bone directions are set in world space, so every
tool gets exactly the same pose whatever its bone axes are) and measures how the skin deforms:

  stretch %   edges longer than 1.6x or shorter than 0.6x their rest length (tearing / crumpling)
  collapse %  triangles whose area shrank below 25% (pinched / collapsed joints)
  leak %      vertices far from the moving limb that still moved (weights bleeding into other parts)
  follow      how far hand / foot vertices are from where the hand / foot bone takes them (under-weighting)
  unweighted  vertices with no weight on any bone (they never move)

All lengths are relative to the character's height.  Optionally renders every pose for a blind review.
"""
import bpy, bmesh, sys, os, json, math, re
import numpy as np
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
SRC, OUT = argv[0], argv[1]
RENDER = os.path.abspath(argv[2]) if len(argv) > 2 else None


# ------------------------------------------------------------------ import
def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def load(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path, automatic_bone_orientation=False)
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".dae":
        bpy.ops.wm.collada_import(filepath=path)
    else:
        raise SystemExit("unsupported " + ext)


clear()
load(SRC)
arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
if not arms:
    raise SystemExit("no armature")
arm = max(arms, key=lambda a: len(a.data.bones))
meshes = [o for o in bpy.data.objects if o.type == "MESH" and any(
    m.type == "ARMATURE" and m.object == arm for m in o.modifiers)]
if not meshes:
    raise SystemExit("no skinned mesh")
for o in bpy.data.objects:  # drop shape keys / other modifiers' animation influence
    if o.animation_data:
        o.animation_data_clear()
if arm.animation_data:
    arm.animation_data_clear()
bpy.context.scene.frame_set(0)
for pb in arm.pose.bones:
    pb.matrix_basis = Matrix()

# ------------------------------------------------------------------ bone map
def norm_name(n):
    n = n.split(":")[-1]
    n = re.sub(r"^(cc_base_|rl_|bip0?1_?|def[-_]|mixamorig_?)", "", n, flags=re.I)
    return n


def side_of(n):
    s = n.lower()
    if re.search(r"(^|[_\.\s-])l([_\.\s-]|$)|^left|left", s):
        return "L"
    if re.search(r"(^|[_\.\s-])r([_\.\s-]|$)|^right|right", s):
        return "R"
    return None


def core(n):
    s = norm_name(n).lower()
    s = re.sub(r"left|right", "", s)
    s = re.sub(r"(^|[_\.\s-])[lr](?=[_\.\s-]|$)", "", s)
    return re.sub(r"[_\.\s-]", "", s)


BAD = ("twist", "roll", "share", "bend", "ik", "pole", "target", "helper", "end", "nub", "jiggle", "breast")
KINDS = {
    "upperarm": ("arm", "upperarm", "uparm"),
    "forearm": ("forearm", "lowerarm", "elbow"),
    "hand": ("hand", "wrist"),
    "thigh": ("upleg", "thigh", "upperleg"),
    "calf": ("leg", "calf", "lowerleg", "shin", "knee"),
    "foot": ("foot", "ankle"),
    "toe": ("toebase", "toe", "toes", "ball"),
}
bones = arm.data.bones
M = {}
for b in bones:
    if any(k in b.name.lower() for k in BAD):
        continue
    c, s = core(b.name), side_of(norm_name(b.name))
    if s:
        for kind, keys in KINDS.items():
            if c in keys and (s + kind) not in M:
                M[s + kind] = b.name
    else:
        if c in ("head",) and "head" not in M:
            M["head"] = b.name
        if c in ("neck", "neck1", "necktwist01", "neck01") and "neck" not in M:
            M["neck"] = b.name
        if c in ("hips", "hip", "pelvis", "root") and "hips" not in M:
            M["hips"] = b.name
spines = [b.name for b in bones if re.match(r"(spine|waist|chest|torso)", core(b.name)) and
          not any(k in b.name.lower() for k in BAD)]
need = [s + k for s in "LR" for k in ("upperarm", "forearm", "hand", "thigh", "calf", "foot")] + ["head"]
miss = [k for k in need if k not in M]
if miss:
    raise SystemExit("bones not found: %s (bones: %s)" % (miss, [b.name for b in bones][:80]))
if not spines:
    raise SystemExit("no spine bones")


def depth(n):
    d, b = 0, bones[n]
    while b.parent:
        d, b = d + 1, b.parent
    return d


spines.sort(key=depth)
M["spine_low"], M["chest"] = spines[0], spines[-1] if len(spines) > 1 else spines[0]

# ------------------------------------------------------------------ frames
AW = arm.matrix_world.copy()
AW3 = AW.to_3x3().normalized()


def head_w(name):
    return np.array(AW @ arm.pose.bones[name].head)


def mesh_world(posed):
    arm.data.pose_position = "POSE" if posed else "REST"
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    out = []
    for o in meshes:
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        V = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        W = np.array(o.matrix_world)
        out.append(V @ W[:3, :3].T + W[:3, 3])
        e.to_mesh_clear()
    return out


topo = []
for o in meshes:
    me = o.data
    E = np.empty(len(me.edges) * 2, np.int64)
    me.edges.foreach_get("vertices", E)
    me.calc_loop_triangles()
    T = np.empty(len(me.loop_triangles) * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", T)
    topo.append((E.reshape(-1, 2), T.reshape(-1, 3)))

REST = mesh_world(False)
# one vertex numbering over all meshes, and the edges between vertices
_off = np.cumsum([0] + [len(v) for v in REST])
EDGES = np.vstack([E + o for (E, _), o in zip(topo, _off[:-1])])
allV = np.vstack(REST)
zmin, zmax = float(allV[:, 2].min()), float(allV[:, 2].max())
H = zmax - zmin
for p in arm.pose.bones:
    p.matrix_basis = Matrix()
bpy.context.view_layer.update()

# character frame: up = +Z, lateral sign from the bone positions, forward from foot -> toe
lat = {s: (1.0 if head_w(M[s + "upperarm"])[0] > head_w(M["head"])[0] else -1.0) for s in "LR"}
if lat["L"] == lat["R"]:
    lat = {"L": 1.0, "R": -1.0}
# forward from the mesh alone (the same for every tool): the feet stick out to the front of the shins
cx = float(np.median(allV[:, 0]))
feet = allV[allV[:, 2] < zmin + 0.03 * H]
shins = allV[(allV[:, 2] > zmin + 0.12 * H) & (allV[:, 2] < zmin + 0.2 * H) & (np.abs(allV[:, 0] - cx) < 0.2 * H)]
fwd_y = float(np.median(feet[:, 1]) - np.median(shins[:, 1])) if len(feet) and len(shins) else 0.0
if abs(fwd_y) < 0.005 * H:  # unclear (no real feet): use the toe bones
    fwd_y = sum(head_w(M[s + "toe"])[1] - head_w(M[s + "foot"])[1] for s in "LR" if (s + "toe") in M)
FWD = np.array([0.0, 1.0 if fwd_y > 0 else -1.0, 0.0])
UP = np.array([0.0, 0.0, 1.0])


def d(s, x=0.0, f=0.0, z=0.0):
    v = np.array([lat[s] * x, 0, 0]) + FWD * f + UP * z
    return v / np.linalg.norm(v)


AIM_ERR = []
_DUMP = {}
CHILD = {"upperarm": "forearm", "forearm": "hand", "thigh": "calf", "calf": "foot"}


def aim(key, target):
    """turn bone `key` (about its head, in world space) so that it points from its head to the next joint
    along `target`"""
    s, kind = key[0], key[1:]
    pb = arm.pose.bones[M[key]]
    h, c = head_w(M[key]), head_w(M[s + CHILD[kind]])
    cur = (c - h) / (np.linalg.norm(c - h) + 1e-12)
    R_w = Vector(cur).rotation_difference(Vector(target)).to_matrix()
    turn(pb, R_w)
    h, c = head_w(M[key]), head_w(M[s + CHILD[kind]])
    got = (c - h) / (np.linalg.norm(c - h) + 1e-12)
    AIM_ERR.append(math.degrees(math.acos(max(-1.0, min(1.0, float(got @ np.asarray(target)))))))


def turn(pb, R_w):
    R_a = AW3.inverted() @ R_w @ AW3  # world rotation -> armature space
    hd = pb.head.copy() if False else (pb.matrix.to_translation())
    T = Matrix.Translation(hd) @ R_a.to_4x4() @ Matrix.Translation(-hd)
    pb.matrix = T @ pb.matrix
    bpy.context.view_layer.update()


def spin(key, axis, deg):
    from mathutils import Quaternion
    turn(arm.pose.bones[M[key]], Quaternion(Vector(axis), math.radians(deg)).to_matrix())


def lat_axis():
    return np.array([1.0, 0, 0])


POSES = {
    "arms_down": lambda: [aim(s + "upperarm", d(s, 0.34, 0.05, -0.94)) or aim(s + "forearm", d(s, 0.3, 0.1, -0.95))
                          for s in "LR"],
    "arms_up": lambda: [aim(s + "upperarm", d(s, 0.3, 0.05, 0.95)) or aim(s + "forearm", d(s, 0.25, 0.05, 0.97))
                        for s in "LR"],
    "elbow_curl": lambda: [aim(s + "upperarm", d(s, 0.15, 0.05, -0.99)) or aim(s + "forearm", d(s, 0.1, 0.87, 0.5))
                           for s in "LR"],
    "sit": lambda: [aim(s + "thigh", d(s, 0.1, 1.0, 0.0)) or aim(s + "calf", d(s, 0.05, 0.0, -1.0)) for s in "LR"],
    "squat": lambda: [aim(s + "thigh", d(s, 0.35, 0.9, 0.25)) or aim(s + "calf", d(s, 0.15, -0.55, -0.82))
                      for s in "LR"],
    "torso": lambda: [spin("spine_low", np.cross(UP, FWD), 25), spin("chest", np.cross(UP, FWD), 15),
                      spin("chest", UP, 35), spin("head", UP, 50)],
}
ARM_POSES = ("arms_down", "arms_up", "elbow_curl")
LEG_POSES = ("sit", "squat")


def reset():
    arm.data.pose_position = "POSE"  # in REST the pose bones report rest positions and aim() would miss
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix()
    bpy.context.view_layer.update()


# ------------------------------------------------------------------ measures
def tri_area(V, T):
    return 0.5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)


def measure(name):
    P = mesh_world(True)
    ne = nbad = nt = ncol = 0
    tarea = atot = 0.0  # rest-pose surface area of triangles with a torn / crushed edge
    for (E, T), A, B in zip(topo, REST, P):
        la = np.linalg.norm(A[E[:, 0]] - A[E[:, 1]], axis=1)
        lb = np.linalg.norm(B[E[:, 0]] - B[E[:, 1]], axis=1)
        ok = la > 1e-6 * H
        r = lb[ok] / la[ok]
        ne += ok.sum()
        nbad += int(((r < 0.6) | (r > 1.6)).sum())
        aa, ab = tri_area(A, T), tri_area(B, T)
        # per triangle: worst edge ratio over its three edges
        tr = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            l0 = np.linalg.norm(A[T[:, i]] - A[T[:, j]], axis=1)
            l1 = np.linalg.norm(B[T[:, i]] - B[T[:, j]], axis=1)
            tr.append(np.where(l0 > 1e-6 * H, l1 / np.maximum(l0, 1e-12), 1.0))
        tr = np.array(tr)
        torn = (tr.max(0) > 1.6) | (tr.min(0) < 0.6)
        tarea += float(aa[torn].sum())
        if os.environ.get("EVAL_DUMP"):  # debugging: where the torn triangles are (rest positions)
            _DUMP.setdefault(name, []).append((A[T].mean(1)[torn], aa[torn], tr.max(0)[torn], tr.min(0)[torn]))
        atot += float(aa.sum())
        ok = aa > 1e-9 * H * H
        nt += ok.sum()
        ncol += int((ab[ok] / aa[ok] < 0.25).sum())
    A, B = np.vstack(REST), np.vstack(P)
    mv = np.linalg.norm(B - A, axis=1) / H
    # leakage: parts that should stay still (by the body part each vertex lies closest to)
    if name in ARM_POSES:
        still = (PART == 2) & (A[:, 2] < MID_THIGH)  # legs below mid-thigh
    elif name in LEG_POSES:
        still = (PART == 1) | (PART == 3)  # arms and head
    else:
        still = (PART == 2) & (A[:, 2] < KNEE_Z)  # shins and feet
    leak = float((mv[still] > 0.01).mean() * 100) if still.any() else 0.0
    # follow: hand / foot vertices vs the rigid motion of the hand / foot bone
    errs = []
    for s in "LR":
        for kind, parent in (("hand", "forearm"), ("foot", "calf")):
            if name in ARM_POSES and kind != "hand" or name in LEG_POSES and kind != "foot" or name == "torso":
                continue
            pb = arm.pose.bones[M[s + kind]]
            Mw = np.array(AW @ pb.matrix @ pb.bone.matrix_local.inverted() @ AW.inverted())
            hpos = np.array(AW @ pb.bone.head_local)
            ppos = np.array(AW @ arm.pose.bones[M[s + parent]].bone.head_local)
            ax = (hpos - ppos) / np.linalg.norm(hpos - ppos)
            t = (A - hpos) @ ax
            rad = np.linalg.norm((A - hpos) - np.outer(t, ax), axis=1)
            sel = (t > 0.03 * H) & (t < 0.12 * H) & (rad < 0.06 * H)
            if kind == "foot":
                sel = (A[:, 2] < hpos[2] - 0.01 * H) & (np.linalg.norm((A - hpos)[:, :2], axis=1) < 0.12 * H)
            sel = connected(sel, hpos + ax * 0.05 * H if kind == "hand" else hpos - UP * 0.03 * H)
            if sel.sum() < 5:
                continue
            exp = A[sel] @ Mw[:3, :3].T + Mw[:3, 3]
            errs.append(float(np.median(np.linalg.norm(B[sel] - exp, axis=1)) / H * 100))
    # where the hands / feet ended up (height over the floor, % of H): shows whether the pose really happened
    tips = {}
    for s in "LR":
        for kind in ("hand", "foot"):
            pb = arm.pose.bones[M[s + kind]]
            tips[s + kind] = round(float(((AW @ pb.head)[2] - zmin) / H * 100), 1)
    return dict(stretch=round(nbad / max(ne, 1) * 100, 3), collapse=round(ncol / max(nt, 1) * 100, 3),
                torn=round(float(tarea / max(atot, 1e-12) * 100), 3),
                leak=round(leak, 2), follow=round(float(np.mean(errs)), 3) if errs else None, tips=tips)


def connected(sel, seed):
    """keep only the selected vertices joined (through selected vertices) to the one nearest seed, so a hand
    resting on the thigh does not pick up thigh vertices"""
    idx = np.nonzero(sel)[0]
    if len(idx) == 0:
        return sel
    A = np.vstack(REST)
    start = idx[np.argmin(np.linalg.norm(A[idx] - seed, axis=1))]
    E = EDGES[sel[EDGES[:, 0]] & sel[EDGES[:, 1]]]
    adj = {}
    for a, b in E:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen, todo = {start}, [start]
    while todo:
        for n in adj.get(todo.pop(), ()):
            if n not in seen:
                seen.add(n)
                todo.append(n)
    out = np.zeros_like(sel)
    out[list(seen)] = True
    return out


def body_parts():
    """0 torso, 1 arms, 2 legs, 3 head: the skeleton segment each rest vertex is closest to"""
    A = np.vstack(REST)
    segs, kind = [], []
    for s in "LR":
        hand = head_w(M[s + "hand"])
        fa = head_w(M[s + "forearm"])
        for a, b in ((M[s + "upperarm"], M[s + "forearm"]), (M[s + "forearm"], M[s + "hand"])):
            segs.append((head_w(a), head_w(b)))
            kind.append(1)
        segs.append((hand, hand + (hand - fa) / np.linalg.norm(hand - fa) * 0.09 * H))
        kind.append(1)
        foot = head_w(M[s + "foot"])
        toe = head_w(M[s + "toe"]) if (s + "toe") in M else foot + FWD * 0.08 * H - UP * 0.04 * H
        for a, b in ((head_w(M[s + "thigh"]), head_w(M[s + "calf"])), (head_w(M[s + "calf"]), foot), (foot, toe)):
            segs.append((a, b))
            kind.append(2)
    hips = head_w(M["hips"]) if "hips" in M else head_w(M["spine_low"])
    neck = head_w(M["neck"]) if "neck" in M else head_w(M["head"])
    for a, b in ((hips, head_w(M["spine_low"])), (head_w(M["spine_low"]), head_w(M["chest"])), (head_w(M["chest"]), neck)):
        segs.append((a, b))
        kind.append(0)
    for s in "LR":  # chest to shoulder
        segs.append((head_w(M["chest"]), head_w(M[s + "upperarm"])))
        kind.append(0)
    hd = head_w(M["head"])
    segs.append((neck, hd))
    kind.append(3)
    segs.append((hd, hd + UP * 0.12 * H))
    kind.append(3)
    best = np.full(len(A), np.inf)
    part = np.zeros(len(A), int)
    for (a, b), k in zip(segs, kind):
        d_ = b - a
        t = np.clip(((A - a) @ d_) / max(float(d_ @ d_), 1e-12), 0, 1)
        dist = np.linalg.norm(A - (a + np.outer(t, d_)), axis=1)
        m = dist < best
        best[m], part[m] = dist[m], k
    return part


def unweighted():
    names = {b.name for b in bones if b.use_deform}
    n = tot = 0
    for o in meshes:
        gi = {g.index for g in o.vertex_groups if g.name in names}
        for v in o.data.vertices:
            tot += 1
            if sum(g.weight for g in v.groups if g.group in gi) < 1e-4:
                n += 1
    return round(n / max(tot, 1) * 100, 3)


# ------------------------------------------------------------------ render
def setup_render():
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "SINGLE"
    sc.display.shading.single_color = (0.8, 0.75, 0.7)
    sc.display.shading.show_cavity = True
    sc.render.resolution_x = sc.render.resolution_y = 420
    sc.render.film_transparent = False
    sc.world = bpy.data.worlds.new("w") if not sc.world else sc.world
    sc.display.shading.background_type = "VIEWPORT"
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = H * 1.55
    ctr = allV.mean(0)
    ctr[2] = zmin + H * 0.56
    # three-quarter front view
    yaw = math.radians(30)
    dirv = np.array([math.sin(yaw), 0, 0]) + FWD * math.cos(yaw)
    pos = ctr + dirv * H * 3 + UP * H * 0.25
    cam.location = Vector(pos)
    cam.rotation_euler = (Vector(ctr) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    for o in bpy.data.objects:
        if o.type == "ARMATURE":
            o.hide_render = True


PART = body_parts()
MID_THIGH = 0.5 * (head_w(M["Lthigh"])[2] + head_w(M["Lcalf"])[2])
KNEE_Z = head_w(M["Lcalf"])[2]
res = {"file": SRC, "bones": len(bones), "map": M, "height": H,
       "verts": int(sum(len(o.data.vertices) for o in meshes)), "unweighted": unweighted(), "poses": {}}
if RENDER:
    os.makedirs(RENDER, exist_ok=True)
    setup_render()
for name, fn in POSES.items():
    reset()
    AIM_ERR.clear()
    fn()
    res["poses"][name] = measure(name)
    res["poses"][name]["aim_err"] = round(max(AIM_ERR), 1) if AIM_ERR else 0.0
    if RENDER:
        arm.data.pose_position = "POSE"
        bpy.context.scene.render.filepath = os.path.join(RENDER, name + ".png")
        bpy.ops.render.render(write_still=True)
ps = res["poses"].values()
res["mean"] = {k: round(float(np.mean([p[k] for p in ps if p[k] is not None] or [0])), 3)
               for k in ("stretch", "collapse", "torn", "leak", "follow")}
json.dump(res, open(OUT, "w"), indent=1)
if os.environ.get("EVAL_DUMP"):
    np.savez(os.environ["EVAL_DUMP"], H=H, zmin=zmin, cx=cx, fwd=FWD,
             J=np.array([head_w(M[k]) for k in ("Lthigh", "Rthigh", "Lcalf", "Rcalf", "hips")]),
             **{f"{n}_{k}": np.concatenate([x[i] for x in v]) for n, v in _DUMP.items() for i, k in enumerate(("c", "a", "mx", "mn"))})
print("@@EVAL", json.dumps(res["mean"]), "unweighted", res["unweighted"])
