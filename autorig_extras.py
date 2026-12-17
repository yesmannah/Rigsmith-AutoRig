"""
Rigsmith AutoRig extras - runs INSIDE Blender, used by autorig_core.py.

  * optional rig parts: twist bones (upper arm / forearm), face bones (jaw, eyes),
    chain bones for hanging parts (long hair, ponytail, cape, tail)
  * export options: Unreal root bone (root motion on 'root'), in-place animations
  * tools on a finished rig (.blend written by a rig run):
      --retarget anim.fbx   copy an animation (Mixamo / BVH / UE mannequin / Rigsmith AutoRig names) onto the rig
      --set-weights w.npz   replace the skin weights (painted in the GUI)
      re-export with other options (preset, in-place)
"""
import math
import os
import re
import json

import numpy as np
import bpy
from mathutils import Matrix, Vector

core = None  # the autorig_core module (set by init)


def init(mod):
    global core
    core = mod


def _log(m):
    core.log(m)


def _ss(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _all_verts(meshes):
    Vs = [core.mesh_verts(o) for o in meshes]
    return Vs, (np.concatenate(Vs) if Vs else np.zeros((0, 3)))


def _edit(arm):
    bpy.context.view_layer.objects.active = arm
    for o in bpy.context.selected_objects:
        o.select_set(False)
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    return arm.data.edit_bones


def _object_mode():
    bpy.ops.object.mode_set(mode="OBJECT")


def _add_columns(names, Ws, new):
    names = list(names) + list(new)
    Ws = [np.hstack([W, np.zeros((len(W), len(new)), W.dtype)]) for W in Ws]
    return names, Ws


# ============================================================== twist bones
# (bone, host bone, driver bone, factor): the twist bone turns about its own axis by
# factor x the driver's twist. ForeArmTwist takes part of the wrist twist, so the forearm
# does not collapse ("candy wrapper") when the hand turns; ArmTwist holds back the twist
# of the upper arm near the shoulder.
TWIST = (("ForeArmTwist", "ForeArm", "Hand", 0.6), ("ArmTwist", "Arm", "Arm", -1.0))


def add_twist_bones(arm, meshes, names, Ws):
    want = [(s, tw, host, drv, fac) for s in ("Left", "Right") for tw, host, drv, fac in TWIST
            if s + host in arm.data.bones and s + drv in arm.data.bones]
    if not want:
        return names, Ws
    eb = _edit(arm)
    seg = {}
    for s, tw, host, drv, fac in want:
        h = eb[s + host]
        a, c = h.head.copy(), h.tail.copy()
        b = eb.new(s + tw)
        if tw == "ForeArmTwist":
            b.head, b.tail = a.lerp(c, 0.5), a.lerp(c, 0.95)
        else:
            b.head, b.tail = a.lerp(c, 0.05), a.lerp(c, 0.5)
        b.roll = h.roll  # same line, same roll: same axes as the host
        b.parent = h
        b.use_connect = False
        seg[s + tw] = (np.array(a), np.array(c), s + host)
    _object_mode()
    for s, tw, host, drv, fac in want:
        pb = arm.pose.bones[s + tw]
        c = pb.constraints.new("COPY_ROTATION")
        c.name = "AutoRig twist"
        c.target, c.subtarget = arm, s + drv
        c.use_x = c.use_z = False
        c.use_y = True
        c.invert_y = fac < 0
        c.euler_order = "YZX"  # twist about the bone axis is the innermost rotation
        c.target_space = c.owner_space = "LOCAL"
        c.influence = abs(fac)
    # weights: the host's weight moves to the twist bone along the bone
    new = [s + tw for s, tw, *_ in want]
    names, Ws = _add_columns(names, Ws, new)
    col = {n: i for i, n in enumerate(names)}
    for o, W in zip(meshes, Ws):
        V = core.mesh_verts(o)
        for nm in new:
            a, c, host = seg[nm]
            L2 = float((c - a) @ (c - a)) or 1e-9
            t = np.clip((V - a) @ (c - a) / L2, -1, 2)
            f = _ss((t - 0.1) / 0.8) if nm.endswith("ForeArmTwist") else 1 - _ss(t / 0.75)
            hi, ti = col[host], col[nm]
            W[:, ti] = W[:, hi] * f
            W[:, hi] -= W[:, ti]
    Ws = [core.prune_weights(W) for W in Ws]
    _log(f"twist bones: {', '.join(new)}")
    return names, Ws


# ============================================================== face bones
def add_face_bones(arm, meshes, names, Ws, J, H):
    """Jaw, LeftEye, RightEye (Unity Humanoid optional bones). Separate eyeball pieces get
    their eye bone; the lower face (below the mouth line, front half) is shared with the jaw."""
    if "Head" not in names or "Head" not in J or "HeadTop" not in J:
        return names, Ws
    Vs, V = _all_verts(meshes)
    Wall = np.concatenate(Ws)
    col = {n: i for i, n in enumerate(names)}
    hb, ht = np.asarray(J["Head"], float), np.asarray(J["HeadTop"], float)
    hh = float(ht[2] - hb[2])
    if hh <= 0:
        return names, Ws
    head = Wall[:, col["Head"]] > 0.5
    band = V[head & (V[:, 2] > hb[2] + 0.2 * hh) & (V[:, 2] < hb[2] + 0.65 * hh)]
    if len(band) < 30:
        _log("face bones skipped: the head has too few vertices")
        return names, Ws
    cx = float(hb[0])
    yf = float(band[:, 1].min())
    # skull depth from the face to the skull base x 2 (hair buns / ponytails behind do not count)
    depth = 2 * float(hb[1] - yf) if hb[1] - yf > 0.05 * hh else float(band[:, 1].max() - yf)
    depth = max(depth, 1e-4)
    front = band[band[:, 1] < yf + 0.5 * depth]
    width = max(float(front[:, 0].max() - front[:, 0].min()) if len(front) > 10 else 0.0, 0.3 * hh, 1e-4)

    neck = Wall[:, col["Neck"]] if "Neck" in col else np.zeros(len(V))
    face = (head | (neck > 0.3)) & (V[:, 1] < yf + 0.2 * depth) & (V[:, 2] > hb[2] - 0.45 * hh) & (V[:, 2] < hb[2] + 0.1 * hh)
    zchin = float(V[face, 2].min()) if face.any() else hb[2] - 0.15 * hh

    # eyeballs: small separate pieces in the upper front of the head, a mirrored pair
    G = core.mesh_graph(meshes, H)
    lab = core.components(len(G["U"]), G["E"])
    Wn = np.zeros(len(G["U"]))
    np.maximum.at(Wn, G["rep"], Wall[:, col["Head"]])
    eyes = {}
    cands = []
    for c in np.unique(lab):
        ids = np.nonzero(lab == c)[0]
        if len(ids) < 8 or len(ids) > 0.05 * len(G["U"]) or Wn[ids].min() < 0.5:
            continue
        P = G["U"][ids]
        lo, hi = P.min(0), P.max(0)
        size = float(np.linalg.norm(hi - lo))
        ctr = (lo + hi) / 2
        if (0.04 * width < size < 0.45 * width and ctr[1] < yf + 0.5 * depth
                and hb[2] + 0.15 * hh < ctr[2] < hb[2] + 0.8 * hh and abs(ctr[0] - cx) > 0.06 * width):
            cands.append((c, ctr, size, ids))
    best = None
    for c1, p1, s1, i1 in cands:
        if p1[0] <= cx:
            continue
        for c2, p2, s2, i2 in cands:
            if p2[0] >= cx:
                continue
            if abs((p1[0] - cx) + (p2[0] - cx)) < 0.12 * width and abs(p1[2] - p2[2]) < 0.08 * hh \
                    and abs(p1[1] - p2[1]) < 0.15 * depth and 0.6 < s1 / s2 < 1.6:
                score = s1 + s2
                if best is None or score > best[0]:
                    best = (score, (p1, s1, i1), (p2, s2, i2))
    if best:
        eyes = {"LeftEye": best[1], "RightEye": best[2]}  # character's left = +X
        _log("face: eyeballs found as separate pieces")
    else:
        ez = zchin + 0.42 * (ht[2] - zchin)  # about halfway between the chin and the top of the head
        for nm, sg in (("LeftEye", 1), ("RightEye", -1)):
            eyes[nm] = (np.array([cx + sg * 0.17 * width, yf + 0.18 * depth, ez]), 0.12 * width, None)

    # jaw: pivot below the ears, tip at the chin
    zm = float(hb[2] + 0.06 * hh)  # mouth line
    pivot = np.array([cx, yf + 0.4 * depth, hb[2] + 0.06 * hh])  # just in front of the ears
    chin = np.array([cx, yf + 0.06 * depth, zchin + 0.03 * hh])

    eb = _edit(arm)
    hbone = eb["Head"]
    b = eb.new("Jaw")
    b.head, b.tail = Vector(pivot), Vector(chin)
    b.parent = hbone
    b.align_roll(Vector((1, 0, 0)))
    for nm, (p, sz, _) in eyes.items():
        b = eb.new(nm)
        b.head = Vector(p)
        b.tail = Vector(p) + Vector((0, -max(sz, 0.05 * width), 0))
        b.parent = hbone
        b.align_roll(Vector((0, 0, 1)))
    _object_mode()

    names, Ws = _add_columns(names, Ws, ["Jaw", "LeftEye", "RightEye"])
    col = {n: i for i, n in enumerate(names)}
    off = 0
    for o, W in zip(meshes, Ws):
        n = len(W)
        P = V[off:off + n]
        f = _ss((zm - P[:, 2]) / (0.12 * hh)) * _ss((yf + 0.5 * depth - P[:, 1]) / (0.2 * depth)) \
            * (P[:, 2] > zchin - 0.03 * hh)
        for src in ("Head", "Neck"):
            if src in col:
                take = W[:, col[src]] * f * (1.0 if src == "Head" else 0.6)
                W[:, col["Jaw"]] += take
                W[:, col[src]] -= take
        for nm, (_, _, ids) in eyes.items():
            if ids is None:
                continue
            on = np.isin(G["rep"][off:off + n], ids)
            W[on] = 0
            W[on, col[nm]] = 1
        off += n
    Ws = [core.prune_weights(W) for W in Ws]
    _log(f"face bones: Jaw, LeftEye, RightEye (chin {zchin:.3f}, mouth {zm:.3f})")
    return names, Ws


# ============================================================== chain bones
TRUNK = ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head")


def add_chain_bones(arm, meshes, names, Ws, J, H):
    """Hanging parts behind or below the body (long hair, ponytail, cape, tail) get a chain of
    bones from where they attach down to their end, so they can be posed or given physics in the
    engine. Found as connected surface regions far from every body bone, hanging from the trunk
    or head, behind the body (skirts and sleeves around the limbs are left alone)."""
    if "Hips" not in J:
        return names, Ws
    Vs, V = _all_verts(meshes)
    Wall = np.concatenate(Ws)
    G = core.mesh_graph(meshes, H)
    U, rep = G["U"], G["rep"]
    bones = [b for b in arm.data.bones if not core.is_finger(b.name)]
    d = np.full(len(U), np.inf)
    for b in bones:
        d = np.minimum(d, core.seg_dist(U, np.array(b.head_local), np.array(b.tail_local)))
    col = {n: i for i, n in enumerate(names)}
    top = np.argmax(Wall, 1)
    trunk_ids = [col[n] for n in TRUNK if n in col]
    Wn_tr = np.zeros(len(U))
    np.maximum.at(Wn_tr, rep, np.isin(top, trunk_ids).astype(float))
    hips = np.asarray(J["Hips"], float)
    back_y = max(float(np.asarray(J[n], float)[1]) for n in ("Hips", "Spine1", "Spine2", "Neck") if n in J)
    far = (d > 0.075 * H) & (Wn_tr > 0) & (U[:, 2] > hips[2] - 0.35 * H)
    if far.sum() < 20:
        return names, Ws
    ids = np.nonzero(far)[0]
    loc = np.full(len(U), -1)
    loc[ids] = np.arange(len(ids))
    m = (loc[G["E"][:, 0]] >= 0) & (loc[G["E"][:, 1]] >= 0)
    lab = core.components(len(ids), loc[G["E"][m]])
    sw = float(abs(np.asarray(J.get("LeftArm", hips + [0.1 * H, 0, 0]))[0] - np.asarray(J.get("RightArm", hips - [0.1 * H, 0, 0]))[0]))
    chains = []
    for c in np.unique(lab):
        sel = ids[lab == c]
        P = U[sel]
        lo, hi = P.min(0), P.max(0)
        ext = float(hi[2] - lo[2])
        ctr = P.mean(0)
        if len(sel) < max(20, 0.004 * len(U)) or ext < 0.12 * H:
            continue
        if ctr[1] < back_y + 0.01 * H or (hi[0] - lo[0]) > 0.9 * max(sw, 0.2 * H):
            continue  # not behind the body, or wraps around it (skirt)
        chains.append((ext, sel))
    if not chains:
        _log("chain bones: no hanging hair / cape / tail found")
        return names, Ws
    chains.sort(key=lambda t: -t[0])
    chains = chains[:4]
    eb = _edit(arm)
    made = []
    plan = []
    for k, (ext, sel) in enumerate(chains):
        P = U[sel]
        ztop, zbot = float(P[:, 2].max()), float(P[:, 2].min())
        nb = int(np.clip(round(ext / (0.09 * H)), 2, 6))
        zs = np.linspace(ztop, zbot, nb + 1)
        pts = []
        for z in zs:
            near = np.abs(P[:, 2] - z) < max(0.5 * ext / nb, 0.01 * H)
            pts.append(P[near].mean(0) if near.any() else P.mean(0))
        top_v = sel[P[:, 2] > ztop - 0.08 * ext]
        vtx = np.isin(rep, top_v)
        anc_w = Wall[vtx].sum(0) if vtx.any() else Wall.sum(0)
        anchor = max((n for n in TRUNK if n in col), key=lambda n: anc_w[col[n]])
        kind = "Hair" if anchor in ("Head", "Neck") else ("Tail" if anchor in ("Hips", "Spine") and ztop < hips[2] + 0.1 * H else "Cape")
        tag = kind + ("" if len(chains) == 1 else chr(ord("A") + k))
        parent = eb[anchor]
        bn = []
        for j in range(nb):
            b = eb.new(f"{tag}_{j + 1}")
            b.head, b.tail = Vector(pts[j]), Vector(pts[j + 1])
            if (b.tail - b.head).length < 1e-4 * H:
                b.tail = b.head + Vector((0, 0, -0.02 * H))
            b.parent = parent
            b.use_connect = j > 0
            b.align_roll(Vector((0, -1, 0)))
            parent = b
            bn.append(b.name)
        made += bn
        plan.append((sel, np.array(pts), bn, ztop, ext))
    _object_mode()
    names, Ws = _add_columns(names, Ws, made)
    col = {n: i for i, n in enumerate(names)}
    off = 0
    for o, W in zip(meshes, Ws):
        n = len(W)
        r = rep[off:off + n]
        Pv = V[off:off + n]
        for sel, pts, bn, ztop, ext in plan:
            on = np.isin(r, sel)
            if not on.any():
                continue
            s = np.clip((ztop - Pv[on, 2]) / max(ext, 1e-6), 0, 1) * len(bn)
            k = np.minimum(np.floor(s).astype(int), len(bn) - 1)
            fr = s - k
            C = np.zeros((on.sum(), len(names)), W.dtype)
            rows = np.arange(len(k))
            C[rows, [col[bn[i]] for i in k]] += 1 - 0.5 * fr * (k < len(bn) - 1)
            nxt = np.minimum(k + 1, len(bn) - 1)
            C[rows, [col[bn[i]] for i in nxt]] += 0.5 * fr * (k < len(bn) - 1)
            a = _ss(s / 0.6)[:, None]  # near the root: blend with the body weights (no seam)
            W[on] = W[on] * (1 - a) + C * a
        off += n
    Ws = [core.prune_weights(W) for W in Ws]
    _log("chain bones: " + ", ".join(f"{b[2][0].rsplit('_', 1)[0]} x{len(b[2])}" for b in plan))
    return names, Ws


# ============================================================== export options
def _hips_loc_curves(act):
    fcs = [act.fcurves.find('pose.bones["Hips"].location', index=i) for i in range(3)]
    return fcs if all(fcs) else None


def _rewrite(fc, frames, vals):
    fc.keyframe_points.clear()
    fc.keyframe_points.add(len(frames))
    co = np.empty(2 * len(frames), np.float32)
    co[0::2], co[1::2] = frames, vals
    fc.keyframe_points.foreach_set("co", co)
    fc.keyframe_points.foreach_set("interpolation", [1] * len(frames))
    fc.update()


def _travel(arm, act):
    """frames, hips world offset per frame, the travel part of it (along the overall direction)"""
    fcs = _hips_loc_curves(act)
    if fcs is None:
        return None
    hips = arm.data.bones["Hips"]
    M = np.array(hips.matrix_local.to_3x3())
    frames = np.array(sorted({kp.co[0] for fc in fcs for kp in fc.keyframe_points}), np.float32)
    if len(frames) < 2:
        return None
    L = np.array([[fc.evaluate(f) for fc in fcs] for f in frames])
    Dw = L @ M.T
    net = Dw[-1, :2] - Dw[0, :2]
    if np.linalg.norm(net) < 1e-4 * max(arm.dimensions.z, 1.0):
        return frames, fcs, M, Dw, np.zeros_like(Dw)
    u = net / np.linalg.norm(net)
    along = (Dw[:, :2] - Dw[0, :2]) @ u
    T = np.zeros_like(Dw)
    T[:, :2] = along[:, None] * u[None, :]
    return frames, fcs, M, Dw, T


def make_in_place(arm):
    """removes the travel (root motion) from every animation; sway and bounce stay"""
    n = 0
    for act in bpy.data.actions:
        r = _travel(arm, act)
        if r is None or not np.abs(r[4]).any():
            continue
        frames, fcs, M, Dw, T = r
        L = (Dw - T) @ M  # back to the hips bone space
        for c in range(3):
            _rewrite(fcs[c], frames, L[:, c])
        n += 1
    _log(f"in place: travel removed from {n} animation(s)")


def add_root_bone(arm):
    """Unreal: a 'root' bone at the origin above Hips; the travel of each animation is moved
    from Hips to root (root motion), so Unreal can extract it."""
    if "root" in arm.data.bones or "Hips" not in arm.data.bones:
        return
    H = max(arm.dimensions.z, 0.1)
    eb = _edit(arm)
    r = eb.new("root")
    r.head, r.tail = Vector((0, 0, 0)), Vector((0, 0.15 * H, 0))
    r.roll = 0.0
    eb["Hips"].parent = r
    eb["Hips"].use_connect = False
    _object_mode()
    arm.pose.bones["root"].rotation_mode = "QUATERNION"
    for act in bpy.data.actions:
        rr = _travel(arm, act)
        if rr is None:
            continue
        frames, fcs, M, Dw, T = rr
        L = (Dw - T) @ M
        for c in range(3):
            _rewrite(fcs[c], frames, L[:, c])
        for c in range(3):  # root rest = identity at the origin: its location is in world axes
            fc = act.fcurves.new('pose.bones["root"].location', index=c, action_group="root")
            _rewrite(fc, frames, T[:, c])
    _log("Unreal: root bone added (root motion on 'root')")


# ============================================================== retargeting
UE = {"pelvis": "Hips", "spine_01": "Spine", "spine_02": "Spine1", "spine_03": "Spine2", "spine_05": "Spine2",
      "neck_01": "Neck", "head": "Head"}
for _s, _S in (("l", "Left"), ("r", "Right")):
    UE.update({f"clavicle_{_s}": _S + "Shoulder", f"upperarm_{_s}": _S + "Arm", f"lowerarm_{_s}": _S + "ForeArm",
               f"hand_{_s}": _S + "Hand", f"thigh_{_s}": _S + "UpLeg", f"calf_{_s}": _S + "Leg",
               f"foot_{_s}": _S + "Foot", f"ball_{_s}": _S + "ToeBase"})
    for _f, _F in (("thumb", "Thumb"), ("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("pinky", "Pinky")):
        for _i in (1, 2, 3):
            UE[f"{_f}_0{_i}_{_s}"] = f"{_S}Hand{_F}{_i}"
ALIASES = {"hip": "Hips", "pelvis": "Hips", "chest": "Spine2", "upperchest": "Spine2", "abdomen": "Spine",
           "lshldr": "LeftArm", "rshldr": "RightArm", "lforearm": "LeftForeArm", "rforearm": "RightForeArm",
           "lhand": "LeftHand", "rhand": "RightHand", "lthigh": "LeftUpLeg", "rthigh": "RightUpLeg",
           "lshin": "LeftLeg", "rshin": "RightLeg", "lfoot": "LeftFoot", "rfoot": "RightFoot",
           "lcollar": "LeftShoulder", "rcollar": "RightShoulder", "leftupperleg": "LeftUpLeg",
           "rightupperleg": "RightUpLeg", "leftlowerleg": "LeftLeg", "rightlowerleg": "RightLeg",
           "leftupperarm": "LeftArm", "rightupperarm": "RightArm", "leftlowerarm": "LeftForeArm",
           "rightlowerarm": "RightForeArm", "lefttoes": "LeftToeBase", "righttoes": "RightToeBase"}


def map_name(n, targets):
    """source bone name -> Rigsmith AutoRig bone name (or None)"""
    base = n.split(":")[-1].split("|")[-1]
    base = re.sub(r"^mixamorig\d*_?", "", base)
    if base in targets:
        return base
    low = base.lower()
    if low in UE and UE[low] in targets:
        return UE[low]
    flat = re.sub(r"[^a-z0-9]", "", low)
    for t in targets:
        if t.lower() == flat:
            return t
    if flat in ALIASES and ALIASES[flat] in targets:
        return ALIASES[flat]
    return None


def _rot_between(a, b):
    a = a / (np.linalg.norm(a) or 1)
    b = b / (np.linalg.norm(b) or 1)
    v = np.cross(a, b)
    c = float(a @ b)
    if c < -0.9999:
        ax = np.cross(a, [1, 0, 0])
        if np.linalg.norm(ax) < 1e-6:
            ax = np.cross(a, [0, 1, 0])
        ax /= np.linalg.norm(ax)
        return 2 * np.outer(ax, ax) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _r3(m):
    m = np.array(m.to_3x3())
    u, _, vt = np.linalg.svd(m)  # strip scale (imports often carry 0.01)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def find_rig(name_hint="Hips"):
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE" and name_hint in o.data.bones]
    if not arms:
        raise core.RigError("no Rigsmith AutoRig armature in the file")
    return arms[0]


def rig_meshes(arm):
    sk = sorted((o for o in bpy.data.objects if o.type == "MESH" and "autorig_skin" in o),
                key=lambda o: int(o["autorig_skin"]))
    if not sk:  # older files: every mesh deformed by the armature
        sk = [o for o in bpy.data.objects if o.type == "MESH"
              and any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers)]
    static = [o for o in bpy.data.objects if o.type == "MESH" and o not in sk and o.parent == arm]
    return sk, static


def retarget(arm, path, max_frames=3000):
    """imports an animation file and bakes it onto arm as a new action; returns (action, n, D)"""
    before = set(bpy.data.objects)
    acts_before = set(bpy.data.actions)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".bvh":
        bpy.ops.import_anim.bvh(filepath=path, rotate_mode="NATIVE", axis_forward="-Z", axis_up="Y")
    else:
        core.import_model(path)
    new = [o for o in bpy.data.objects if o not in before]
    srcs = [o for o in new if o.type == "ARMATURE" and o.animation_data and o.animation_data.action]
    if not srcs:
        srcs = [o for o in new if o.type == "ARMATURE"]
        acts = [a for a in bpy.data.actions if a not in acts_before]
        if srcs and acts:
            srcs[0].animation_data_create()
            srcs[0].animation_data.action = acts[0]
        else:
            raise core.RigError("the file has no skeleton animation")
    src = max(srcs, key=lambda o: len(o.data.bones))
    act_src = src.animation_data.action
    tnames = [b.name for b in arm.data.bones]
    smap = {}
    for b in src.data.bones:
        t = map_name(b.name, tnames)
        if t and t not in smap.values():
            smap[b.name] = t
    if "Hips" not in smap.values():
        raise core.RigError("the animation's skeleton has no recognisable hips bone "
                            "(supported: Mixamo, BVH, Unreal mannequin and Rigsmith AutoRig names)")
    _log(f"retarget: {len(smap)} of {len(src.data.bones)} source bones matched "
         f"({len(tnames)} rig bones), action '{act_src.name}'")
    inv_t = {v: k for k, v in smap.items()}
    f0, f1 = (int(round(x)) for x in act_src.frame_range)
    frames = list(range(f0, min(f1, f0 + max_frames) + 1))
    sw = src.matrix_world
    # source rest in world, facing fixed to -Y (toes point to the front)
    rest = {b.name: sw @ b.matrix_local for b in src.data.bones}
    Rf = np.eye(3)
    fo = inv_t.get("LeftFoot") or inv_t.get("RightFoot")
    to = inv_t.get("LeftToeBase") or inv_t.get("RightToeBase")
    if fo and to:
        fwd = np.array(rest[to].translation - rest[fo].translation)
        if fwd[1] > 0 and abs(fwd[1]) > abs(fwd[0]):
            Rf = np.diag([-1.0, -1.0, 1.0])
    srest_R = {n: Rf @ _r3(m) for n, m in rest.items()}
    srest_P = {n: Rf @ np.array(m.translation) for n, m in rest.items()}
    s_ground = min(p[2] for p in srest_P.values())
    hs = inv_t["Hips"]
    src_hipH = float(srest_P[hs][2] - s_ground) or 1.0
    r = core.anim_rest(arm)
    scale = r.hipH / src_hipH
    # per target bone: rest alignment (target rest direction -> source rest direction). Imported
    # bones often have meaningless tails (FBX), so directions run from a joint to its child joint.
    nb = len(r.names)
    fix = [np.eye(3)] * nb
    kids = {i: [k for k in range(nb) if r.par[k] == i] for i in range(nb)}
    for i in r.order:
        n = r.names[i]
        p = r.par[i]
        fix[i] = fix[p] if p >= 0 else np.eye(3)
        if n not in inv_t:
            continue
        ks = [k for k in kids[i] if r.names[k] in inv_t]
        if not ks:
            continue
        k = min(ks, key=lambda k: np.linalg.norm(r.h0[k] - r.t0[i]))
        sd = srest_P[inv_t[r.names[k]]] - srest_P[inv_t[n]]
        td = r.h0[k] - r.h0[i]
        if np.linalg.norm(sd) > 1e-6 and np.linalg.norm(td) > 1e-6:
            fix[i] = _rot_between(td, sd)
    sc = bpy.context.scene
    pbs = {n: src.pose.bones[n] for n in smap}
    n = len(frames)
    Q = np.zeros((n, nb, 4))
    D = np.zeros((n, nb, 3, 4))
    loc = np.zeros((n, 3))
    for k, f in enumerate(frames):
        sc.frame_set(f)
        Wd = {}
        hipP = None
        for sname, pb in pbs.items():
            m = sw @ pb.matrix
            Wd[smap[sname]] = (Rf @ _r3(m)) @ srest_R[sname].T
            if sname == hs:
                hipP = Rf @ np.array(m.translation)
        W, Hd = [None] * nb, [None] * nb
        for i in r.order:
            nm, p = r.names[i], r.par[i]
            Wp = W[p] if p >= 0 else np.eye(3)
            W[i] = Wd[nm] @ fix[i] if nm in Wd else Wp
            if p < 0:
                Hd[i] = r.h0[i] + ((hipP - srest_P[hs]) * scale if nm == "Hips" else 0)
            else:
                Hd[i] = Hd[p] + Wp @ (r.h0[i] - r.h0[p])
        for i in range(nb):
            p = r.par[i]
            Rl = W[i] if p < 0 else W[p].T @ W[i]
            q = core.autorig_anim._quat(r.M[i].T @ Rl @ r.M[i])
            if k and float(q @ Q[k - 1, i]) < 0:
                q = -q
            Q[k, i] = q
            D[k, i, :, :3] = W[i]
            D[k, i, :, 3] = Hd[i] - W[i] @ r.h0[i]
        loc[k] = r.M[r.hips].T @ (Hd[r.hips] - r.h0[r.hips])
    # remove the source and write the action
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    for a in list(bpy.data.actions):
        if a not in acts_before:
            bpy.data.actions.remove(a)
    base = re.sub(r"[^A-Za-z0-9_]+", "_", os.path.splitext(os.path.basename(path))[0]).strip("_") or "Anim"
    name = "Anim_" + base
    k = 2
    while name in bpy.data.actions:
        name = f"Anim_{base}_{k}"
        k += 1
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    fr = np.arange(1, n + 1, dtype=np.float32)
    for i, b in enumerate(arm.data.bones):
        if i >= nb:
            continue
        pb = arm.pose.bones[b.name]
        pb.rotation_mode = "QUATERNION"
        dp = f'pose.bones["{b.name}"]'
        chans = [(dp + ".rotation_quaternion", c, Q[:, i, c]) for c in range(4)]
        if b.name == "Hips":
            chans += [(dp + ".location", c, loc[:, c]) for c in range(3)]
        for path_, c, vals in chans:
            fc = act.fcurves.new(path_, index=c, action_group=b.name)
            _rewrite(fc, fr, vals)
    act.use_frame_range = True
    act.frame_start, act.frame_end = 1, n
    act["autorig_len"] = n
    act["autorig_name"] = base
    _log(f"retarget: '{name}' {n} frames")
    return act, n, D


def apply_weights(arm, meshes, path):
    """weights painted in the GUI: npz with names, idx (N, 4), w (N, 4) over the skinned vertices"""
    d = np.load(path, allow_pickle=False)
    names = [str(x) for x in d["names"]]
    idx, w = d["idx"].astype(np.int64), d["w"].astype(np.float32)
    total = sum(len(o.data.vertices) for o in meshes)
    if total != len(idx):
        raise core.RigError(f"painted weights do not match the mesh ({len(idx)} vs {total} vertices)")
    Ws, off = [], 0
    for o in meshes:
        n = len(o.data.vertices)
        W = np.zeros((n, len(names)), np.float32)
        ii, ww = idx[off:off + n], w[off:off + n]
        for k in range(ii.shape[1]):
            ok = ii[:, k] >= 0
            np.add.at(W, (np.nonzero(ok)[0], ii[ok, k]), ww[ok, k])
        Ws.append(core.prune_weights(W))
        off += n
    core.write_weights(meshes, arm, names, Ws)
    _log(f"weights replaced on {total} vertices")
    return names, Ws


def tool(a):
    """operations on a finished rig (.blend): retarget, set weights, re-export with options"""
    if not os.path.isfile(a.rigged):
        raise core.RigError(f"rig file not found: {a.rigged}")
    bpy.ops.wm.open_mainfile(filepath=a.rigged)
    arm = find_rig()
    meshes, static = rig_meshes(arm)
    out = {}
    changed = False
    if a.set_weights:
        apply_weights(arm, meshes, a.set_weights)
        changed = True
    if a.retarget:
        act, n, D = retarget(arm, a.retarget)
        changed = True
        out["clip"] = {"name": act["autorig_name"], "frames": n, "action": act.name}
        if a.view:
            mw = np.array(arm.matrix_world, float)
            D4 = np.zeros((n, D.shape[1], 4, 4))
            D4[..., :3, :] = D
            D4[..., 3, 3] = 1
            A = (mw @ D4 @ np.linalg.inv(mw))[..., :3, :].astype(np.float32)
            twist_fix(arm, act, A)
            np.savez_compressed(a.view, anim=A, name=np.array(act["autorig_name"]))
            out["view"] = a.view
    if changed and not a.dest_only:
        bpy.ops.wm.save_as_mainfile(filepath=a.rigged)  # the work copy keeps the change
    formats = {f.strip().lower() for f in (a.formats or "").split(",") if f.strip()}
    if formats:
        if a.in_place:
            make_in_place(arm)
        if a.preset == "unreal":
            add_root_bone(arm)
        base = a.name or re.sub(r"_rigged$", "", os.path.splitext(os.path.basename(a.rigged))[0])
        outdir = os.path.abspath(a.outdir or os.path.dirname(a.rigged))
        os.makedirs(outdir, exist_ok=True)
        anim = any(act.users or act.use_fake_user for act in bpy.data.actions)
        out["outputs"] = core.export(arm, meshes + static, outdir, base, formats, anim)
    print("@@DONE " + json.dumps(out), flush=True)


def twist_fix(arm, act, A):
    """viewport data: twist bones are driven by constraints; evaluate them in Blender"""
    tw = [i for i, b in enumerate(arm.data.bones) if b.name.endswith("Twist")]
    if not tw:
        return
    arm.animation_data_create()
    old = arm.animation_data.action
    arm.animation_data.action = act
    sc = bpy.context.scene
    mw = arm.matrix_world
    inv = mw.inverted()
    bones = list(arm.data.bones)
    for f in range(len(A)):
        sc.frame_set(1 + f)
        for i in tw:
            pb = arm.pose.bones[bones[i].name]
            A[f, i] = np.array(mw @ pb.matrix @ bones[i].matrix_local.inverted() @ inv, np.float32)[:3]
    arm.animation_data.action = old
