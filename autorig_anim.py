"""Rigsmith AutoRig test animations: procedural, foot-planted motion for the auto rig.

Pure numpy (no Blender) so it can be tested on its own. Every frame is solved as a whole
body: the hips carry the root motion (walk / run / jump really travel), the legs are
two-bone IK onto feet that stay planted on the ground and roll heel -> toe, the arms are
aimed limbs with a proper elbow plane, the spine / neck / head / fingers are FK.

Axes are the armature's rest axes: X+ = character's left, -Y = front, Z up.

    rest = Rest(names, parents, heads, tails, mats)   # from the armature
    n, poses = build("walk", rest)                    # n frames (+1: frame n closes the loop)
    Q, loc, D = bake(rest, poses)                     # bone quaternions, hips location, deltas
"""
import math

import numpy as np

FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
SIDES = (("Left", 1.0), ("Right", -1.0))
FRONT, BACK, DOWN = np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0])

# key, display name (same keys as before, so saved settings keep working)
CLIPS = [("test", "Bend Test"), ("idle", "Idle"), ("walk", "Walk"), ("run", "Run"), ("jump", "Jump"),
         ("sit", "Sit Down"), ("squat", "Squat"), ("wave", "Wave"), ("dance", "Dance"),
         ("punch", "Punch"), ("kick", "Kick")]


# ---------------------------------------------------------------- small math
def _rx(d):
    a = math.radians(d)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def _ry(d):
    a = math.radians(d)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def _rz(d):
    a = math.radians(d)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def euler(v):
    """(x, y, z) degrees: Y (roll) first, then Z (turn), then X (bend forward)"""
    if v is None:
        return np.eye(3)
    return _rx(v[0]) @ _rz(v[2]) @ _ry(v[1])


def _about(axis, d):
    a = math.radians(d)
    k = axis / (np.linalg.norm(axis) or 1.0)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _orth(v, x):
    """v without its part along the unit vector x (normalised)"""
    w = v - x * float(v @ x)
    if np.linalg.norm(w) < 1e-6:
        for fb in (FRONT, np.array([0.0, 0, 1]), np.array([1.0, 0, 0])):
            w = fb - x * float(fb @ x)
            if np.linalg.norm(w) > 1e-3:
                break
    return _unit(w)


def _limb(p0, p1, p2, fold):
    """frames (x = bone direction, y = fold side, z = elbow / knee axis) of a two-bone limb"""
    u1, u2 = _unit(p1 - p0), _unit(p2 - p1)
    y1 = _orth(fold, u1)
    z = _unit(np.cross(u1, y1))
    z2 = _orth(z, u2)  # the lower bone may leave the plane (bent rest pose): keep its frame orthonormal
    y2 = _unit(np.cross(z2, u2))
    return np.column_stack((u1, y1, z)), np.column_stack((u2, y2, z2))


def _quat(R):
    """rotation matrix -> (w, x, y, z)"""
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = ((R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s)
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s)
    q = np.array(q)
    return q / np.linalg.norm(q)


def _ss(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def _mj(t):
    """minimum-jerk ease (smooth start and stop)"""
    t = min(1.0, max(0.0, t))
    return t * t * t * (10 - 15 * t + 6 * t * t)


def _lerp(a, b, t):
    return a + (b - a) * t


# ---------------------------------------------------------------- the rig at rest
class Rest:
    def __init__(self, names, parents, heads, tails, mats):
        self.names = list(names)
        self.ix = {n: i for i, n in enumerate(self.names)}
        self.par = [int(p) for p in parents]
        self.h0 = np.asarray(heads, float)
        self.t0 = np.asarray(tails, float)
        self.M = [np.asarray(m, float)[:3, :3] for m in mats]
        kids = {i: [] for i in range(len(self.names))}
        roots = []
        for i, p in enumerate(self.par):
            (kids[p] if p >= 0 else roots).append(i)
        self.order = []
        todo = list(roots)
        while todo:
            i = todo.pop(0)
            self.order.append(i)
            todo += kids[i]
        pts = np.vstack([self.h0, self.t0])
        self.ground = float(pts[:, 2].min())
        self.H = float(pts[:, 2].max() - self.ground) or 1.0
        self.hips = self.ix.get("Hips", self.order[0] if self.order else 0)
        self.hipH = float(self.h0[self.hips][2] - self.ground)
        g = self.ground
        self.legs, self.arms = {}, {}
        for side, s in SIDES:
            n = [side + b for b in ("UpLeg", "Leg", "Foot")]
            if all(k in self.ix for k in n):
                i0, i1, i2 = (self.ix[k] for k in n)
                a0 = self.h0[i2]
                it = self.ix.get(side + "ToeBase")
                ball = self.h0[it] if it is not None else self.t0[i2]
                fdir = _unit(np.array([ball[0] - a0[0], ball[1] - a0[1], 0.0]))
                if np.linalg.norm(fdir) < 0.5:
                    fdir = FRONT
                fl = float(np.linalg.norm((ball - a0)[:2])) or 0.1 * self.H
                heel = np.array([a0[0], a0[1], g]) - fdir * 0.35 * fl
                ballg = np.array([ball[0], ball[1], g])
                F1, F2 = _limb(self.h0[i0], self.h0[i1], a0, BACK)
                self.legs[side] = dict(i0=i0, i1=i1, i2=i2, it=it, a0=a0, heel=heel, ball=ballg,
                                       c0=(heel + ballg) / 2, F1=F1, F2=F2, s=s,
                                       l1=float(np.linalg.norm(self.h0[i1] - self.h0[i0])),
                                       l2=float(np.linalg.norm(a0 - self.h0[i1])))
            n = [side + b for b in ("Arm", "ForeArm", "Hand")]
            if all(k in self.ix for k in n):
                i0, i1, i2 = (self.ix[k] for k in n)
                F1, F2 = _limb(self.h0[i0], self.h0[i1], self.h0[i2], FRONT)
                self.arms[side] = dict(i0=i0, i1=i1, i2=i2, F1=F1, F2=F2, s=s,
                                       l1=float(np.linalg.norm(self.h0[i1] - self.h0[i0])),
                                       l2=float(np.linalg.norm(self.h0[i2] - self.h0[i1])))
        ls = [L["l1"] + L["l2"] for L in self.legs.values()]
        self.legL = float(np.mean(ls)) if ls else 0.45 * self.H
        if not self.legs:
            self.hipH = self.legL

    # -- feet
    def foot(self, side, spec):
        """ankle target, foot rotation and toe bend for a foot spec
        pos: offset of the foot, yaw: turn (+ = toes to the character's left), pitch: + = heel up
        (rolls on the ball), - = toes up (rolls on the heel); toes stay flat on the ground"""
        L = self.legs[side]
        yaw, pitch = float(spec.get("yaw", 0.0)), float(spec.get("pitch", 0.0))
        off = np.asarray(spec.get("pos", (0, 0, 0)), float)
        piv = L["heel"] if pitch < 0 else L["ball"]
        Rp, Rt = _rx(pitch), _rz(yaw)
        a = L["c0"] + off + Rt @ (piv + Rp @ (L["a0"] - piv) - L["c0"])
        on_ground = 1.0 - _ss(off[2] / (0.06 * self.legL))
        toe = -max(pitch, 0.0) * on_ground + float(spec.get("toe", 0.0))
        return a, Rt @ Rp, toe

    # -- one frame
    def solve(self, P):
        """world rotation W and head position for every bone"""
        nb = len(self.names)
        W, Hd = [None] * nb, [None] * nb
        rot, curl = P.get("rot", {}), P.get("curl", {})
        legs, arms = P.get("legs", {}), P.get("arms", {})
        fixed = {}
        hips_yaw = float(rot.get("Hips", (0, 0, 0))[2]) if "Hips" in rot else 0.0
        for i in self.order:
            name, p = self.names[i], self.par[i]
            if p < 0:
                Hd[i] = self.h0[i] + (np.asarray(P.get("root", (0, 0, 0)), float) if i == self.hips else 0)
                Wp = np.eye(3)
            else:
                Hd[i] = Hd[p] + W[p] @ (self.h0[i] - self.h0[p])
                Wp = W[p]
            if i in fixed:
                W[i] = fixed[i]
                continue
            R = euler(rot.get(name))
            if name in curl:
                R = R @ (self.M[i] @ _rx(curl[name]) @ self.M[i].T)
            W[i] = Wp @ R
            side = name[:-5] if name.endswith("UpLeg") else name[:-3] if name.endswith("Arm") and not name.endswith("ForeArm") else None
            if side in self.legs and name == side + "UpLeg" and side in legs:
                self._leg(side, legs[side], Hd[i], hips_yaw, W, fixed)
                W[i] = fixed.pop(i)
            elif side in self.arms and name == side + "Arm" and side in arms:
                self._arm(side, arms[side], Hd[i], Wp, W, fixed)
                W[i] = fixed.pop(i)
        return W, Hd

    def _leg(self, side, spec, hip, hips_yaw, W, fixed):
        L = self.legs[side]
        A, Wf, toe = self.foot(side, spec)
        l1, l2 = L["l1"], L["l2"]
        d = A - hip
        dist = float(np.linalg.norm(d))
        u = d / dist if dist > 1e-9 else DOWN
        dist = min(max(dist, abs(l1 - l2) + 1e-6), (l1 + l2) * 0.99999)
        yaw = float(spec.get("yaw", 0.0)) * 0.7 + hips_yaw * 0.3 + L["s"] * float(spec.get("out", 8.0))
        fold = _rz(yaw) @ BACK
        a = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist)
        h = math.sqrt(max(l1 * l1 - a * a, 0.0))
        knee = hip + u * a - _orth(fold, u) * h
        A = hip + u * dist
        F1, F2 = _limb(hip, knee, A, fold)
        fixed[L["i0"]] = F1 @ L["F1"].T
        fixed[L["i1"]] = F2 @ L["F2"].T
        fixed[L["i2"]] = Wf
        if L["it"] is not None:
            fixed[L["it"]] = Wf @ _rx(toe)

    def _arm(self, side, spec, sh, Wp, W, fixed):
        """fwd: swing forward (deg, from hanging down), abd: raise to the side, yaw: turn in (-)
        or out (+), elbow: bend, roll: turns the elbow plane around the upper arm"""
        A = self.arms[side]
        s = A["s"]
        g = lambda k, d=0.0: float(spec.get(k, d))
        Q = _rz(s * g("yaw")) @ _ry(-s * g("abd")) @ _rx(-g("fwd"))
        d = Wp @ (Q @ DOWN)
        f = _about(d, s * g("roll")) @ (Wp @ (Q @ FRONT))
        f = _orth(f, d)
        e = math.radians(g("elbow"))
        el = sh + A["l1"] * d
        wr = el + A["l2"] * (math.cos(e) * d + math.sin(e) * f)
        F1, F2 = _limb(sh, el, wr, f)
        fixed[A["i0"]] = F1 @ A["F1"].T
        fixed[A["i1"]] = F2 @ A["F2"].T


# ---------------------------------------------------------------- key poses + interpolation
def pose(r, drop=0.0, width=0.0, curl=18.0):
    """a relaxed standing pose: feet planted, arms hanging, fingers loose"""
    P = {"root": np.array([0.0, 0.0, -drop * r.legL]), "rot": {}, "curl": {}, "legs": {}, "arms": {}}
    for side, s in SIDES:
        if side in r.legs:
            P["legs"][side] = {"pos": np.array([s * width * r.legL, 0.0, 0.0]), "yaw": 0.0, "pitch": 0.0, "out": 8.0}
        if side in r.arms:
            P["arms"][side] = dict(fwd=4.0, abd=11.0, yaw=0.0, elbow=14.0, roll=0.0)
        hand(P, side, curl)
    return P


def hand(P, side, c, point=False, thumb=None):
    """finger curl: 0 open, ~25 relaxed, ~80 fist; point=True keeps the index straight"""
    for f in FINGERS:
        for i, k in ((1, 0.8), (2, 1.1), (3, 0.8)):
            v = c * k
            if f == "Thumb":
                v = (thumb if thumb is not None else c * 0.5) * (0.3 if i == 1 else 1.0)
            if point and f == "Index":
                v = 0.0
            P["curl"][f"{side}Hand{f}{i}"] = v


def arm(P, side, **kw):
    P["arms"].setdefault(side, {}).update(kw)


def leg(P, r, side, x=0.0, y=0.0, z=0.0, **kw):
    """foot spec: x / y / z offsets in leg lengths"""
    if side in r.legs:
        d = P["legs"].setdefault(side, {})
        d["pos"] = np.array([x, y, z]) * r.legL
        d.update(kw)


def rot(P, bone, x=0.0, y=0.0, z=0.0):
    P["rot"][bone] = np.array([x, y, z], float)


def copy(P):
    return {"root": np.array(P["root"], float), "rot": {k: np.array(v, float) for k, v in P["rot"].items()},
            "curl": dict(P["curl"]), "legs": {k: {a: (np.array(b, float) if a == "pos" else b) for a, b in v.items()} for k, v in P["legs"].items()},
            "arms": {k: dict(v) for k, v in P["arms"].items()}}


def _flat(P):
    out = {("root",): np.asarray(P.get("root", (0, 0, 0)), float)}
    for b, v in P.get("rot", {}).items():
        out[("rot", b)] = np.asarray(v, float)
    for b, v in P.get("curl", {}).items():
        out[("curl", b)] = np.array([v], float)
    for grp in ("legs", "arms"):
        for side, d in P.get(grp, {}).items():
            for k, v in d.items():
                out[(grp, side, k)] = np.atleast_1d(np.asarray(v, float))
    return out


def _unflat(F):
    P = {"root": F[("root",)], "rot": {}, "curl": {}, "legs": {}, "arms": {}}
    for k, v in F.items():
        if k[0] == "rot":
            P["rot"][k[1]] = v
        elif k[0] == "curl":
            P["curl"][k[1]] = float(v[0])
        elif k[0] in ("legs", "arms"):
            P[k[0]].setdefault(k[1], {})[k[2]] = v if k[2] == "pos" else float(v[0])
    return P


def _pchip(t, y, x):
    """monotone cubic through (t, y) at x: held values stay held (no foot drift), no overshoot"""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    h = np.diff(t)
    d = np.diff(y, axis=0) / h[:, None]
    m = np.zeros_like(y)
    for k in range(1, len(t) - 1):
        a, b = d[k - 1], d[k]
        w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
        ok = (a * b) > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            hm = (w1 + w2) / (w1 / a + w2 / b)
        m[k] = np.where(ok, hm, 0.0)
    out = np.empty((len(x), y.shape[1]))
    k = np.clip(np.searchsorted(t, x, side="right") - 1, 0, len(t) - 2)
    hk = h[k]
    s = (np.asarray(x, float) - t[k]) / hk
    s = np.clip(s, 0, 1)[:, None]
    h00, h10 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s
    h01, h11 = -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    out[:] = h00 * y[k] + h10 * hk[:, None] * m[k] + h01 * y[k + 1] + h11 * hk[:, None] * m[k + 1]
    return out


def interp(keys, n):
    """key poses [(frame, pose)] -> one pose per frame 0..n"""
    keys = sorted(keys, key=lambda k: k[0])
    flats = [(f, _flat(P)) for f, P in keys]
    chans = {}
    for _, F in flats:
        for k, v in F.items():
            chans.setdefault(k, len(v))
    ts = [f for f, _ in flats]
    xs = np.arange(n + 1, dtype=float)
    res = {}
    for k, dim in chans.items():
        Y = np.array([F.get(k, np.zeros(dim)) for _, F in flats], float)
        res[k] = _pchip(ts, Y, xs) if len(ts) > 1 else np.repeat(Y, n + 1, 0)
    return [_unflat({k: v[i] for k, v in res.items()}) for i in range(n + 1)]


def reach_fix(r, poses, k=0.985, rad=5, cyclic=False):
    """lowers the hips (smoothly) wherever a leg would have to stretch past its length"""
    n = len(poses)
    need = np.zeros(n)
    if not r.legs or "Hips" not in r.ix:
        return poses
    for f, P in enumerate(poses):
        if not P.get("legs"):
            continue
        Wh = euler(P["rot"].get("Hips"))
        hp = r.h0[r.hips] + np.asarray(P["root"], float)
        for side, L in r.legs.items():
            spec = P["legs"].get(side)
            if spec is None:
                continue
            A, _, _ = r.foot(side, spec)
            hj = hp + Wh @ (r.h0[L["i0"]] - r.h0[r.hips])
            reach = k * (L["l1"] + L["l2"])
            dx2 = float((A[0] - hj[0]) ** 2 + (A[1] - hj[1]) ** 2)
            zmax = A[2] + math.sqrt(max(reach * reach - dx2, 0.0))
            need[f] = max(need[f], hj[2] - zmax)
    if need.max() <= 0:
        return poses
    out = np.zeros(n)
    for i in range(n):
        for j in range(-rad, rad + 1):
            q = (i + j) % n if cyclic else i + j
            if 0 <= q < n and need[q] > 0:
                out[i] = max(out[i], need[q] * 0.5 * (1 + math.cos(math.pi * j / (rad + 1))))
    for f, P in enumerate(poses):
        if out[f] > 0:
            P["root"] = np.asarray(P["root"], float) - np.array([0, 0, out[f]])
    return poses


# ---------------------------------------------------------------- locomotion
def _gait(r, T, cycles, stride, duty, lift, p_off, toe_up, bob, sway, yaw0, roll0, lean, chest0,
          arm_fwd, arm_sw, elbow0, elbow_sw, abd, cross, curl, drop, run=False):
    """walk / run with real root motion: the hips travel forward at a steady speed and each
    foot stays planted while it carries the weight, rolling heel -> toe"""
    n = int(T * cycles)
    L = r.legL
    v = stride * L / T
    width = 0.9 if not run else 0.75
    poses = []
    for f in range(n + 1):
        P = pose(r, drop=drop, curl=curl)
        ph = f / T
        for side, s in SIDES:
            if side not in r.legs:
                continue
            tt = ph - (0.0 if s > 0 else 0.5)
            k = math.floor(tt)
            u = tt - k
            Lg = r.legs[side]
            x0 = (width - 1.0) * (Lg["a0"][0] - r.h0[r.hips][0])
            y0 = r.h0[Lg["i0"]][1] - Lg["a0"][1] + 0.04 * L  # stance centred under the hip joint
            plant = y0 - v * T * (k + (0.0 if s > 0 else 0.5) + duty / 2)
            if u < duty:
                q = u / duty
                y, z = plant, 0.0
                if run:
                    pitch = _lerp(-toe_up, 0, _ss(q / 0.2)) if q < 0.2 else (_lerp(0, p_off, _ss((q - 0.45) / 0.55) ** 1.4) if q > 0.45 else 0.0)
                else:
                    pitch = _lerp(-toe_up, 0, _ss(q / 0.14)) if q < 0.14 else (_lerp(0, p_off, _ss((q - 0.5) / 0.5) ** 1.5) if q > 0.5 else 0.0)
            else:
                q = (u - duty) / (1 - duty)
                if run:
                    y = _lerp(plant, plant - v * T, _mj(q ** 1.25))
                    z = lift * L * math.sin(math.pi * q ** 0.75) ** 1.3
                    pitch = _lerp(p_off, 62, _ss(q / 0.35)) if q < 0.35 else _lerp(62, -toe_up, _ss((q - 0.35) / 0.65))
                else:
                    y = _lerp(plant, plant - v * T, _mj(q))
                    z = lift * L * math.sin(math.pi * q ** 0.8)
                    pitch = _lerp(p_off, -toe_up, _ss(q * 1.1))
            P["legs"][side].update(pos=np.array([x0, y, z]), yaw=s * 4.0, pitch=pitch, out=6.0 if not run else 4.0)
        c1 = math.cos(2 * math.pi * ph)
        cm = math.cos(2 * math.pi * (ph - duty / 2))
        c2 = math.cos(4 * math.pi * (ph - duty / 2))
        z = (bob * c2 if not run else -bob * c2) * r.H
        P["root"] = np.array([sway * cm * r.H, -v * f, -drop * L + z])
        pel_yaw = -yaw0 * c1
        chest_yaw = chest0 * c1
        roll = -roll0 * cm
        rot(P, "Hips", lean * 0.6, roll, pel_yaw)
        twist = chest_yaw - pel_yaw
        rot(P, "Spine", lean * 0.25, -roll * 0.5, twist * 0.35)
        rot(P, "Spine1", lean * 0.1, -roll * 0.3, twist * 0.35)
        rot(P, "Spine2", lean * 0.05 + (-2.0 * c2 if run else 0), -roll * 0.2, twist * 0.3)
        rot(P, "Neck", -lean * 0.35, 0, -chest_yaw * 0.5)
        rot(P, "Head", -lean * 0.45 + (1.5 * c2 if not run else 3 * c2), roll * 0.3, -chest_yaw * 0.5)
        ca = math.cos(2 * math.pi * (ph - 0.04))
        ce = math.cos(2 * math.pi * (ph - 0.09))
        for side, s in SIDES:
            sw = -s * ca  # left arm goes back while the left leg goes forward
            se = -s * ce
            fwdness = (1 + se) / 2  # 1 = arm fully forward
            arm(P, side, fwd=arm_fwd + arm_sw * sw, abd=abd, yaw=-cross * max(sw, 0.0),
                elbow=elbow0 + elbow_sw * fwdness, roll=8.0 * s * 0)
            rot(P, side + "Shoulder", 0, 0, s * 3.0 * sw)
            rot(P, side + "Hand", 0, s * 6.0, 0)
        poses.append(P)
    return n, reach_fix(r, poses, cyclic=True)


def walk(r):
    return _gait(r, T=34, cycles=3, stride=1.32, duty=0.62, lift=0.085, p_off=38, toe_up=16, bob=0.010,
                 sway=0.010, yaw0=6, roll0=4, lean=4, chest0=4, arm_fwd=2, arm_sw=17, elbow0=12,
                 elbow_sw=20, abd=10, cross=6, curl=22, drop=0.02)


def run(r):
    return _gait(r, T=22, cycles=4, stride=2.35, duty=0.37, lift=0.36, p_off=48, toe_up=6, bob=0.016,
                 sway=0.006, yaw0=7, roll0=4, lean=13, chest0=9, arm_fwd=12, arm_sw=40, elbow0=78,
                 elbow_sw=26, abd=12, cross=16, curl=62, drop=0.05, run=True)


# ---------------------------------------------------------------- the other clips
def idle(r):
    n = 120
    keys = []
    for f in range(0, n + 1, 6):
        a = 2 * math.pi * f / n
        b = 2 * math.pi * f / 40  # breathing
        P = pose(r, drop=0.012 + 0.008 * (1 - math.cos(2 * a)) / 2, width=0.03, curl=20)
        P["root"][0] = 0.022 * r.legL * math.sin(a)
        rot(P, "Hips", 1, -3.0 * math.sin(a), 2.0 * math.sin(a))
        rot(P, "Spine", 0, 1.6 * math.sin(a), -1.0 * math.sin(a))
        rot(P, "Spine2", -1.6 * math.sin(b), 1.0 * math.sin(a), 0)
        look = 14 * math.sin(a + 0.6) ** 3
        rot(P, "Neck", 1.0 * math.sin(b), 0, look * 0.4)
        rot(P, "Head", 2.5 * math.sin(2 * a), -2.0 * math.sin(a), look * 0.6)
        for side, s in SIDES:
            arm(P, side, fwd=3 + 2 * math.sin(a + s), abd=10 + 1.2 * math.sin(b), elbow=14 + 3 * math.sin(a + 1))
            rot(P, side + "Shoulder", 0, s * 1.2 * math.sin(b), 0)
        keys.append((f, P))
    return n, reach_fix(r, interp(keys, n), cyclic=True)


def jump(r):
    """a forward jump: crouch, arms swing, take off, tuck, land, absorb, stand"""
    L = r.legL
    D = 1.25  # jump length in leg lengths
    st = pose(r, curl=20)
    keys = [(0, st), (8, copy(st))]
    c = copy(st)  # load
    c["root"] = np.array([0, 0.07, -0.24]) * L
    rot(c, "Hips", 26, 0, 0)
    rot(c, "Spine", 12)
    rot(c, "Neck", -14)
    rot(c, "Head", -14)
    for side, s in SIDES:
        arm(c, side, fwd=-58, abd=12, elbow=18)
        leg(c, r, side, x=s * 0.02, out=12)
    keys.append((20, c))
    c2 = copy(c)
    c2["root"] = np.array([0, 0.06, -0.27]) * L
    keys.append((24, c2))
    t = copy(st)  # take off: on the toes, arms thrown forward-up
    t["root"] = np.array([0, -0.18, 0.04]) * L
    rot(t, "Hips", 12)
    rot(t, "Spine", 2)
    rot(t, "Head", -6)
    for side, s in SIDES:
        arm(t, side, fwd=150, abd=14, elbow=12)
        leg(t, r, side, x=s * 0.02, pitch=55, out=6)
        hand(t, side, 10)
    keys.append((30, t))
    # flight: the hips follow a parabola, the legs tuck up and swing forward
    t0, t1 = 30, 46
    y0, y1 = -0.18, -D + 0.16
    z0, z1, zap = 0.04, -0.10, 0.36
    for f in range(t0 + 2, t1 + 1, 2):
        u = (f - t0) / (t1 - t0)
        P = copy(t)
        base = _lerp(z0, z1, u)
        P["root"] = np.array([0, _lerp(y0, y1, u), base + 4 * (zap - (z0 + z1) / 2 + 0.0) * u * (1 - u)]) * L
        tuck = math.sin(math.pi * min(1.0, u * 1.15)) ** 0.8
        rot(P, "Hips", _lerp(12, -2, u) + 12 * tuck, 0, 0)
        rot(P, "Spine", 8 * tuck)
        hp = P["root"] / L
        for side, s in SIDES:
            fy = _lerp(0.0, -D, _ss(u)) if u < 1 else -D
            lift = (hp[2] + 0.02) + 0.40 * tuck  # feet come up under the hips
            fz = max(0.0, _lerp(lift, 0.0, _ss((u - 0.75) / 0.25)) if u > 0.75 else lift)
            fy = _lerp(hp[1] + 0.05, -D, _ss((u - 0.35) / 0.65)) if u > 0.35 else _lerp(0.0, hp[1] + 0.05, _ss(u / 0.35))
            leg(P, r, side, x=s * 0.03, y=fy, z=fz, pitch=_lerp(55, -18, _ss(u * 1.2)), out=12)
            arm(P, side, fwd=_lerp(150, 75, _ss(u)), abd=_lerp(14, 22, u), elbow=_lerp(12, 28, u))
        keys.append((f, P))
    land = copy(st)
    land["root"] = np.array([0, -D + 0.16, -0.10]) * L
    rot(land, "Hips", 10)
    for side, s in SIDES:
        leg(land, r, side, x=s * 0.03, y=-D, pitch=-10, out=12)
        arm(land, side, fwd=75, abd=22, elbow=28)
    keys.append((47, land))
    ab = copy(land)  # absorb the landing
    ab["root"] = np.array([0, -D + 0.04, -0.30]) * L
    rot(ab, "Hips", 30)
    rot(ab, "Spine", 14)
    rot(ab, "Neck", -12)
    rot(ab, "Head", -16)
    for side, s in SIDES:
        leg(ab, r, side, x=s * 0.03, y=-D, pitch=0, out=14)
        arm(ab, side, fwd=62, abd=20, elbow=40)
    keys.append((54, ab))
    up = copy(ab)
    up["root"] = np.array([0, -D + 0.01, -0.08]) * L
    rot(up, "Hips", 8)
    rot(up, "Spine", 3)
    rot(up, "Neck", 0)
    rot(up, "Head", 0)
    for side, s in SIDES:
        arm(up, side, fwd=20, abd=14, elbow=24)
    keys.append((66, up))
    end = copy(st)
    end["root"] = np.array([0, -D, 0]) * L
    for side, s in SIDES:
        leg(end, r, side, y=-D)
    keys.append((80, end))
    keys.append((88, copy(end)))
    return 88, reach_fix(r, interp(keys, 88))


def sit(r):
    L = r.legL
    st = pose(r, width=0.04, curl=20)
    seat_drop = max(0.2, (r.hipH - (r.legs["Left"]["l2"] if "Left" in r.legs else 0.5 * L) - 0.04 * L) / L)
    back = r.legs["Left"]["l1"] / L * 0.82 if "Left" in r.legs else 0.4
    keys = [(0, st), (8, copy(st))]
    a = copy(st)
    a["root"] = np.array([0, 0.18, -0.20]) * L
    rot(a, "Hips", 34)
    rot(a, "Spine", 10)
    rot(a, "Head", -20)
    for side, s in SIDES:
        arm(a, side, fwd=38, abd=14, elbow=30)
        leg(a, r, side, x=s * 0.04, out=10)
    keys.append((26, a))
    b = copy(a)
    b["root"] = np.array([0, back, -seat_drop]) * L
    rot(b, "Hips", 8)
    rot(b, "Spine", 2)
    rot(b, "Spine2", -3)
    rot(b, "Head", -4)
    for side, s in SIDES:
        arm(b, side, fwd=42, abd=12, elbow=52, yaw=-6)
        hand(b, side, 28)
    keys.append((44, b))
    b2 = copy(b)
    rot(b2, "Spine2", -5)
    rot(b2, "Head", -2, 0, 10)
    keys.append((64, b2))
    b3 = copy(b)
    rot(b3, "Head", -4, 0, -6)
    keys.append((80, b3))
    keys.append((96, copy(a)))
    keys.append((114, copy(st)))
    keys.append((124, copy(st)))
    return 124, reach_fix(r, interp(keys, 124))


def squat(r):
    L = r.legL
    st = pose(r, width=0.07, curl=20)
    for side, s in SIDES:
        leg(st, r, side, x=s * 0.07, yaw=s * 12)
    keys = [(0, st), (8, copy(st))]
    d = copy(st)
    d["root"] = np.array([0, 0.20, -0.40]) * L
    rot(d, "Hips", 30)
    rot(d, "Spine", 12)
    rot(d, "Spine2", -4)
    rot(d, "Neck", -12)
    rot(d, "Head", -18)
    for side, s in SIDES:
        arm(d, side, fwd=88, abd=8, elbow=6, yaw=-6)
        leg(d, r, side, x=s * 0.07, yaw=s * 12, out=18)
        hand(d, side, 8)
    keys += [(30, d), (40, copy(d))]
    keys += [(64, copy(st)), (76, copy(st))]
    return 76, reach_fix(r, interp(keys, 76))


def wave(r):
    st = pose(r, width=0.03, curl=20)
    keys = [(0, st), (6, copy(st))]

    def up(open_, k):
        P = copy(st)
        P["root"] = np.array([0.015 * r.legL, 0, -0.012 * r.legL])
        rot(P, "Hips", 0, -2, 0)
        rot(P, "Spine1", 0, 3, 0)
        rot(P, "Head", 2, -8 + 2 * k, -6)
        arm(P, "Right", fwd=18, abd=118, elbow=_lerp(48, 92, open_), roll=-95, yaw=0)
        rot(P, "RightHand", 0, 0, -14 + 28 * open_)
        hand(P, "Right", 6)
        arm(P, "Left", fwd=4, abd=12, elbow=16)
        return P
    keys.append((16, up(0.5, 0)))
    f = 22
    for i in range(6):
        keys.append((f, up(1.0 if i % 2 == 0 else 0.0, i % 2)))
        f += 7
    keys.append((f + 4, up(0.5, 0)))
    keys.append((f + 18, copy(st)))
    n = f + 24
    return n, reach_fix(r, interp(keys, n))


def punch(r):
    """boxing stance, jab - jab - cross with a body turn and the back heel pivoting"""
    L = r.legL

    def stance(P):
        P["root"] = np.array([0.0, 0.02, -0.10]) * L
        rot(P, "Hips", 6, 0, -24)
        rot(P, "Spine", 4, 0, 6)
        rot(P, "Spine1", 2, 0, 4)
        rot(P, "Neck", -4, 0, 8)
        rot(P, "Head", -6, 0, 8)
        leg(P, r, "Left", x=0.02, y=-0.20, yaw=14, out=10)
        leg(P, r, "Right", x=-0.04, y=0.20, yaw=-28, out=10)
        for side, s in SIDES:
            arm(P, side, fwd=40, abd=26, elbow=128, roll=s * -10, yaw=-14)
            hand(P, side, 85, thumb=60)
            rot(P, side + "Hand", 0, 0, 0)
        return P
    g = stance(pose(r))
    g2 = copy(g)
    g2["root"] = g["root"] + np.array([0, 0, -0.02]) * L
    rot(g2, "Head", -10, 0, 6)

    def jab(P):
        P = copy(P)
        P["root"] = P["root"] + np.array([0, -0.04, 0]) * L
        rot(P, "Hips", 6, 0, -30)
        rot(P, "Spine1", 2, 0, -2)
        arm(P, "Left", fwd=86, abd=8, elbow=4, roll=0, yaw=-12)
        arm(P, "Right", fwd=48, abd=22, elbow=132, yaw=-16)
        return P

    def cross(P):
        P = copy(P)
        P["root"] = P["root"] + np.array([0.02, -0.07, -0.01]) * L
        rot(P, "Hips", 8, 0, 14)
        rot(P, "Spine", 6, 0, 12)
        rot(P, "Spine1", 4, 0, 10)
        rot(P, "Neck", -6, 0, -14)
        rot(P, "Head", -6, 0, -14)
        arm(P, "Right", fwd=86, abd=6, elbow=4, roll=0, yaw=-14)
        arm(P, "Left", fwd=46, abd=34, elbow=132, yaw=-6)
        leg(P, r, "Right", x=-0.04, y=0.20, yaw=8, pitch=40, out=6)
        return P
    keys = [(0, g), (6, g2), (10, jab(g)), (16, g), (21, jab(g)), (27, g2), (32, g), (37, cross(g)),
            (46, g), (54, g2), (60, copy(g))]
    return 60, reach_fix(r, interp(keys, 60), cyclic=True)


def kick(r):
    """front kick with the back leg: chamber, snap out, re-chamber, step back down"""
    L = r.legL

    def stance(P):
        P["root"] = np.array([0.0, 0.03, -0.08]) * L
        rot(P, "Hips", 4, 0, -16)
        rot(P, "Spine", 2, 0, 6)
        rot(P, "Head", -4, 0, 10)
        leg(P, r, "Left", x=0.02, y=-0.16, yaw=12, out=10)
        leg(P, r, "Right", x=-0.04, y=0.18, yaw=-24, out=10)
        for side, s in SIDES:
            arm(P, side, fwd=38, abd=26, elbow=124, yaw=-12)
            hand(P, side, 85, thumb=60)
        return P
    g = stance(pose(r))
    ch = copy(g)  # chamber: knee up
    ch["root"] = np.array([0.0, -0.06, -0.06]) * L
    rot(ch, "Hips", -8, 0, -4)
    rot(ch, "Spine", -4, 0, 2)
    leg(ch, r, "Left", x=0.02, y=-0.16, yaw=20, out=10)
    leg(ch, r, "Right", x=-0.03, y=-0.32, z=0.42, yaw=0, pitch=55, out=0)
    arm(ch, "Right", fwd=10, abd=30, elbow=60)
    arm(ch, "Left", fwd=50, abd=24, elbow=120, yaw=-12)
    k = copy(ch)  # snap
    k["root"] = np.array([0.0, -0.04, -0.05]) * L
    rot(k, "Hips", -16, 0, -2)
    rot(k, "Spine", -6, 0, 0)
    leg(k, r, "Right", x=-0.03, y=-0.86, z=0.62, yaw=0, pitch=-30, out=0)
    arm(k, "Right", fwd=-25, abd=30, elbow=40)
    keys = [(0, g), (6, copy(g)), (14, ch), (18, k), (23, copy(k)), (30, ch), (40, g), (50, copy(g))]
    return 50, reach_fix(r, interp(keys, 50), cyclic=True)


def dance(r):
    """16 beats at 120 bpm: step-touch with claps, disco points, an arm wave with a body roll,
    a spin on the toes and a finishing pose"""
    L = r.legL
    B = 15  # frames per beat
    w = 0.08  # extra stance width
    a = 0.26  # side step
    keys = []

    def groove(down=True, hx=0.0, lx=0.0, rx=0.0):
        P = pose(r, drop=0.07 if down else 0.03, curl=30)
        P["root"][0] = hx * L
        leg(P, r, "Left", x=w + lx, yaw=10, out=12)
        leg(P, r, "Right", x=-w + rx, yaw=-10, out=12)
        rot(P, "Hips", 4 if down else 2)
        rot(P, "Spine2", -3 if down else 0)
        rot(P, "Head", 8 if down else -2)
        for side, s in SIDES:
            arm(P, side, fwd=30, abd=20, elbow=95 if down else 80, yaw=-8)
            hand(P, side, 60, thumb=40)
        return P

    def clap(P):
        for side, s in SIDES:
            arm(P, side, fwd=72, abd=8, yaw=-34, elbow=58, roll=s * -20)
            hand(P, side, 6, thumb=10)
        return P

    def snap_out(P, side, s):
        arm(P, side, fwd=20, abd=110, elbow=70, roll=-s * 0 - 95, yaw=10)
        hand(P, side, 50, point=True)
        return P
    # --- beats 0-4: step-touch right and back, clap on the touches
    keys.append((0, groove()))
    p = groove(False, hx=-0.06, rx=-a / 2)
    leg(p, r, "Right", x=-w - a / 2, z=0.07, yaw=-10, pitch=15)
    keys.append((B // 2, p))
    p = groove(True, hx=-a * 0.55, rx=-a)
    rot(p, "Hips", 4, -6, 0)
    snap_out(p, "Right", -1)
    keys.append((B, p))
    p = groove(False, hx=-a * 0.6, rx=-a, lx=-a / 2)
    leg(p, r, "Left", x=w - a / 2, z=0.08, yaw=10, pitch=20)
    keys.append((B + B // 2, p))
    p = clap(groove(True, hx=-a * 0.7, rx=-a, lx=-a + 0.03))
    leg(p, r, "Left", x=w - a + 0.03, yaw=0, pitch=35)
    rot(p, "Head", 10, 0, -10)
    keys.append((2 * B, p))
    p = groove(False, hx=-a * 0.3, rx=-a, lx=-a / 2)
    leg(p, r, "Left", x=w - a / 2, z=0.08, yaw=10, pitch=20)
    keys.append((2 * B + B // 2, p))
    p = groove(True, hx=0.05, rx=-a)
    rot(p, "Hips", 4, 6, 0)
    snap_out(p, "Left", 1)
    keys.append((3 * B, p))
    p = groove(False, hx=0.02, rx=-a / 2)
    leg(p, r, "Right", x=-w - a / 2, z=0.07, yaw=-10, pitch=15)
    keys.append((3 * B + B // 2, p))
    p = clap(groove(True, hx=0.0))
    leg(p, r, "Right", x=-w + 0.0, pitch=35)
    rot(p, "Head", 10, 0, 10)
    keys.append((4 * B, p))
    # --- beats 4-8: disco points, hips swinging
    for i in range(4):
        f = (4 + i) * B
        up_ = i % 2 == 0
        p = groove(True, hx=(-0.06 if up_ else 0.06))
        rot(p, "Hips", 4, (-8 if up_ else 8), (-10 if up_ else 10))
        rot(p, "Spine1", 0, (5 if up_ else -5), (6 if up_ else -6))
        if up_:
            arm(p, "Right", fwd=18, abd=148, elbow=0, roll=0, yaw=0)
            rot(p, "Neck", -8, 0, -10)
            rot(p, "Head", -14, -6, -14)
        else:
            arm(p, "Right", fwd=38, abd=0, elbow=0, yaw=-38)
            rot(p, "Neck", 8, 0, 10)
            rot(p, "Head", 14, 4, 14)
        hand(p, "Right", 70, point=True, thumb=50)
        arm(p, "Left", fwd=-12, abd=42, elbow=112, roll=60, yaw=10)  # hand on the hip
        hand(p, "Left", 30)
        keys.append((f + 3, p))
        q = copy(p)
        q["root"][2] += 0.04 * L
        rot(q, "Head", -2)
        keys.append((f + B // 2 + 2, q))
    # --- beats 8-12: arm wave through both arms and a body roll
    for f in range(8 * B, 12 * B + 1, 3):
        u = (f - 8 * B) / (4 * B)
        ph = 2 * math.pi * u * 2
        p = groove(True)
        p["root"] = np.array([0.0, 0.04 * math.sin(ph - 1.8), -0.08 + 0.025 * math.cos(ph)]) * L
        rot(p, "Hips", 6 + 10 * math.sin(ph - 1.8))
        rot(p, "Spine", 3 + 9 * math.sin(ph - 1.2))
        rot(p, "Spine1", 9 * math.sin(ph - 0.6))
        rot(p, "Spine2", -4 + 12 * math.sin(ph))
        rot(p, "Neck", -6 * math.sin(ph + 0.6))
        rot(p, "Head", -8 * math.sin(ph + 1.2))
        # a wave left hand -> right hand in the first two beats, back in the last two
        dirn = 1 if u < 0.5 else -1
        uu = (u * 2) % 1.0
        for side, s in SIDES:
            pos = (0.0 if s > 0 else 1.0) if dirn > 0 else (1.0 if s > 0 else 0.0)
            def wv(o):
                x = (uu - pos * 0.5 - o) * 2.6
                return math.exp(-x * x * 8) if -1.5 < x < 1.5 else 0.0
            arm(p, side, fwd=6, abd=84 + 38 * wv(0.12 if dirn > 0 else 0.0),
                elbow=-60 * wv(0.06) + 45 * wv(0.0 if dirn > 0 else 0.12), roll=95, yaw=0)
            rot(p, side + "Hand", 0, s * (-50 * wv(0.0) + 40 * wv(0.1)), 0)
            rot(p, side + "Shoulder", 0, -s * 14 * wv(0.18 if dirn > 0 else -0.06), 0)
            hand(p, side, 10, thumb=10)
        keys.append((f, p))
    # --- beats 12-14: wind up, then a jump-turn: a full spin in the air, landing in place
    def spin_feet(P, fa, z=0.0, pitch=0.0):
        for side, s in SIDES:
            if side not in r.legs:
                continue
            rest = r.legs[side]["c0"][:2] - r.h0[r.hips][:2]
            rel = np.array([rest[0] + s * w * L, rest[1]])
            off = (_rz(fa)[:2, :2] @ rel - rest) / L
            leg(P, r, side, x=off[0], y=off[1], z=z, yaw=fa + s * 10, pitch=pitch, out=12)
    p = groove(True)
    p["root"][2] -= 0.06 * L
    for side, s in SIDES:
        arm(p, side, fwd=40, abd=50, elbow=90, yaw=20)
    rot(p, "Hips", 8, 0, 28)
    rot(p, "Spine1", 0, 0, 14)
    rot(p, "Head", 4, 0, -20)
    keys.append((12 * B + 4, p))
    p2 = copy(p)
    p2["root"][2] -= 0.04 * L
    keys.append((12 * B + 9, p2))
    t0, t1 = 12 * B + 11, 14 * B - 1
    for f in range(t0, t1 + 1, 2):
        u = (f - t0) / (t1 - t0)
        air = math.sin(math.pi * u)
        fa = _lerp(0, -360, _ss((u - 0.12) / 0.76))
        q = groove(False)
        q["root"] = np.array([0, 0, -0.05 + 0.20 * air]) * L
        rot(q, "Hips", 2, 0, _lerp(28, -360, _ss(u)))
        rot(q, "Spine1", 0, 0, 8 * air)
        rot(q, "Head", -4, 0, -24 * air)
        spin_feet(q, fa, z=0.16 * air ** 1.5, pitch=30 * air)
        for side, s in SIDES:
            arm(q, side, fwd=58, abd=18, elbow=125, yaw=-32)
            hand(q, side, 75, thumb=50)
        keys.append((f, q))
    # --- beats 14-16: hit the pose, hold, melt back into the groove
    po = groove(False)
    po["root"] = np.array([0.04, 0.02, -0.04]) * L
    rot(po, "Hips", -4, 6, -360)
    rot(po, "Spine", -3, 0, 0)
    rot(po, "Spine2", -10, 0, 0)
    rot(po, "Neck", -8, 0, 0)
    rot(po, "Head", -14, 4, 0)
    for side, s in SIDES:
        arm(po, side, fwd=14, abd=138, elbow=4, yaw=0, roll=0)
        hand(po, side, 0, thumb=0)
    leg(po, r, "Left", x=w, yaw=10 - 360, out=12)
    leg(po, r, "Right", x=-w - 0.22, yaw=-30 - 360, pitch=40, out=4)
    keys.append((14 * B + 4, po))
    keys.append((15 * B + 6, copy(po)))
    end = groove()
    rot(end, "Hips", 4, 0, -360)
    for side in ("Left", "Right"):
        if side in end["legs"]:
            end["legs"][side]["yaw"] -= 360
    keys.append((16 * B, end))
    n = 16 * B
    return n, reach_fix(r, interp(keys, n))


BUILDERS = {"idle": idle, "walk": walk, "run": run, "jump": jump, "sit": sit, "squat": squat,
            "wave": wave, "dance": dance, "punch": punch, "kick": kick}


def build(key, r):
    """(n, poses): n frames that loop; poses has n + 1 entries (the last closes the loop)"""
    return BUILDERS[key](r)


def bake(r, poses):
    """per frame: bone quaternions (w, x, y, z) in Blender's pose-bone convention, the hips
    location in the hips bone's space and the armature-space delta of every bone (3x4)"""
    n, nb = len(poses), len(r.names)
    Q = np.zeros((n, nb, 4))
    D = np.zeros((n, nb, 3, 4))
    loc = np.zeros((n, 3))
    for f, P in enumerate(poses):
        W, Hd = r.solve(P)
        for i in range(nb):
            p = r.par[i]
            Rl = W[i] if p < 0 else W[p].T @ W[i]
            q = _quat(r.M[i].T @ Rl @ r.M[i])
            if f and float(q @ Q[f - 1, i]) < 0:
                q = -q
            Q[f, i] = q
            D[f, i, :, :3] = W[i]
            D[f, i, :, 3] = Hd[i] - W[i] @ r.h0[i]
        loc[f] = r.M[r.hips].T @ (Hd[r.hips] - r.h0[r.hips])
    return Q, loc, D
