"""
Rigsmith AutoRig 3D viewport (tkinter + OpenGL)

Reads the .npz written by the engine (autorig_core.py --view) and shows the mesh, bones, weight colours and test animation.
Coordinates are Blender world coordinates as they are (Z up, front -Y).

Controls: left drag = orbit, right/middle drag = pan, wheel = zoom, F = frame all, double click = one of several views big
"""
import math
import os
import tkinter as tk

import numpy as np

try:
    from OpenGL import GL
    from pyopengltk import OpenGLFrame
    HAVE_GL = True
    GL_ERROR = None
except Exception as e:  # without the libraries the GUI shows install instructions instead
    HAVE_GL = False
    GL_ERROR = str(e)
    OpenGLFrame = object

PALETTE = np.array([
    [0.90, 0.30, 0.30], [0.95, 0.60, 0.20], [0.95, 0.85, 0.25], [0.55, 0.85, 0.30],
    [0.25, 0.75, 0.55], [0.25, 0.70, 0.90], [0.35, 0.45, 0.95], [0.65, 0.40, 0.95],
    [0.90, 0.40, 0.80], [0.85, 0.55, 0.55], [0.60, 0.80, 0.80], [0.80, 0.80, 0.50],
], np.float32)

# (yaw, pitch, perspective)
VIEWS = {
    "persp": (35.0, 18.0, True),
    "front": (0.0, 0.0, False),
    "back": (180.0, 0.0, False),
    "right": (90.0, 0.0, False),
    "left": (-90.0, 0.0, False),
    "top": (0.0, 90.0, False),
    "bottom": (0.0, -90.0, False),
}


# the names of the views and the screen layouts, the same as in the other programs of Actorsmith Studio
VIEW_NAMES = {"persp": "Perspective", "top": "Top", "bottom": "Bottom", "front": "Front", "back": "Back",
              "right": "Side (Right)", "left": "Side (Left)"}
# key -> (label, rectangles of the views, what the added views show at first); the first rectangle is the main view
LAYOUTS = {
    "1": ("1 View", [(0, 0, 1, 1)], []),
    "2h": ("2 Views: side by side", [(0, 0, .5, 1), (.5, 0, .5, 1)], ["right"]),
    "2v": ("2 Views: one above the other", [(0, 0, 1, .5), (0, .5, 1, .5)], ["top"]),
    "3l": ("3 Views: big on the left", [(0, 0, .6, 1), (.6, 0, .4, .5), (.6, .5, .4, .5)], ["top", "right"]),
    "3t": ("3 Views: big on top", [(0, 0, 1, .6), (0, .6, .5, .4), (.5, .6, .5, .4)], ["right", "front"]),
    "3c": ("3 Views: three columns", [(1 / 3, 0, 1 / 3, 1), (0, 0, 1 / 3, 1), (2 / 3, 0, 1 / 3, 1)], ["front", "right"]),
    "4": ("4 Views: 2 x 2", [(.5, 0, .5, .5), (0, 0, .5, .5), (0, .5, .5, .5), (.5, .5, .5, .5)], ["top", "right", "bottom"]),
}
BACKGROUND = (0.16, 0.17, 0.19)


def transport_icon(kind, size, colour=(0xec, 0xec, 0xec)):
    """A playback icon as PNG data for tk.PhotoImage: first, back, reverse, play, pause, next, last. Drawn as shapes,
    the same in every program (the characters for them come out as emoji on Windows)."""
    import base64
    import struct
    import zlib
    tri = lambda x0, x1: lambda x, y: 0 <= (x - x0) / (x1 - x0) <= 1 and abs(y - 16) <= 8 * (1 - (x - x0) / (x1 - x0))
    box = lambda x0, w: lambda x, y: x0 <= x <= x0 + w and 8 <= y <= 24
    parts = dict(play=[tri(11, 24)], reverse=[tri(21, 8)], pause=[box(10, 4), box(18, 4)], first=[box(8, 3), tri(23, 11)],
                 last=[tri(9, 21), box(21, 3)], back=[tri(19, 9), box(21, 2.5)], next=[box(8.5, 2.5), tri(13, 23)],
                 down=[lambda x, y: abs(x - 16) <= 7 and abs(y - 20 + abs(x - 16)) <= 2],
                 knob=[lambda x, y: (x - 16) ** 2 + (y - 16) ** 2 <= 256])[kind]
    n, u, rows = 4, 32.0 / size, b""
    for j in range(size):
        rows += b"\0"
        for i in range(size):
            hits = sum(any(p((i + (a + .5) / n) * u, (j + (b + .5) / n) * u) for p in parts) for a in range(n) for b in range(n))
            rows += bytes((*colour, 255 * hits // (n * n)))
    chunk = lambda tag, data: struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
                            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


class SeekBar(tk.Canvas):
    """The position in the playback bar: a click jumps there, a drag moves it. The same look as in the other programs."""

    def __init__(self, parent, k, bg, seek):
        super().__init__(parent, height=int(18 * k), width=int(60 * k), bg=bg, highlightthickness=0, bd=0)
        self.k, self.seek, self.first, self.last, self.now = k, seek, 0, 0, 0
        self.knob = tk.PhotoImage(data=transport_icon("knob", int(10 * k), (0xe6, 0xe6, 0xe6)))
        self.bind("<Configure>", lambda e: self.show())
        self.bind("<Button-1>", self.pick)
        self.bind("<B1-Motion>", self.pick)

    def show(self, now=None, first=None, last=None):
        self.now = self.now if now is None else now
        self.first = self.first if first is None else first
        self.last = self.last if last is None else last
        r, y, w = self.knob.width() / 2, self.winfo_height() / 2, max(self.winfo_width(), 20)
        x = r + (w - 2 * r) * (self.now - self.first) / max(self.last - self.first, 1)
        self.delete("all")
        for a, b, colour in ((r, w - r, "#101010"), (r, x, "#4a4a4a")):
            if b > a:
                self.create_line(a, y, b, y, fill=colour, width=int(4 * self.k), capstyle="round")
        self.create_image(x, y, image=self.knob)

    def pick(self, e):
        r = self.knob.width() / 2
        if self.last > self.first:
            part = (e.x - r) / max(self.winfo_width() - 2 * r, 1)
            self.seek(self.first + round(min(max(part, 0.0), 1.0) * (self.last - self.first)))


class Views:
    """Several views of one model in a frame. The main view does everything; the others show what it shows, each with its
    own camera. They are made when a layout first needs them."""

    def __init__(self, holder, main, on_new=None):
        self.holder, self.main, self.on_new = holder, main, on_new
        self.key, self.big, self.kinds = "1", None, {}
        main.on_double = self.toggle_big
        self.arrange()

    def set(self, key):
        self.key, self.big = key if key in LAYOUTS else "1", None
        kinds = LAYOUTS[self.key][2]
        while len(self.main.mirrors) < len(kinds):
            v = Viewport(self.holder, bg=self.main.bgc)
            v.is_mirror, v.on_double = True, self.toggle_big
            self.main.mirrors.append(v)
            if self.on_new:
                self.on_new(v)
        for v, kind in zip(self.main.mirrors, kinds):
            v.set_view(kind)
        self.arrange()

    def toggle_big(self, view):
        """Double click: that view alone, or back to all of them. With one view: reset it."""
        if self.key == "1":
            return view.reset_view()
        self.big = None if self.big is not None else view
        self.arrange()

    def arrange(self):
        rects = LAYOUTS[self.key][1]
        for i, v in enumerate([self.main] + self.main.mirrors):
            shown = i < len(rects) and self.big in (None, v)
            v.show_axes = self.key == "1" or self.big is v
            if not shown:
                v.place_forget()
                continue
            x, y, w, h = (0, 0, 1, 1) if self.big is v else rects[i]
            gap = 0 if self.big is v else 1  # a thin line between the views
            v.place(relx=x, rely=y, relwidth=w, relheight=h, x=gap if x else 0, y=gap if y else 0,
                    width=-gap if x else 0, height=-gap if y else 0)
        self.main.request()


def load_view(path):
    d = np.load(path, allow_pickle=False)
    m = {k: d[k] for k in d.files}
    m["V"] = np.ascontiguousarray(m["V"], np.float32)
    m["T"] = np.ascontiguousarray(m["T"], np.uint32)
    m["C"] = np.ascontiguousarray(np.clip(m["C"], 0, 1), np.float32)
    idx = m["idx"].astype(np.int64)
    w = m["w"].astype(np.float32)
    nb = len(m["names"]) if "names" in m else 0
    s = w.sum(1, keepdims=True)
    static = (s[:, 0] <= 1e-6) | (idx < 0).all(1)
    w = np.where(s > 1e-6, w / np.maximum(s, 1e-6), 0)
    idx = np.where(idx < 0, nb, idx)  # nb = identity slot (static vertices)
    idx[static, 0] = nb
    w[static] = 0
    w[static, 0] = 1
    m["sidx"], m["sw"] = idx, w
    # weight colours
    pal = np.vstack([PALETTE[np.arange(max(nb, 1)) % len(PALETTE)], [[0.55, 0.55, 0.55]]])
    m["WC"] = np.ascontiguousarray(np.einsum("nk,nkc->nc", w, pal[idx]), np.float32)
    return m


def turned(m, R):
    """copy of an unrigged model rotated by R (3x3) about its bounding-box centre, kept on its
    floor -- the same transform the engine applies for --turn"""
    V = m["V"].astype(np.float64)
    c = 0.5 * (V.min(0) + V.max(0))
    P = (V - c) @ np.asarray(R, float).T + c
    P[:, 2] += V[:, 2].min() - P[:, 2].min()
    out = {k: v for k, v in m.items() if k != "N0"}
    out["V"] = np.ascontiguousarray(P, np.float32)
    return out


def vertex_normals(V, T):
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    fn = np.cross(b - a, c - a)
    N = np.zeros_like(V)
    flat = T.reshape(-1)
    for k in range(3):
        rep = np.repeat(fn[:, k], 3)
        N[:, k] = np.bincount(flat, weights=rep, minlength=len(V))
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return np.ascontiguousarray(N, np.float32)


_JOINT_LABEL = {
    "Hips": "Pelvis", "Spine": "Lower Spine", "Spine1": "Middle Spine", "Spine2": "Chest",
    "Neck": "Neck", "Head": "Head (skull base)", "HeadTop": "Head Top",
    "Shoulder": "Collarbone", "Arm": "Shoulder", "ForeArm": "Elbow", "Hand": "Wrist",
    "HandEnd": "Hand End", "UpLeg": "Hip", "Leg": "Knee", "Foot": "Ankle",
    "ToeBase": "Toe Base", "ToeEnd": "Toe Tip",
}
_KNUCKLE = {1: "base", 2: "middle", 3: "end", 4: "tip"}


def joint_label(name):
    """'LeftForeArm' -> 'Left Elbow', 'RightHandIndex4' -> 'Right Index tip'"""
    side = ""
    for s_ in ("Left", "Right"):
        if name.startswith(s_):
            side, rest = s_ + " ", name[len(s_):]
            break
    else:
        rest = name
    if rest.startswith("Hand") and rest[-1:].isdigit() and len(rest) > 5:
        return f"{side}{rest[4:-1]} {_KNUCKLE.get(int(rest[-1]), rest[-1])}"
    return side + _JOINT_LABEL.get(rest, rest)


class Viewport(OpenGLFrame):
    def __init__(self, parent, bg=BACKGROUND, on_change=None, **kw):
        super().__init__(parent, **kw)
        self.bgc = bg
        self.on_change = on_change
        self.model = None
        self.frame = 0
        self.show_mesh = True
        self.show_bones = True
        self.show_weights = False
        self.wire = False
        self.show_grid = True
        self.show_trail = True   # animation player: the way of the hips on the floor
        self.show_axes = True    # the X Y Z cross at the bottom right
        self.mirrors = []        # more views of the same model (see Views): they show what this one shows
        self.is_mirror = False
        self.on_double = None    # double click outside joint editing
        self._kept = False
        self.show_front = True  # blue arrow on the floor pointing to the front (-Y)
        # joint editing: click a joint dot and drag it (in the plane facing the camera)
        self.edit = False
        self.anim_at_zero = False  # frame 0 shows the rest pose unless this is an animation player
        self.follow = False  # camera moves with the hips (clips with root motion)
        self.mirror = True       # move the Left/Right partner joint as a mirror image
        self.jsel = None         # index of the selected joint
        self.jaxis = None        # axis arrow / ring being dragged / hovered (0 X, 1 Y, 2 Z)
        self.jgroup = set()      # all selected joints (with jsel) when more than one: double-click, Shift+click, box
        self._box = None         # Shift / Ctrl + drag: (x0, y0, x1, y1, "add" / "remove") selection rectangle
        self.gizmo = "move"      # W: move arrows, E: rotation rings
        self.gizmo_frac = 0.12   # gizmo size as a share of the viewport height
        self._jtree = None
        self._undo, self._redo = [], []  # joint position history (Ctrl+Z / Ctrl+Shift+Z)
        self._before = None
        self.on_edit = None      # called with the viewport after a joint moved / was selected
        self.playing = False
        self._play_job = None
        self.speed = 1.0         # playback speed (0.1 - 2)
        self.direction = 1       # 1 forward, -1 backwards
        self.repeat = True       # start again at the end of the clip or the loop range
        self.loop = None         # (first, last) frame range played in a loop, or None for the whole clip
        self._acc = 0.0
        # weight painting (after rigging): left drag paints the weight of paint_bone
        self.paint = False
        self.paint_bone = None
        self.paint_mode = "add"  # add / subtract / smooth
        self.brush_px = 40
        self.brush_strength = 0.5
        self.on_paint = None     # called after each stroke
        self._brush_at = None
        self._pw = None          # dense painted weights (vertices x bones)
        self._paint_undo, self._paint_redo = [], []
        self._pending = False
        self.view_name = "persp"
        self.lock_view = False   # Front / Back / ... views: left drag pans instead of orbiting
        self.yaw, self.pitch, self.persp = VIEWS["persp"]
        self.target = np.zeros(3)
        self.dist = 3.0
        self.size = 1.0
        self.zmin = 0.0
        self._posed = None
        self._drag = None
        self.bind("<ButtonPress-1>", lambda e: self._press(e, "rot"))
        self.bind("<Motion>", self._hover, add="+")
        self.bind("<Leave>", lambda e: self._show_tip(None))
        # name tags: one follows the mouse over a joint, one stays on the selected joint
        tag = dict(font=("Segoe UI", 9), bd=0, padx=6, pady=2)
        self._tip = tk.Label(self, bg="#20232a", fg="#e8e8e8", **tag)
        self._seltag = tk.Label(self, bg="#5a4d12", fg="#fff3b0", **dict(tag, font=("Segoe UI Semibold", 9)))
        self._seltag_at = None
        # the name of the view, bottom left; a click opens the list of views
        k = self.winfo_fpixels("1i") / 96.0
        self._viewtag = tk.Label(self, text="Perspective  ▾", bg="#1e2024", fg="#c8ccd4", cursor="hand2",
                                 **dict(tag, padx=int(10 * k), pady=int(3 * k), font=("Segoe UI Semibold", 9)))
        self._viewtag.place(x=int(8 * k), rely=1.0, y=-int(6 * k), anchor="sw")
        self._viewtag.bind("<Button-1>", lambda e: self._choose_view())
        self._viewtag.bind("<Enter>", lambda e: self._viewtag.configure(bg="#282c34", fg="#ffffff"))
        self._viewtag.bind("<Leave>", lambda e: self._viewtag.configure(bg="#1e2024", fg="#c8ccd4"))
        self._click_at = None
        self.after(50, self._clip_children)
        self.bind("<Escape>", lambda e: self.deselect())
        self.bind("<ButtonPress-2>", lambda e: self._press(e, "pan"))
        self.bind("<ButtonPress-3>", lambda e: self._press(e, "pan"))
        for b in (1, 2, 3):
            self.bind(f"<B{b}-Motion>", self._motion)
            self.bind(f"<ButtonRelease-{b}>", self._release)
        self.bind("<MouseWheel>", self._wheel)
        self.bind("<Enter>", lambda e: self.focus_set())
        self.bind("<KeyPress-f>", lambda e: self.frame_all())
        self.bind("<KeyPress-F>", lambda e: self.frame_all())
        self.bind("<KeyPress-w>", lambda e: self.set_gizmo("move"))
        self.bind("<KeyPress-e>", lambda e: self.set_gizmo("rotate"))
        self.bind("<Double-Button-1>", self._double)

    # ------------------------------------------------------------ data
    def set_model(self, m, keep_camera=False):
        self.stop()
        if m is not None and "jpos" in m and "jpos0" not in m:
            m["jpos"] = np.array(m["jpos"], np.float32)
            m["jpos0"] = m["jpos"].copy()
        self.jsel = None
        self.jgroup = set()
        self._jtree = None
        self._undo, self._redo, self._before = [], [], None
        self.model = m
        self._kept = keep_camera
        self.frame = 0
        self._posed = None
        if m is not None and not keep_camera:
            self.frame_all()
        self.request()

    @property
    def has_rig(self):
        return self.model is not None and "anim" in self.model

    @property
    def n_frames(self):
        return len(self.model["anim"]) if self.has_rig else 0

    def frame_all(self):
        m = self.model
        if m is None:
            return
        lo, hi = m["V"].min(0), m["V"].max(0)
        self.target = (lo + hi) / 2
        self.size = float(np.linalg.norm(hi - lo)) or 1.0
        self.zmin = float(lo[2])
        self.dist = self.size * 1.25
        self.request()

    def set_view(self, name):
        self.view_name = name
        self.yaw, self.pitch, self.persp = VIEWS[name]
        self.request()
        self._changed()

    def reset_view(self):
        """The camera as it was at the start: the view's own direction, the whole model (or its way) in sight."""
        self.set_view(self.view_name if self.view_name in VIEWS else "persp")
        self.fit_path() if self.anim_at_zero and not self.follow else self.frame_all()

    def _choose_view(self):
        menu, now = tk.Menu(self, tearoff=False, font=("Segoe UI", 9), bg="#242424", fg="#c8c8c8", activebackground="#0070e0", activeforeground="#ffffff",
                            selectcolor="#c8c8c8", bd=0, relief="flat"), tk.StringVar(self, value=self.view_name)
        for name, text in VIEW_NAMES.items():
            menu.add_radiobutton(label=text, variable=now, value=name, command=lambda name=name: self.set_view(name))
        menu.now = now
        menu.tk_popup(self._viewtag.winfo_rootx(), self._viewtag.winfo_rooty() + self._viewtag.winfo_height())

    def _mirror_of(self, main):
        """Show what the main view shows, from this view's own camera."""
        new, old = self.model is not main.model, self.frame
        self.model = main.model
        if self.model is None:
            return self.request()
        if new:
            self.frame_all()
            if main.anim_at_zero and not main.follow:
                self.anim_at_zero = True
                self.fit_path()
        for name in ("frame", "show_mesh", "show_bones", "show_weights", "show_grid", "show_trail", "wire", "lock_view",
                     "anim_at_zero", "follow", "zmin"):
            setattr(self, name, getattr(main, name))
        if self.follow and self.anim_at_zero and not new and self.frame != old:
            p = self.hip_path()
            d = p[self.frame] - p[old]
            self.target = self.target + np.array([d[0], d[1], 0.0], np.float32)
        self._posed = main._pose()  # posed once, drawn in every view
        self.request()

    # ------------------------------------------------------------ animation
    def hip_path(self):
        """hips position per frame of the current clip (world)"""
        m = self.model
        if not self.has_rig:
            return None
        names = [str(x) for x in m.get("names", [])]
        i = names.index("Hips") if "Hips" in names else 0
        A = m["anim"][:, i]
        return np.einsum("fij,j->fi", A[:, :, :3], m["head"][i]) + A[:, :, 3]

    def travels(self):
        p = self.hip_path()
        return p is not None and float(np.linalg.norm((p.max(0) - p.min(0))[:2])) > 0.25 * self.size

    def fit_path(self):
        """frame the whole clip: the character stays in view while it walks / runs / jumps"""
        self.frame_all()
        p = self.hip_path()
        if p is None or not self.travels():
            return
        lo, hi = p.min(0), p.max(0)
        mid = (lo + hi) / 2
        self.target = np.array([mid[0], mid[1], self.target[2]], np.float32)
        span = float(np.linalg.norm((hi - lo)[:2]))
        self.dist = self.size * 1.2 + span * 0.95
        self.request()

    def set_frame(self, f):
        if not self.has_rig:
            return
        old = self.frame
        self.frame = int(f) % self.n_frames
        if self.follow and self.anim_at_zero:
            p = self.hip_path()
            d = p[self.frame] - p[old]
            self.target = self.target + np.array([d[0], d[1], 0.0], np.float32)
        self._posed = None
        self.request()
        self._changed()

    def span(self):
        """(first, last) frame that is played: the loop range or the whole clip"""
        n = self.n_frames
        a, b = self.loop if self.loop else (0, n - 1)
        a, b = max(0, min(a, n - 1)), max(0, min(b, n - 1))
        return min(a, b), max(a, b)

    def next_frame(self, k=1):
        """frame k steps ahead, wrapping inside the loop range (or the whole clip)"""
        a, b = self.span()
        f = self.frame + k
        if f < a or f > b:
            f = a + (f - a) % (b - a + 1)
        return f

    def play(self, fps=30):
        if not self.has_rig or self.playing or self.edit or self.paint:
            return
        self.playing = True
        step = max(1, int(1000 / fps))
        self._acc = 0.0

        def tick():
            if not self.playing:
                return
            self._acc += self.speed
            k = int(self._acc)
            self._acc -= k
            if k:
                a, b = self.span()
                f = self.frame + k * self.direction
                if not self.repeat and (f >= b if self.direction > 0 else f <= a):
                    self.set_frame(b if self.direction > 0 else a)
                    self._play_job = None
                    return self.stop()
                self.set_frame(self.next_frame(k * self.direction))
            self._play_job = self.after(step, tick)
        tick()
        self._changed()

    def stop(self):
        self.playing = False
        if self._play_job:
            try:
                self.after_cancel(self._play_job)
            except Exception:
                pass
            self._play_job = None
        self._changed()

    def toggle_play(self, direction=1):
        """Play in a direction (1 forward, -1 backwards), or pause when it is already playing that way."""
        if self.playing and direction == self.direction:
            return self.stop()
        self.stop()
        self.direction = direction
        a, b = self.span() if self.has_rig else (0, 0)
        if not self.repeat and self.frame == (b if direction > 0 else a):  # at the end: start over
            self.set_frame(a if direction > 0 else b)
        self.play()

    def seek(self, f):
        """go to a frame (kept inside the clip); playing stops"""
        if self.has_rig:
            self.stop()
            self.set_frame(max(0, min(int(f), self.n_frames - 1)))

    def _changed(self):
        if self.on_change:
            self.on_change(self)

    def _pose(self):
        """(vertices, normals, bone heads, bone tails) of the current frame"""
        if self._posed is not None:
            return self._posed
        m = self.model
        V = m["V"]
        if self.has_rig and (self.frame > 0 or self.anim_at_zero) and not self.edit:
            A = m["anim"][self.frame]
            A = np.concatenate([A, np.eye(4, dtype=np.float32)[None, :3]], 0)
            Mb = np.einsum("nk,nkij->nij", m["sw"], A[m["sidx"]])
            P = np.einsum("nij,nj->ni", Mb[:, :, :3], V) + Mb[:, :, 3]
            P = np.ascontiguousarray(P, np.float32)
            hd = np.einsum("bij,bj->bi", A[:-1, :, :3], m["head"]) + A[:-1, :, 3]
            tl = np.einsum("bij,bj->bi", A[:-1, :, :3], m["tail"]) + A[:-1, :, 3]
        else:
            P = V
            hd, tl = m.get("head"), m.get("tail")
            if "jpos" in m:  # rest pose: bones follow the (possibly edited) joints
                hd, tl = hd.copy(), tl.copy()
                bh, bt = m["bhj"], m["btj"]
                hd[bh >= 0] = m["jpos"][bh[bh >= 0]]
                tl[bt >= 0] = m["jpos"][bt[bt >= 0]]
        if "N0" not in m:
            m["N0"] = vertex_normals(V, m["T"])
        N = m["N0"] if P is V else vertex_normals(P, m["T"])
        self._posed = (P, N, hd, tl)
        return self._posed

    # ------------------------------------------------------------ input
    @property
    def can_edit(self):
        return self.model is not None and "jpos" in self.model

    @property
    def joints_changed(self):
        return self.can_edit and not np.allclose(self.model["jpos"], self.model["jpos0"])

    def _clip_children(self):
        """Windows: keep OpenGL from painting over the name tags (child windows)"""
        if os.name != "nt":
            return
        try:
            import ctypes
            u = ctypes.windll.user32
            for h in {self.winfo_id(), u.GetParent(self.winfo_id())}:
                if h:
                    u.SetWindowLongW(h, -16, u.GetWindowLongW(h, -16) | 0x02000000)  # WS_CLIPCHILDREN
            for lbl in (self._tip, self._seltag, self._viewtag):
                lbl.update_idletasks()
                h = lbl.winfo_id()
                u.SetWindowLongW(h, -16, u.GetWindowLongW(h, -16) | 0x04000000)  # WS_CLIPSIBLINGS
        except Exception:
            pass

    def set_gizmo(self, mode):
        if mode != self.gizmo:
            self.gizmo = mode
            self.jaxis = None
            self.request()
            self._edited()

    def children_of(self):
        """joint index -> joint indices directly below it (from the bones)"""
        if self._jtree is None:
            m = self.model
            bh, bt, par = m["bhj"], m["btj"], m["parent"]
            up = {}

            def above(a, b):  # is b above a (or a itself)?
                while a is not None:
                    if a == b:
                        return True
                    a = up.get(a)
                return False
            for b in range(len(bh)):
                h, t = int(bh[b]), int(bt[b])
                if h >= 0 and t >= 0 and t != h and t not in up and not above(h, t):
                    up[t] = h
            for b in range(len(bh)):
                h, pb = int(bh[b]), int(par[b])
                if h < 0 or h in up or pb < 0:
                    continue
                q = int(bt[pb]) if int(bt[pb]) >= 0 and int(bt[pb]) != h else int(bh[pb])
                if q >= 0 and q != h and not above(q, h):
                    up[h] = q
            kids = {}
            for c, p_ in up.items():
                kids.setdefault(p_, []).append(c)
            self._jtree = kids
        return self._jtree

    def below(self, i):
        kids, out, todo = self.children_of(), set(), [i]
        while todo:
            for c in kids.get(todo.pop(), []):
                if c not in out:
                    out.add(c)
                    todo.append(c)
        out.discard(i)
        return out

    def _double(self, e):
        if not (self.edit and self.can_edit):
            if self.on_double and not self.paint:
                self._drag = None
                self.on_double(self)
            return
        if e.state & 0x0005:  # a quick second Shift / Ctrl click toggles like the first one, never chain-selects
            return self._press(e, "rot")
        i = self._pick(e.x, e.y)
        if i is None:
            return
        self.jsel = i
        self.jgroup = {i} | self.below(i)
        self._drag = None
        self._seltag_at = None
        self.request()
        self._edited()

    def _set_selection(self, sel, prefer=None):
        """select the joints in sel; the gizmo goes on prefer, else on the current joint if still
        selected, else on the top-most selected joint (the one the others hang from)"""
        sel = set(int(i) for i in sel)
        if not sel:
            self.jsel, self.jgroup = None, set()
        else:
            if prefer in sel:
                p = prefer
            elif self.jsel in sel:
                p = self.jsel
            else:
                tops = [i for i in sel if not any(i in self.below(j) for j in sel if j != i)] or sorted(sel)
                p = min(tops)
            self.jsel = p
            self.jgroup = sel if len(sel) > 1 else set()
        self.jaxis = None
        self._seltag_at = None
        self.request()
        self._edited()

    def selected(self):
        return set(self.jgroup) if self.jgroup else ({self.jsel} if self.jsel is not None else set())

    def _box_select(self, x0, y0, x1, y1, how):
        S, z = self._project(self.model["jpos"].astype(float))
        lo_x, hi_x, lo_y, hi_y = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
        inside = {i for i, (sx, sy) in enumerate(S)
                  if lo_x <= sx <= hi_x and lo_y <= sy <= hi_y and -1.0 <= z[i] <= 1.0}
        cur = self.selected()
        self._set_selection(cur | inside if how == "add" else cur - inside)

    def deselect(self):
        if self.jsel is None and self.jaxis is None and not self.jgroup:
            return
        self.jsel = None
        self.jgroup = set()
        self.jaxis = None
        self.request()
        self._edited()

    def _tag_text(self, i):
        n = str(self.model["jnames"][i])
        lab = joint_label(n)
        t = lab if lab.replace(" ", "") == n else f"{lab}  ·  {n}"
        if i == self.jsel and len(self.jgroup) > 1:
            t += f"  (+{len(self.jgroup) - 1})"
        return t

    def _show_tip(self, i, x=0, y=0):
        if i is None or i == self.jsel:
            self._tip.place_forget()
            return
        self._tip.configure(text=self._tag_text(i))
        self._tip.place(x=x + 14, y=y + 12)
        self._tip.lift()

    def _place_seltag(self):
        """keep the selected joint's name next to it (called after each redraw)"""
        if not (self.edit and self.can_edit) or self.jsel is None:
            if self._seltag_at is not None:
                self._seltag.place_forget()
                self._seltag_at = None
            return
        S, _ = self._project(self.model["jpos"][self.jsel][None].astype(float))
        at = (int(S[0][0]) + 12, int(S[0][1]) - 30, self.jsel, len(self.jgroup))
        if at != self._seltag_at:
            self._seltag.configure(text=self._tag_text(self.jsel))
            self._seltag.place(x=at[0], y=at[1])
            self._seltag.lift()
            self._seltag_at = at

    def joint_name(self, i=None):
        i = self.jsel if i is None else i
        return None if i is None or not self.can_edit else str(self.model["jnames"][i])

    def set_edit(self, on):
        self.edit = bool(on) and self.can_edit
        if self.edit:
            self.stop()
            self.set_frame(0)
            self.show_bones = True
        else:
            self.jsel = None
            self.jgroup = set()
            self.jaxis = None
            self._show_tip(None)
            self._box = None
        self.configure(cursor="")
        self.request()
        self._changed()

    def _record(self, before):
        """one undo step: the joint positions before a change"""
        if before is not None and not np.allclose(before, self.model["jpos"]):
            self._undo.append(before)
            del self._undo[:-200]
            self._redo.clear()

    def _restore(self, src, dst):
        if not (self.edit and self.can_edit and src):
            return False
        dst.append(self.model["jpos"].copy())
        self.model["jpos"][:] = src.pop()
        self._posed = None
        self.request()
        self._edited()
        return True

    def undo(self):
        return self._restore(self._undo, self._redo)

    def redo(self):
        return self._restore(self._redo, self._undo)

    @property
    def can_undo(self):
        return bool(self._undo)

    @property
    def can_redo(self):
        return bool(self._redo)

    def reset_joints(self):
        if self.can_edit:
            before = self.model["jpos"].copy()
            self.model["jpos"][:] = self.model["jpos0"]
            self._record(before)
            self._posed = None
            self.request()
            self._edited()

    def _edited(self):
        if self.on_edit:
            self.on_edit(self)

    def _project(self, pts):
        """world points -> (screen x, y), depth"""
        P, Vm = self._matrices()
        w, h = max(self.winfo_width(), 1), max(self.winfo_height(), 1)
        X = np.c_[pts, np.ones(len(pts))] @ (P @ Vm).T
        X = X[:, :3] / X[:, 3:4]
        return np.c_[(X[:, 0] + 1) * w / 2, (1 - X[:, 1]) * h / 2], X[:, 2]

    def _pick(self, x, y, r=12):
        if not (self.edit and self.can_edit):
            return None
        S, _ = self._project(self.model["jpos"])
        d = np.hypot(S[:, 0] - x, S[:, 1] - y)
        i = int(np.argmin(d))
        return i if d[i] <= r else None

    def _gizmo_len(self):
        """arrow / ring size in world units: a fixed share (gizmo_frac) of the viewport height at the
        selected joint, so the gizmo looks the same size however far the camera is"""
        h = max(self.winfo_height(), 1)
        if self.persp:
            p = self.model["jpos"][self.jsel].astype(float) if self.jsel is not None else self.target
            r, u, f = self._basis()
            eye = self.target - f * self.dist
            depth = max(float((p - eye) @ f), self.size * 0.01)
        else:
            depth = self.dist
        visible = 2 * depth * math.tan(math.radians(20))  # world height of the view at that depth
        return self.gizmo_frac * visible

    def _ring(self, a, n=64):
        """rotation ring around world axis a, centred on the selected joint"""
        p = self.model["jpos"][self.jsel].astype(float)
        R = self._gizmo_len() * 0.85
        u, v = np.eye(3)[(a + 1) % 3], np.eye(3)[(a + 2) % 3]
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return p + R * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v)

    def _pick_ring(self, x, y, r=9):
        best, bd = None, r
        for a in range(3):
            S, _ = self._project(self._ring(a))
            S2 = np.roll(S, -1, 0)
            d = S2 - S
            n2 = np.maximum((d * d).sum(1), 1e-9)
            t = np.clip(((np.array([x, y]) - S) * d).sum(1) / n2, 0, 1)
            dist = float(np.min(np.hypot(*(S + t[:, None] * d - (x, y)).T)))
            dist += 3.0 * (1.0 - abs(float(np.eye(3)[a] @ self._basis()[2])))  # where rings cross, prefer the open one
            if dist < bd:
                best, bd = a, dist
        return best

    def _pick_axis(self, x, y, r=8):
        """axis arrow (W) or rotation ring (E) of the selected joint under the mouse"""
        if not (self.edit and self.can_edit) or self.jsel is None:
            return None
        if self.gizmo == "rotate":
            return self._pick_ring(x, y)
        p = self.model["jpos"][self.jsel].astype(float)
        L = self._gizmo_len()
        S, _ = self._project(np.vstack([p, p + np.eye(3) * L]))
        best, bd = None, r
        for a in range(3):
            s0, s1 = S[0], S[1 + a]
            d = s1 - s0
            n2 = float(d @ d)
            if n2 < 16:  # arrow points at the camera: not draggable in this view
                continue
            t = np.clip(((np.array([x, y]) - s0) @ d) / n2, 0.25, 1.1)
            dist = float(np.hypot(*(s0 + t * d - (x, y))))
            if dist < bd:
                best, bd = a, dist
        return best

    def _press(self, e, mode):
        if mode == "rot" and self.paint and self._pw is not None and not (e.state & 0x20000 or e.state & 0x0008):
            if e.state & 0x0004:  # Ctrl+click: pick the bone under the mouse
                self.pick_paint_bone(e.x, e.y)
                return
            if self.paint_bone is not None:
                self._paint_undo.append(self._pw.copy())
                del self._paint_undo[:-15]
                self._paint_redo.clear()
                self._read_depth()
                self._drag = ("paint", e.x, e.y)
                self._paint_at(e.x, e.y)
                self.focus_set()
                return
        if mode == "rot" and self.edit and self.can_edit and e.state & 0x0005:
            # Shift: add (click a joint toggles it), Ctrl: remove; dragging draws a selection box
            how = "remove" if e.state & 0x0004 else "add"
            i = self._pick(e.x, e.y)
            if i is not None:
                cur = self.selected()
                if how == "remove" or i in cur:
                    self._set_selection(cur - {i})
                else:
                    self._set_selection(cur | {i}, prefer=i)
                self._show_tip(None)
            self._box = (e.x, e.y, e.x, e.y, how)
            self._drag = ("box", e.x, e.y)
            self.focus_set()
            return
        if mode == "rot" and self.edit:
            a = self._pick_axis(e.x, e.y)
            if a is not None and self._pick(e.x, e.y, r=7) is None:
                self.jaxis = a
                self._before = self.model["jpos"].copy()
                self._drag = ("ring" if self.gizmo == "rotate" else "axis", e.x, e.y)
                self.focus_set()
                self.request()
                return
            i = self._pick(e.x, e.y)
            if i is not None:
                if i not in self.jgroup:
                    self.jgroup = set()
                self.jsel = i
                self._before = self.model["jpos"].copy()
                self._drag = ("joint", e.x, e.y)
                self._show_tip(None)
                self.focus_set()
                self.request()
                self._edited()
                return
            self._click_at = (e.x, e.y)  # empty spot: a click (not an orbit drag) deselects
        self._drag = (mode, e.x, e.y)
        self.focus_set()

    def _release(self, e):
        if self._drag and self._drag[0] == "paint":
            self._drag = None
            self._depth = None
            if self.on_paint:
                self.on_paint(self)
            return
        if self._drag and self._drag[0] == "box":
            b, self._box, self._drag = self._box, None, None
            if b and abs(b[2] - b[0]) + abs(b[3] - b[1]) > 4:
                self._box_select(*b)
            self.request()
            self._hover(e)
            return
        was = self._drag and self._drag[0] in ("axis", "ring")
        if self._drag and self._drag[0] in ("joint", "axis", "ring") and self.can_edit:
            self._record(self._before)
            self._before = None
            self._edited()
        self._drag = None
        c, self._click_at = self._click_at, None
        if c is not None and self.edit and abs(e.x - c[0]) + abs(e.y - c[1]) <= 4:
            self.deselect()
        if was or self.edit:
            self._hover(e)

    def _hover(self, e):
        if self.paint:
            self._brush_at = (e.x, e.y)
            self.request()
        if self.edit and not self._drag:
            a = self._pick_axis(e.x, e.y)
            if a is not None and self._pick(e.x, e.y, r=7) is not None:
                a = None
            if a != self.jaxis:
                self.jaxis = a
                self.request()
            i = self._pick(e.x, e.y)
            self.configure(cursor="hand2" if a is not None else ("fleur" if i is not None else ""))
            self._show_tip(i if a is None else None, e.x, e.y)

    def _move_axis(self, dx, dy):
        """move the selected joint along one world axis by the mouse motion along its arrow"""
        p = self.model["jpos"][self.jsel].astype(float)
        L = self._gizmo_len()
        ax = np.eye(3)[self.jaxis]
        S, _ = self._project(np.vstack([p, p + ax * L]))
        d = S[1] - S[0]
        n = float(np.hypot(*d))
        if n < 4:
            return
        self._set_joint(p + ax * (float(np.dot((dx, dy), d / n)) / n * L))

    def _move_joint(self, dx, dy):
        m = self.model
        i = self.jsel
        p = m["jpos"][i].astype(float)
        r, u, f = self._basis()
        h = max(self.winfo_height(), 1)
        if self.persp:
            eye = self.target - f * self.dist
            depth = max(float((p - eye) @ f), self.size * 0.01)
        else:
            depth = self.dist
        k = 2 * depth * math.tan(math.radians(20)) / h
        self._set_joint(p + (r * dx - u * dy) * k)

    def _set_joint(self, p):
        """move the selected joint (and the joints selected with it) to p"""
        m = self.model
        i = self.jsel
        d = np.asarray(p, float) - m["jpos"][i]
        moved = (self.jgroup | {i}) if self.jgroup else {i}
        for k in moved:
            m["jpos"][k] = m["jpos"][k] + d
        self._mirror(moved)

    def _rotate(self, ang):
        """turn the joints below the selected one about it (axis self.jaxis, radians)"""
        m = self.model
        i = self.jsel
        moved = (self.below(i) | self.jgroup) - {i}
        if not moved:
            return
        k = np.eye(3)[self.jaxis]
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
        c = m["jpos"][i].astype(float)
        idx = sorted(moved)
        m["jpos"][idx] = (m["jpos"][idx] - c) @ R.T + c
        self._mirror(set(idx))

    def _mirror(self, moved):
        m = self.model
        if self.mirror:
            names = [str(n) for n in m["jnames"]]
            pos = {n: j for j, n in enumerate(names)}
            cx = float(m["jpos"][pos["Hips"]][0]) if "Hips" in pos else 0.0
            for j in moved:
                name = names[j]
                if name[:4] not in ("Left", "Righ"):
                    continue
                o = pos.get(("Right" + name[4:]) if name.startswith("Left") else ("Left" + name[5:]))
                if o is not None and o not in moved:
                    q = m["jpos"][j]
                    m["jpos"][o] = (2 * cx - q[0], q[1], q[2])
        self._posed = None

    def _motion(self, e):
        if not self._drag:
            return
        mode, x0, y0 = self._drag
        dx, dy = e.x - x0, e.y - y0
        self._drag = (mode, e.x, e.y)
        if mode == "box":
            self._box = self._box[:2] + (e.x, e.y) + self._box[4:]
            self.request()
            return
        if mode == "paint":
            self._brush_at = (e.x, e.y)
            self._paint_at(e.x, e.y)
            return
        if mode == "ring":
            S, _ = self._project(self.model["jpos"][self.jsel][None].astype(float))
            cx_, cy_ = S[0]
            d = math.atan2(e.y - cy_, e.x - cx_) - math.atan2(y0 - cy_, x0 - cx_)
            d = (d + math.pi) % (2 * math.pi) - math.pi
            toward = float(np.eye(3)[self.jaxis] @ self._basis()[2]) < 0  # axis points at the viewer
            self._rotate(-d if toward else d)
            self.request()
            self._edited()
            return
        if mode in ("joint", "axis"):
            (self._move_joint if mode == "joint" else self._move_axis)(dx, dy)
            self.request()
            self._edited()
            return
        if mode == "rot" and self.lock_view and self.view_name not in ("persp", "free"):
            mode = "pan"  # locked side view: never turn away from it
        if mode == "rot":
            self.yaw -= dx * 0.4
            self.pitch = max(-90.0, min(90.0, self.pitch + dy * 0.4))
            if self.view_name != "persp" and not self.persp:
                self.view_name = "free"
                self._changed()
        else:
            h = max(self.winfo_height(), 1)
            k = 2 * self.dist * math.tan(math.radians(20)) / h
            R = self._basis()
            self.target -= (R[0] * dx - R[1] * dy) * k
        self.request()

    def _wheel(self, e):
        steps = e.delta / 120.0 if e.delta else 0.0
        if abs(steps) < 1e-6:
            return "break"
        steps = max(-5.0, min(5.0, steps))  # high-resolution wheels / touchpads send small or big deltas
        f = 0.88 ** steps
        new = self.dist * f
        lo = self.size * 0.05
        if new < lo:
            # closer than the orbit centre allows: move the camera (and the centre) forward instead
            # of stopping, so zooming in keeps working after panning or orbiting away from the model
            fwd = self._basis()[2]
            self.target = self.target + fwd * (self.dist - new)
            new = lo if self.dist <= lo else max(new, lo)
        self.dist = min(self.size * 20, new)
        self.request()
        return "break"

    # ------------------------------------------------------------ camera
    def _basis(self):
        y, p = math.radians(self.yaw), math.radians(self.pitch)
        fwd = -np.array([math.cos(p) * math.sin(y), -math.cos(p) * math.cos(y), math.sin(p)])  # eye -> target
        up = np.array([-math.sin(p) * math.sin(y), math.sin(p) * math.cos(y), math.cos(p)])
        right = np.cross(fwd, up)
        return right, up, fwd

    def _matrices(self):
        w, h = max(self.winfo_width(), 1), max(self.winfo_height(), 1)
        asp = w / h
        r, u, f = self._basis()
        eye = self.target - f * self.dist
        V = np.eye(4)
        V[0, :3], V[1, :3], V[2, :3] = r, u, -f
        V[:3, 3] = -V[:3, :3] @ eye
        near, far = self.size * 0.01, self.dist + self.size * 4
        t = math.tan(math.radians(20))
        if self.persp:
            P = np.zeros((4, 4))
            P[0, 0], P[1, 1] = 1 / (t * asp), 1 / t
            P[2, 2], P[2, 3] = -(far + near) / (far - near), -2 * far * near / (far - near)
            P[3, 2] = -1
        else:
            hh = self.dist * t
            near, far = -self.size * 4, self.dist + self.size * 4
            P = np.eye(4)
            P[0, 0], P[1, 1] = 1 / (hh * asp), 1 / hh
            P[2, 2], P[2, 3] = -2 / (far - near), -(far + near) / (far - near)
        return P, V

    # ------------------------------------------------------------ GL
    def request(self):
        text = VIEW_NAMES.get(self.view_name, "Free View") + "  ▾"
        if self._viewtag.cget("text") != text:
            self._viewtag.configure(text=text)
        for v in self.mirrors:
            if v.winfo_manager():
                v._mirror_of(self)
        if not self._pending:
            self._pending = True
            self.after_idle(self._redraw_now)

    def _redraw_now(self):
        self._pending = False
        if self.context_created and self.winfo_ismapped():
            try:
                self.tkMakeCurrent()
                self.redraw()
                self.tkSwapBuffers()
            except Exception:
                pass

    def tkResize(self, evt):
        self.width, self.height = evt.width, evt.height
        if self.context_created and self.winfo_ismapped():
            self.tkMakeCurrent()
            GL.glViewport(0, 0, self.width, self.height)
        self.request()

    def initgl(self):
        GL.glClearColor(*self.bgc, 1.0)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_LIGHT0)
        GL.glEnable(GL.GL_LIGHT1)
        GL.glEnable(GL.GL_NORMALIZE)
        GL.glLightModeli(GL.GL_LIGHT_MODEL_TWO_SIDE, GL.GL_TRUE)
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, (0.85, 0.85, 0.85, 1))
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_AMBIENT, (0.25, 0.25, 0.27, 1))
        GL.glLightfv(GL.GL_LIGHT1, GL.GL_DIFFUSE, (0.30, 0.32, 0.38, 1))
        GL.glEnable(GL.GL_COLOR_MATERIAL)
        GL.glColorMaterial(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE)
        GL.glShadeModel(GL.GL_SMOOTH)
        GL.glEnable(GL.GL_LINE_SMOOTH)
        GL.glEnable(GL.GL_POINT_SMOOTH)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        w, h = max(self.winfo_width(), 1), max(self.winfo_height(), 1)
        GL.glViewport(0, 0, w, h)

    def _grid(self):
        GL.glDisable(GL.GL_LIGHTING)
        s = max(self.size, self.dist * 0.75)  # reaches the whole path when zoomed out
        step = 10 ** math.floor(math.log10(max(self.size / 4, 1e-9)))
        n = int(math.ceil(s * 1.2 / step))
        cx, cy = round(self.target[0] / step) * step, round(self.target[1] / step) * step
        z = self.zmin
        if self.show_grid:  # every fifth line brighter, the X axis red, the Y axis green
            GL.glLineWidth(1.0)
            GL.glBegin(GL.GL_LINES)
            for i in range(-n, n + 1):
                for at, axis, line in ((cx + i * step, (0.25, 0.43, 0.21), ((cx + i * step, cy - n * step), (cx + i * step, cy + n * step))),
                                       (cy + i * step, (0.55, 0.22, 0.20), ((cx - n * step, cy + i * step), (cx + n * step, cy + i * step)))):
                    major = round(at / step) % 5 == 0
                    GL.glColor3f(*(axis if abs(at) < 0.01 * step else (0.33, 0.34, 0.37) if major else (0.25, 0.26, 0.28)))
                    for x, y in line:
                        GL.glVertex3f(x, y, z)
            GL.glEnd()
        if self.show_trail and self.anim_at_zero and self.has_rig:  # the way of the hips; the part already played is brighter
            p = self.hip_path()
            GL.glLineWidth(2.0)
            GL.glBegin(GL.GL_LINE_STRIP)
            for i, (x, y, _) in enumerate(p):
                GL.glColor3f(*((0.2, 0.6, 1.0) if i <= self.frame else (0.11, 0.33, 0.55)))
                GL.glVertex3f(float(x), float(y), z + 0.002 * self.size)
            GL.glEnd()
        if self.show_front and self.model is not None:
            # front arrow on the floor: characters should face -Y
            lo, hi = self.model["V"].min(0), self.model["V"].max(0)
            # from under the body to just in front of the feet, so it stays in frame in every view
            x, y0 = float(lo[0] + hi[0]) / 2, float(lo[1] + hi[1]) / 2
            L, wd = y0 - float(lo[1]) + 0.05 * s, 0.035 * s
            GL.glColor4f(0.25, 0.6, 1.0, 0.9)
            GL.glLineWidth(3.0)
            GL.glBegin(GL.GL_LINES)
            GL.glVertex3f(x, y0, z)
            GL.glVertex3f(x, y0 - L, z)
            GL.glEnd()
            GL.glBegin(GL.GL_TRIANGLES)
            GL.glVertex3f(x, y0 - L - 1.6 * wd, z)
            GL.glVertex3f(x - wd, y0 - L, z)
            GL.glVertex3f(x + wd, y0 - L, z)
            GL.glEnd()
        GL.glEnable(GL.GL_LIGHTING)

    def redraw(self):
        self._redraw()
        try:
            self._place_seltag()
        except Exception:
            pass

    def _redraw(self):
        w, h = max(self.winfo_width(), 1), max(self.winfo_height(), 1)
        GL.glViewport(0, 0, w, h)
        GL.glClearColor(*self.bgc, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        if self.model is None:
            return
        P, Vm = self._matrices()
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadMatrixf(P.T.astype(np.float32))
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadIdentity()
        # lights fixed to the camera
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, (0.4, 0.6, 1.0, 0.0))
        GL.glLightfv(GL.GL_LIGHT1, GL.GL_POSITION, (-0.6, -0.3, -0.4, 0.0))
        GL.glLoadMatrixf(Vm.T.astype(np.float32))
        self._grid()
        m = self.model
        Pv, N, hd, tl = self._pose()
        if self.show_mesh:
            col = m["WC"] if (self.show_weights and "WC" in m and self.has_rig) else m["C"]
            GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
            GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
            GL.glEnableClientState(GL.GL_COLOR_ARRAY)
            GL.glVertexPointer(3, GL.GL_FLOAT, 0, Pv)
            GL.glNormalPointer(GL.GL_FLOAT, 0, N)
            GL.glColorPointer(3, GL.GL_FLOAT, 0, col)
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE if self.wire else GL.GL_FILL)
            if not self.wire:
                GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
                GL.glPolygonOffset(1.0, 1.0)
            GL.glDrawElements(GL.GL_TRIANGLES, m["T"].size, GL.GL_UNSIGNED_INT, m["T"])
            GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
            GL.glDisableClientState(GL.GL_COLOR_ARRAY)
            GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
            GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
        if self.show_bones and hd is not None:
            self._bones(hd, tl, m["parent"])
        if self.paint and self._brush_at is not None:
            self._brush_circle(w, h)
        if self._box is not None:
            self._box_rect(w, h)
        if self.show_axes and self.view_name in ("persp", "free"):
            self._axes(w, h)

    def _axes(self, w, h):
        """the X Y Z cross at the bottom right: which way the camera looks"""
        k = max(1.0, self.winfo_fpixels("1i") / 96.0)
        r, u, f = self._basis()
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        GL.glOrtho(0, w, 0, h, -1, 1)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadIdentity()
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_DEPTH_TEST)
        c = np.array([w - 48 * k, 32 * k])
        letters = {0: ((-1, -1, 1, 1), (-1, 1, 1, -1)), 1: ((-1, 1, 0, 0), (1, 1, 0, 0), (0, 0, 0, -1)),
                   2: ((-1, 1, 1, 1), (1, 1, -1, -1), (-1, -1, 1, -1))}
        GL.glLineWidth(1.8 * k)
        GL.glBegin(GL.GL_LINES)
        for a in sorted(range(3), key=lambda a: -f[a]):  # far axes first
            GL.glColor3f(*((0.88, 0.28, 0.24), (0.42, 0.76, 0.29), (0.24, 0.55, 0.94))[a])
            d = np.array([r[a], u[a]]) * k
            GL.glVertex2f(*c)
            GL.glVertex2f(*(c + 20 * d))
            at = c + 28 * d
            for x0, y0, x1, y1 in letters[a]:
                GL.glVertex2f(at[0] + 3 * k * x0, at[1] + 3.6 * k * y0)
                GL.glVertex2f(at[0] + 3 * k * x1, at[1] + 3.6 * k * y1)
        GL.glEnd()
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)

    # elbows and knees bend around fixed rig axes (as in the test animations):
    # elbow: forearm swings to the front (around Z), knee: shin swings back (around X)
    BENDS = (("ForeArm", "Hand", 2, -1.0), ("Leg", "Foot", 0, 1.0))

    def _bend_hints(self, J):
        names = [str(n) for n in self.model["jnames"]]
        pos = {n: i for i, n in enumerate(names)}
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        heads = []
        for side, sg in (("Left", 1.0), ("Right", -1.0)):
            for j, c, a, sign in self.BENDS:
                if side + j not in pos or side + c not in pos:
                    continue
                p = J[pos[side + j]].astype(float)
                v = J[pos[side + c]].astype(float) - p
                ang = math.radians(70) * sign * (sg if a == 2 else 1.0)
                k = np.eye(3)[a]
                K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                rot = lambda t: np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
                vb = rot(ang) @ v
                GL.glLineWidth(4.0)
                GL.glColor4f(1.0, 0.35, 0.85, 0.45)
                GL.glBegin(GL.GL_LINES)  # the bent forearm / shin, see-through
                GL.glVertex3f(*p)
                GL.glVertex3f(*(p + vb))
                GL.glEnd()
                arc = [p + rot(ang * t) @ v * 0.55 for t in np.linspace(0.08, 0.92, 12)]
                GL.glLineWidth(3.0)
                GL.glColor4f(1.0, 0.35, 0.85, 1.0)
                GL.glBegin(GL.GL_LINE_STRIP)
                for q in arc:
                    GL.glVertex3f(*q)
                GL.glEnd()
                heads.append((arc[-2], arc[-1]))
        f = self._basis()[2]
        for a0, a1 in heads:  # arrow heads at the end of the arcs
            d = a1 - a0
            n = np.linalg.norm(d)
            if n < 1e-9:
                continue
            d /= n
            side = np.cross(d, f)
            if np.linalg.norm(side) < 1e-6:
                continue
            side = side / np.linalg.norm(side) * self.size * 0.016
            L = self.size * 0.04
            GL.glBegin(GL.GL_TRIANGLES)
            GL.glVertex3f(*(a1 + d * L * 0.4))
            GL.glVertex3f(*(a1 - d * L * 0.6 + side))
            GL.glVertex3f(*(a1 - d * L * 0.6 - side))
            GL.glEnd()

    def _bones(self, hd, tl, parent):
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_DEPTH_TEST)  # X-ray: bones are always visible
        GL.glLineWidth(3.0)
        GL.glBegin(GL.GL_LINES)
        for i in range(len(hd)):
            GL.glColor4f(0.98, 0.78, 0.28, 0.95)
            GL.glVertex3f(*hd[i])
            GL.glColor4f(0.98, 0.55, 0.18, 0.95)
            GL.glVertex3f(*tl[i])
        GL.glEnd()
        if self.edit and self.can_edit:
            J = self.model["jpos"]
            self._bend_hints(J)
            GL.glPointSize(11.0)
            GL.glBegin(GL.GL_POINTS)
            GL.glColor4f(0.35, 0.75, 1.0, 1.0)
            for i, p in enumerate(J):
                if i != self.jsel and i not in self.jgroup:
                    GL.glVertex3f(*p)
            GL.glColor4f(1.0, 0.7, 0.25, 1.0)
            for i in self.jgroup:
                if i != self.jsel:
                    GL.glVertex3f(*J[i])
            GL.glEnd()
            if self.jsel is not None:
                p = J[self.jsel].astype(float)
                L = self._gizmo_len()
                cols = ((0.95, 0.3, 0.3), (0.4, 0.85, 0.35), (0.35, 0.55, 1.0))
                r, u, f = self._basis()
                for a in (range(3) if self.gizmo == "rotate" else ()):
                    c = (1.0, 0.92, 0.2) if a == self.jaxis else cols[a]
                    GL.glLineWidth(4.5 if a == self.jaxis else 2.5)
                    GL.glColor4f(*c, 1.0)
                    GL.glBegin(GL.GL_LINE_LOOP)
                    for q in self._ring(a):
                        GL.glVertex3f(*q)
                    GL.glEnd()
                for a in (range(3) if self.gizmo != "rotate" else ()):
                    c = (1.0, 0.92, 0.2) if a == self.jaxis else cols[a]
                    ax = np.eye(3)[a]
                    tip = p + ax * L
                    GL.glLineWidth(5.0 if a == self.jaxis else 3.0)
                    GL.glColor4f(*c, 1.0)
                    GL.glBegin(GL.GL_LINES)
                    GL.glVertex3f(*p)
                    GL.glVertex3f(*(p + ax * L * 0.78))
                    GL.glEnd()
                    # arrow head: a flat triangle turned towards the camera
                    side = np.cross(ax, f)
                    if np.linalg.norm(side) < 1e-6:
                        side = r
                    side = side / np.linalg.norm(side) * L * 0.09
                    base = p + ax * L * 0.72
                    GL.glBegin(GL.GL_TRIANGLES)
                    GL.glVertex3f(*tip)
                    GL.glVertex3f(*(base + side))
                    GL.glVertex3f(*(base - side))
                    GL.glEnd()
                GL.glPointSize(16.0)
                GL.glBegin(GL.GL_POINTS)
                GL.glColor4f(1.0, 0.92, 0.2, 1.0)
                GL.glVertex3f(*p)
                GL.glEnd()
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glEnable(GL.GL_LIGHTING)
            return
        has_child = set(int(p) for p in parent if p >= 0)
        GL.glPointSize(8.0)
        GL.glBegin(GL.GL_POINTS)
        GL.glColor4f(0.35, 0.75, 1.0, 1.0)
        for i in range(len(hd)):
            GL.glVertex3f(*hd[i])
            if i not in has_child:
                GL.glVertex3f(*tl[i])
        GL.glEnd()
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)

    # ------------------------------------------------------------ weight painting
    def start_paint(self):
        """dense weights from the model (skinned vertices only); True when painting is possible"""
        m = self.model
        if not self.has_rig or "names" not in m:
            return False
        nb = len(m["names"])
        N = len(m["V"])
        nsk = int(m["nskin"]) if "nskin" in m else N
        sidx, sw = m["sidx"], m["sw"]
        pw = np.zeros((N, nb), np.float32)
        rows = np.repeat(np.arange(N), sidx.shape[1])
        cols = sidx.reshape(-1)
        ok = cols < nb
        np.add.at(pw, (rows[ok], cols[ok]), sw.reshape(-1)[ok])
        skin = np.zeros(N, bool)
        skin[:nsk] = True
        skin &= pw.sum(1) > 0
        self._pw, self._skin, self._nsk = pw, skin, nsk
        T = m["T"].astype(np.int64)
        E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        self._edges = np.unique(np.sort(E, 1), axis=0)
        self._paint_undo, self._paint_redo = [], []
        self._pal_wc = m["WC"].copy()
        self._heat()
        return True

    def stop_paint(self):
        if self._pw is not None and "WC" in (self.model or {}):
            self.model["WC"] = self._palette_colors()
        self.paint = False
        self._brush_at = None
        self.request()

    def set_paint_bone(self, i):
        self.paint_bone = i
        self._heat()
        self.request()

    def pick_paint_bone(self, x, y):
        S, _ = self._project(self.model["V"])
        d = np.hypot(S[:, 0] - x, S[:, 1] - y)
        d[~self._skin] = np.inf
        v = int(np.argmin(d))
        if d[v] < 30:
            self.set_paint_bone(int(np.argmax(self._pw[v])))
            if self.on_paint:
                self.on_paint(self)

    def paint_undo(self):
        return self._paint_step(self._paint_undo, self._paint_redo)

    def paint_redo(self):
        return self._paint_step(self._paint_redo, self._paint_undo)

    def clear_paint_history(self):
        self._paint_undo, self._paint_redo = [], []

    def _paint_step(self, src, dst):
        if src and self._pw is not None:
            dst.append(self._pw)
            self._pw = src.pop()
            self._sync(np.nonzero(self._skin)[0])
            if self.on_paint:
                self.on_paint(self)
            return True
        return False

    @property
    def weights_changed(self):
        return bool(self._paint_undo)

    def _palette_colors(self):
        from_pw = self._pw
        nb = from_pw.shape[1]
        pal = PALETTE[np.arange(nb) % len(PALETTE)]
        C = from_pw @ pal
        C[~self._skin] = 0.55
        return np.ascontiguousarray(C, np.float32)

    def _heat(self):
        """paint colours: weight of the chosen bone, blue (0) - green - red (1)"""
        if self._pw is None or self.paint_bone is None:
            if self._pw is not None:
                self.model["WC"] = self._palette_colors()
            return
        w = self._pw[:, self.paint_bone]
        C = np.empty((len(w), 3), np.float32)
        C[:, 0] = np.clip(2 * w - 0.5, 0, 1) + 0.12
        C[:, 1] = np.clip(1 - np.abs(2 * w - 1), 0, 1) * 0.85 + 0.1
        C[:, 2] = np.clip(1 - 2 * w, 0, 1) * 0.9 + 0.15
        C[~self._skin] = 0.4
        self.model["WC"] = np.ascontiguousarray(np.clip(C, 0, 1), np.float32)

    def _read_depth(self):
        """depth buffer of the current view (vertices hidden behind others are not painted)"""
        try:
            self.tkMakeCurrent()
            self._redraw()
            w, h = max(self.winfo_width(), 1), max(self.winfo_height(), 1)
            z = GL.glReadPixels(0, 0, w, h, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT)
            self._depth = np.frombuffer(z, np.float32).reshape(h, w)[::-1]
        except Exception:
            self._depth = None

    def _paint_at(self, x, y):
        m = self.model
        V = m["V"]
        S, z = self._project(V)
        r = float(self.brush_px)
        d = np.hypot(S[:, 0] - x, S[:, 1] - y)
        c = np.nonzero((d < r) & self._skin)[0]
        if not len(c):
            return
        if getattr(self, "_depth", None) is not None:
            hgt, wid = self._depth.shape
            xi = np.clip(S[c, 0].astype(int), 0, wid - 1)
            yi = np.clip(S[c, 1].astype(int), 0, hgt - 1)
            zw = (z[c] + 1) / 2
            vis = zw <= self._depth[yi, xi] + 2e-3
            c = c[vis]
            if not len(c):
                return
        f = (1 - (d[c] / r) ** 2) ** 2 * float(self.brush_strength) * 0.35
        b = self.paint_bone
        pw = self._pw
        if self.paint_mode == "smooth":
            E = self._edges
            inc = np.zeros(len(V), bool)
            inc[c] = True
            sel = inc[E[:, 0]] | inc[E[:, 1]]
            Es = E[sel]
            acc = np.zeros((len(V), pw.shape[1]), np.float32)
            cnt = np.zeros(len(V), np.float32)
            np.add.at(acc, Es[:, 0], pw[Es[:, 1]])
            np.add.at(acc, Es[:, 1], pw[Es[:, 0]])
            np.add.at(cnt, Es[:, 0], 1)
            np.add.at(cnt, Es[:, 1], 1)
            avg = acc[c] / np.maximum(cnt[c], 1)[:, None]
            k = (f * 2)[:, None]
            pw[c] = pw[c] * (1 - k) + avg * k
        else:
            w = pw[c, b].copy()
            new = w + f * (1 - w) if self.paint_mode == "add" else w * (1 - f)
            rest = 1 - w
            others = pw[c].copy()
            others[:, b] = 0
            has = rest > 1e-6
            scale = np.where(has, (1 - new) / np.maximum(rest, 1e-6), 0)
            others *= scale[:, None]
            if self.paint_mode == "subtract":
                # nothing else to take the weight: give it to the parent bone
                p = int(m["parent"][b]) if b < len(m["parent"]) else -1
                if p >= 0:
                    others[~has, p] += (w - new)[~has]
            others[:, b] = new
            pw[c] = others
        self._sync(c)

    def _sync(self, c):
        """4 strongest weights per vertex (as in the exported file) -> skinning data and colours"""
        m = self.model
        pw = self._pw
        nb = pw.shape[1]
        sub = pw[c]
        if nb > 4:
            keep = np.argpartition(-sub, 4, axis=1)[:, :4]
        else:
            keep = np.tile(np.arange(nb), (len(c), 1))
        kw = np.take_along_axis(sub, keep, 1)
        kw[kw < 0.01] = 0
        s = kw.sum(1, keepdims=True)
        kw = np.where(s > 0, kw / np.maximum(s, 1e-9), 0)
        sub[:] = 0
        np.put_along_axis(sub, keep, kw, 1)
        pw[c] = sub
        K = m["sidx"].shape[1]
        idx = np.full((len(c), K), nb, np.int64)
        ww = np.zeros((len(c), K), np.float32)
        idx[:, :min(4, K)] = keep[:, :min(4, K)]
        ww[:, :min(4, K)] = kw[:, :min(4, K)]
        empty = ww.sum(1) <= 0
        idx[empty, 0], ww[empty, 0] = nb, 1
        m["sidx"][c] = idx
        m["sw"][c] = ww
        self._heat()
        self._posed = None
        self.request()

    def paint_export(self):
        """(names, idx (N, 4), w (N, 4)) of the skinned vertices, for the engine"""
        m = self.model
        n = self._nsk
        pw = self._pw[:n]
        nb = pw.shape[1]
        keep = np.argsort(-pw, 1)[:, :4] if nb >= 4 else np.argsort(-pw, 1)
        w = np.take_along_axis(pw, keep, 1).astype(np.float32)
        idx = keep.astype(np.int32)
        idx[w <= 0] = -1
        return np.array([str(x) for x in m["names"]]), idx, w

    def _box_rect(self, w, h):
        x0, y0, x1, y1, how = self._box
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glPushMatrix()
        GL.glLoadIdentity()
        GL.glOrtho(0, w, h, 0, -1, 1)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glPushMatrix()
        GL.glLoadIdentity()
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        col = (0.45, 0.75, 1.0) if how == "add" else (1.0, 0.45, 0.4)
        GL.glColor4f(*col, 0.12)
        GL.glBegin(GL.GL_QUADS)
        for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
            GL.glVertex2f(x, y)
        GL.glEnd()
        GL.glLineWidth(1.5)
        GL.glColor4f(*col, 0.95)
        GL.glBegin(GL.GL_LINE_LOOP)
        for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
            GL.glVertex2f(x, y)
        GL.glEnd()
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glPopMatrix()
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glPopMatrix()

    def _brush_circle(self, w, h):
        x, y = self._brush_at
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glPushMatrix()
        GL.glLoadIdentity()
        GL.glOrtho(0, w, h, 0, -1, 1)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glPushMatrix()
        GL.glLoadIdentity()
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_LIGHTING)
        GL.glLineWidth(1.5)
        col = {"add": (1.0, 0.85, 0.3), "subtract": (0.45, 0.7, 1.0), "smooth": (0.8, 0.8, 0.8)}[self.paint_mode]
        GL.glColor4f(*col, 0.9)
        GL.glBegin(GL.GL_LINE_LOOP)
        for t in np.linspace(0, 2 * np.pi, 48, endpoint=False):
            GL.glVertex2f(x + self.brush_px * math.cos(t), y + self.brush_px * math.sin(t))
        GL.glEnd()
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glPopMatrix()
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glPopMatrix()
