"""
Rigsmith AutoRig - automatic bone placement / rigging / skinning

  GUI :  python autorig.py
  CLI :  python autorig.py model1.fbx model2.glb -o out --formats fbx,glb --skin voxel

Uses Blender (3.3 or newer) as a background engine. The actual processing is in autorig_core.py.
"""
import base64
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import bar_icons
import studio_link
from autorig_engine import *  # noqa: F401,F403  (find_blender, rig_args, run_job, cli, ...)
from autorig_engine import HERE, SETTINGS, MODEL_EXTS, STAGE_KO, SKIN_CHOICES, CLIP_LIST, EXTRA_BONES, PRESETS, cli

# ----------------------------------------------------------------------------
# GUI  (dark theme in the style of an editor plug-in window, tkinter only)
# ----------------------------------------------------------------------------
THEME = {
    "bg": "#151515",        # gaps between window / panels
    "panel": "#242424",     # row background
    "panel2": "#242424",    # panel body / toolbar
    "header": "#2f2f2f",    # category header
    "header_h": "#383838",
    "row_h": "#2a2a2a",     # row hover
    "row_line": "#1b1b1b",  # line under a row
    "input": "#0f0f0f",     # input field
    "border": "#383838",
    "text": "#c8c8c8",
    "bright": "#e6e6e6",
    "dim": "#808080",
    "accent": "#0070e0",
    "accent_h": "#1a85f0",
    "btn": "#383838",
    "btn_h": "#4a4a4a",
    "ok": "#5ec26a",
    "warn": "#f0a030",
    "err": "#ff6b6b",
    "stage": "#9cc8ff",
}
SKIN_SHORT = {"voxel": "Voxel (recommended)", "heat": "Bone Heat", "auto": "Auto"}


def work_folder():
    """A temporary folder for this window only, and the open file that marks it as in use (Windows does not delete an
    open file). Folders of windows that are gone are removed; those of other open windows hold unsaved results."""
    base = os.path.join(tempfile.gettempdir(), "AutoRig")
    os.makedirs(base, exist_ok=True)
    for name in os.listdir(base):
        folder = os.path.join(base, name)
        lock = os.path.join(folder, "in_use")
        try:
            if os.path.isfile(lock):
                os.remove(lock)
            elif time.time() - os.path.getmtime(folder) < 86400:  # a version without the mark may be using it
                continue
            shutil.rmtree(folder, ignore_errors=True) if os.path.isdir(folder) else os.remove(folder)
        except OSError:
            continue  # its window is open
    folder = tempfile.mkdtemp(prefix="run_", dir=base)
    return folder, open(os.path.join(folder, "in_use"), "w")


def gui(autorun=False, model=None):
    import time
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, font as tkfont

    if os.name == "nt":  # keep text sharp on high-DPI screens
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
            # group under the Rigsmith AutoRig icon in the taskbar, not python
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Rigsmith.AutoRig")
        except Exception:
            pass

    try:
        st = json.load(open(SETTINGS, encoding="utf-8"))
    except Exception:
        st = {}

    global VIEW_OK, VIEW_ERR, autorig_view
    try:
        import autorig_view
        import numpy as np
        VIEW_OK, VIEW_ERR = autorig_view.HAVE_GL, autorig_view.GL_ERROR
    except Exception as e:  # numpy missing
        VIEW_OK, VIEW_ERR = False, str(e)
    try:  # drag and drop of files
        from tkinterdnd2 import TkinterDnD, DND_FILES
    except Exception:
        TkinterDnD = DND_FILES = None

    KEEP = "Confirm" if studio_link.active() else "Save Result"  # what keeps a result: inside Actorsmith Studio, and alone
    # results go to a work folder first; 'Save Result' copies them to the output folder
    WORK, work_lock = work_folder()

    C = THEME
    root = TkinterDnD.Tk() if TkinterDnD else tk.Tk()
    S = max(1.0, root.winfo_fpixels("1i") / 96.0)

    def px(n):
        return int(round(n * S))

    F = ("Segoe UI", 9)
    FB = ("Segoe UI Semibold", 9)
    FS = ("Segoe UI", 8)
    FT = ("Segoe UI Semibold", 12)
    FM = ("Segoe UI", 9)  # the log: as the Progress text above it

    root.title("Rigsmith AutoRig")
    root.configure(bg=C["bg"])
    root.geometry(f"{px(1280)}x{px(820)}")
    root.minsize(px(1180), px(640))

    def dark_titlebar(win):
        if os.name != "nt":
            return
        try:
            import ctypes
            win.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(win.winfo_id())
            one = ctypes.c_int(1)
            for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE
                if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(one), 4) == 0:
                    break
            col = ctypes.c_int(0x151515)  # DWMWA_CAPTION_COLOR (Windows 11)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(col), 4)
        except Exception:
            pass

    try:  # window icon, also for every dialog
        root.iconbitmap(default=os.path.join(HERE, "autorig.ico"))
    except tk.TclError:
        pass

    def soft_frames(style, px, field, edge, focus, off, off_edge, behind):
        """Fields with round corners and scroll bars with a round handle, as in the Qt programs."""
        keep = style.master.soft = []

        def photo(*args, **kw):
            keep.append(tk.PhotoImage(master=style.master, data=bar_icons.box(*args, **kw)))
            return keep[-1]
        size, r = px(24), px(3)
        for name in ("TEntry", "TCombobox", "TSpinbox"):
            style.configure(name, background=behind)
            style.map(name, background=[])
        style.element_create("Soft.field", "image", photo(size, size, r, field, edge),
                             ("disabled", photo(size, size, r, off, off_edge)), ("focus", photo(size, size, r, field, focus)),
                             ("active", photo(size, size, r, field, "#5a5a5a")), border=r + 1, padding=0, sticky="nswe")
        for name, area in (("TEntry", "Entry"), ("TCombobox", "Combobox")):
            inside = [(area + ".padding", {"expand": "1", "sticky": "nswe", "children": [(area + ".textarea", {"sticky": "nswe"})]})]
            if name == "TCombobox":
                inside.insert(0, (style.layout(name)[0][1]["children"][0][0], {"side": "right", "sticky": ""}))
            style.layout(name, [("Soft.field", {"sticky": "nswe", "children": inside})])
        wide = px(10)
        handle = lambda colour: photo(wide, px(24), px(4), colour, margin=max(1, px(1)))
        style.element_create("Soft.thumb", "image", handle("#575757"), ("pressed", handle("#808080")), ("active", handle("#808080")),
                             border=(0, px(6)), padding=0, sticky="nswe")

    sty = ttk.Style(root)
    sty.theme_use("clam")
    sty.configure(".", font=F)
    root.option_add("*Font", F)  # for everything that names no font; Windows would use Malgun Gothic on a Korean one
    for orient in ("Vertical", "Horizontal"):
        sty.layout(f"UE.{orient}.TScrollbar", [(f"{orient}.Scrollbar.trough", {
            "sticky": "nswe", "children": [("Soft.thumb" if orient == "Vertical" else f"{orient}.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
        sty.configure(f"UE.{orient}.TScrollbar", troughcolor="#151515", background="#575757", gripcount=0, gripsize=0, width=px(10),
                      bordercolor="#151515", lightcolor="#575757", darkcolor="#575757", arrowsize=px(10))
        sty.map(f"UE.{orient}.TScrollbar", background=[("active", "#808080")])
    if VIEW_OK:
        root.down = [tk.PhotoImage(data=autorig_view.transport_icon("down", px(16), c)) for c in ((0xc8,) * 3, (0x5a,) * 3)]
        sty.element_create("UE.down", "image", root.down[0], ("disabled", root.down[1]), padding=0)
        sty.layout("TCombobox", [("Combobox.field", {"sticky": "nswe", "children": [("UE.down", {"side": "right", "sticky": ""}),
            ("Combobox.padding", {"expand": "1", "sticky": "nswe", "children": [("Combobox.textarea", {"sticky": "nswe"})]})]})])
    soft_frames(sty, px, C["input"], C["border"], C["accent"], "#1b1b1b", "#2c2c2c", C["panel"])
    sty.layout("TSpinbox", [("Soft.field", {"sticky": "nswe", "children": [("null", {"side": "right", "sticky": "", "children": [
        ("Spinbox.uparrow", {"side": "top", "sticky": "e"}), ("Spinbox.downarrow", {"side": "bottom", "sticky": "e"})]}),
        ("Spinbox.padding", {"sticky": "nswe", "children": [("Spinbox.textarea", {"sticky": "nswe"})]})]})])
    sty.configure("TSpinbox", foreground=C["text"], insertcolor=C["text"], selectbackground=C["accent"], selectforeground="#ffffff",
                  arrowcolor="#c8c8c8", background=C["input"], bordercolor=C["input"], lightcolor=C["input"], darkcolor=C["input"],
                  arrowsize=px(7), padding=(px(6), px(4), px(2), px(4)))
    sty.map("TSpinbox", background=[("active", C["btn"])])
    sty.configure("TEntry", foreground=C["text"], insertcolor=C["text"], selectbackground=C["accent"], selectforeground="#ffffff",
                  padding=(px(6), px(4), px(6), px(4)))
    sty.map("TEntry", foreground=[("disabled", "#5a5a5a")])
    sty.configure("TCombobox", fieldbackground=C["input"], foreground=C["text"], arrowcolor=C["dim"],
                  bordercolor=C["border"], lightcolor=C["input"], darkcolor=C["input"], selectbackground=C["input"],
                  selectforeground=C["text"], padding=(px(6), px(3)), arrowsize=px(12))
    sty.map("TCombobox", fieldbackground=[("readonly", C["input"])],
            selectbackground=[("readonly", C["input"])], selectforeground=[("readonly", C["text"])],
            foreground=[("readonly", C["text"])], bordercolor=[("focus", C["accent"])])
    for key, value in (("background", C["panel"]), ("foreground", C["text"]), ("selectBackground", C["accent"]),
                       ("selectForeground", "#ffffff"), ("borderWidth", 0), ("font", F)):
        root.option_add("*TCombobox*Listbox." + key, value)

    # ---------------- state variables (compatible with the settings file)
    saved_blender = st.get("blender")
    if not (saved_blender and os.path.isfile(saved_blender)):
        saved_blender = None  # moved or uninstalled: look again (the release zip ships its own Blender)
    v_blender = tk.StringVar(value=saved_blender or find_blender() or "")
    # start clean: model and output folder are only restored for --autorun
    v_input = tk.StringVar(value=st.get("input", "") if autorun else "")
    v_out = tk.StringVar(value=st.get("outdir", "") if autorun else "")
    v_fbx = tk.BooleanVar(value=st.get("fbx", True))
    v_glb = tk.BooleanVar(value=st.get("glb", False))
    v_blend = tk.BooleanVar(value=st.get("blend", False))
    v_skin = tk.StringVar(value=st.get("skin", "voxel") if st.get("skin") in SKIN_SHORT else "voxel")
    v_res = tk.IntVar(value=st.get("res", 128))
    v_orient = tk.BooleanVar(value=st.get("orient", True))
    v_sym = tk.BooleanVar(value=st.get("symmetry", True))
    v_anim = tk.BooleanVar(value=st.get("test_anim", False))
    clip_keys = dict(CLIP_LIST)
    v_clips = {k: tk.BooleanVar(value=k in (st.get("clips") or ["test"])) for k in clip_keys}
    v_prev = tk.BooleanVar(value=st.get("preview", True))
    _fg = str(st.get("finger_count", 5))  # own key: older versions keep a checkbox under "fingers"
    v_fing = tk.StringVar(value=_fg if _fg in ("5", "3", "0") else "5")
    v_extra = {k: tk.BooleanVar(value=k in (st.get("extras") or [])) for k in EXTRA_BONES}
    v_preset = tk.StringVar(value=st.get("preset", "unity") if st.get("preset") in dict(PRESETS) else "unity")
    v_inplace = tk.BooleanVar(value=bool(st.get("in_place", False)))
    recent = [f for f in (st.get("recent") or []) if isinstance(f, str)][:12]
    v_status = tk.StringVar(value="Ready")

    q = queue.Queue()
    procs = []
    state = {"busy": False, "src": None, "cache": None, "score": None, "last_out": None,
             "vp_job": None, "anim": None, "model": None, "result": None, "view_tok": 0, "runs": 0,
             "saved_run": None,  # the run whose result was saved
             "shown_input": None, "anim_win": None, "base": None, "turn": None,
             "joints": None}  # joints json of 'Detect Joints' (before rigging)

    def chosen_clips():
        return [k for k, _ in CLIP_LIST if v_clips[k].get()]

    def chosen_extras():
        return [k for k in EXTRA_BONES if v_extra[k].get()]

    def skin_key():
        k = v_skin.get()
        return k if k in SKIN_SHORT else "voxel"

    def res_value():
        try:
            r = int(v_res.get())
        except (tk.TclError, ValueError):
            r = 128
        return min(256, max(64, r))

    def save_settings():
        d = dict(blender=v_blender.get(), input=v_input.get(), outdir=v_out.get(), fbx=v_fbx.get(),
                 glb=v_glb.get(), blend=v_blend.get(), skin=skin_key(), res=res_value(),
                 orient=v_orient.get(), symmetry=v_sym.get(), test_anim=v_anim.get(), preview=v_prev.get(),
                 finger_count=int(v_fing.get()), clips=chosen_clips(),
                 extras=chosen_extras(), preset=v_preset.get(), in_place=v_inplace.get(), recent=recent[:12],
                 gizmo_size=int(st.get("gizmo_size", 12)), brush_px=int(st.get("brush_px", 40)),
                 brush_str=int(st.get("brush_str", 50)), anim_speed=str(st.get("anim_speed", "1")))
        try:
            json.dump(d, open(SETTINGS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        except OSError:
            pass

    # ---------------- shared widgets
    # fill, hover, text, outline, and fill / text / outline when disabled
    BTN_PAL = {"primary": (C["accent"], C["accent_h"], "#ffffff", "#005bb8", "#26384d", "#7c8794", "#1f2d3d"),
               "normal": (C["btn"], C["btn_h"], "#e0e0e0", "#1a1a1a", "#2c2c2c", "#5a5a5a", "#1a1a1a"),
               "ghost": (C["panel2"], "#3a3a3a", "#d8d8d8", None, C["panel2"], "#5a5a5a", None)}
    BTN_PAL["small"] = BTN_PAL["head"] = BTN_PAL["normal"]
    C["bar"] = "#1c1c1c"  # the top bar: plain buttons, and the main actions in blue
    BTN_PAL["bar"] = (C["bar"], "#4a4a4a", "#d8d8d8", None, C["bar"], "#5a5a5a", None)
    BTN_PAL["main"] = BTN_PAL["primary"]
    btn_fonts = {f: tkfont.Font(root=root, font=f) for f in (F, FS, FB, ("Segoe UI", 10), ("Segoe UI Semibold", 10))}
    btn_images = {}

    def rounded(w, h, fill, line, outside, radius=3):
        """A w x h picture of a rounded button; the corners are blended into the colour outside it."""
        key = (w, h, fill, line, outside, radius)
        if key in btn_images:
            return btn_images[key]
        if len(btn_images) > 400:  # pictures still shown are kept by their buttons
            btn_images.clear()
        r, edge = px(radius), 1
        rgb = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (outside, line or fill, fill)]
        img = tk.PhotoImage(width=w, height=h)
        img.put(line or fill, to=(0, 0, w, h))
        img.put(fill, to=(edge, edge, w - edge, h - edge))
        for y in range(r):
            for x in range(r):
                d = ((r - x - .5) ** 2 + (r - y - .5) ** 2) ** .5
                a = min(max(r - d + .5, 0.0), 1.0)         # inside the button
                b = min(max(r - edge - d + .5, 0.0), 1.0)  # inside its outline
                c = "#%02x%02x%02x" % tuple(int(o + (e + (f - e) * b - o) * a + .5) for o, e, f in zip(*rgb))
                for cx, cy in ((x, y), (w - 1 - x, y), (x, h - 1 - y), (w - 1 - x, h - 1 - y)):
                    img.put(c, to=(cx, cy, cx + 1, cy + 1))
        btn_images[key] = img
        return img

    class RoundButton(tk.Label):
        """A label on a rounded picture. Its own bg is the colour around the button."""
        radius = 3

        def __init__(self, parent, text, pad, font):
            self.pad, self.look, self.font = pad, (C["btn"], None), btn_fonts[font]
            super().__init__(parent, text=text, bg=parent.cget("bg"), font=font, bd=0, padx=0, pady=0,
                             highlightthickness=0, compound="center", cursor="hand2")
            self.bind("<Configure>", self.fill)

        def fill(self, e):
            """Fills the room it gets, but keeps asking for what its text needs when there is too little for a moment."""
            w, h = self.need()
            self.draw(max(w, e.width), max(h, e.height))

        def need(self):
            return (self.font.measure(self.cget("text")) + 2 * self.pad[0], self.font.metrics("linespace") + 2 * self.pad[1])

        def draw(self, w=None, h=None):
            w, h = w or self.need()[0], h or self.need()[1]
            img = rounded(max(w, px(10)), max(h, px(10)), *self.look, self.cget("bg"), self.radius)
            if img is not getattr(self, "img", None):
                self.img = img
                super().configure(image=img)

        def configure(self, cnf=None, **kw):
            kw = {**(cnf or {}), **kw} if not isinstance(cnf, str) else kw
            if isinstance(cnf, str) or not kw:
                return super().configure(cnf)
            super().configure(**kw)
            if "text" in kw:
                self.draw()
            elif "bg" in kw:
                self.draw(self.img.width(), self.img.height())
        config = configure

        def paint(self, fill, fg, line, cursor):
            super().configure(fg=fg, cursor=cursor)
            self.look = (fill, line)
            img = getattr(self, "img", None)
            self.draw(*((img.width(), img.height()) if img else ()))

    class IconButton(RoundButton):
        """A button with one of the shared icons (bar_icons.py) in front of its text."""

        def __init__(self, parent, kind, text, pad, font):
            self.kind, self.size, space = kind, px(18), btn_fonts[font].measure(" ")
            self.spaces = -(-(self.size + px(6)) // space)  # the text is centred on the picture: spaces keep the room for the icon
            self.room = self.spaces * space
            super().__init__(parent, " " * self.spaces + text + " ", pad, font)

        def draw(self, w=None, h=None):
            w, h = max(w or self.need()[0], px(10)), max(h or self.need()[1], px(10))
            base, colour = rounded(w, h, *self.look, self.cget("bg"), self.radius), str(self.cget("fg"))
            key = (str(base), self.kind, colour, self.cget("text"))
            if key not in btn_images:
                icon = tk.PhotoImage(data=base64.b64encode(bar_icons.png(self.kind, self.size, colour)))
                img = btn_images[key] = tk.PhotoImage(width=w, height=h)
                img.tk.call(img, "copy", base)
                img.tk.call(img, "copy", icon, "-to", (w - self.font.measure(self.cget("text"))) // 2 + self.room - px(6) - self.size,
                            (h - self.size) // 2, "-compositingrule", "overlay")
            if btn_images[key] is not getattr(self, "img", None):
                self.img = btn_images[key]
                tk.Label.configure(self, image=self.img)

    class Chip(RoundButton):
        """A small button of the viewport and its tools. bg is the colour of the button itself; image is drawn on it."""
        radius = 2

        def __init__(self, parent, text="", font=F, padx=0, pady=0, bg="#2c2c2c", fg="#cfcfcf", cursor="hand2", image=None):
            self.icon = image
            super().__init__(parent, text, (padx, pady), font)
            self.configure(bg=bg, fg=fg, cursor=cursor)

        def need(self):
            return (self.icon.width() + 2 * self.pad[0], self.icon.height() + 2 * self.pad[1]) if self.icon else super().need()

        def draw(self, w=None, h=None):
            if not self.icon:
                return super().draw(w, h)
            w, h = w or self.need()[0], h or self.need()[1]
            base = rounded(w, h, *self.look, self.cget("bg"), self.radius)
            key = (str(base), str(self.icon))
            if key not in btn_images:
                img = btn_images[key] = tk.PhotoImage(width=w, height=h)
                img.tk.call(img, "copy", base)
                img.tk.call(img, "copy", self.icon, "-to", (w - self.icon.width()) // 2, (h - self.icon.height()) // 2,
                            "-compositingrule", "overlay")
            self.img = btn_images[key]
            tk.Label.configure(self, image=self.img)

        def configure(self, cnf=None, **kw):
            if cnf is not None or not kw:
                return super().configure(cnf, **kw)
            bg, icon = kw.pop("bg", None), kw.pop("image", None)
            if bg:
                self.look = (bg, "#005bb8" if bg in (C["accent"], C["accent_h"]) else "#1a1a1a")
            if icon:
                self.icon = icon
            if kw:
                super().configure(**kw)
            if bg or icon:
                img = getattr(self, "img", None)
                self.draw(*((img.width(), img.height()) if img else ()))
        config = configure

    def button(parent, text, cmd, kind="normal"):
        pal = list(BTN_PAL[kind])
        pad = {"small": (px(8), px(3)), "head": (px(9), 0), "bar": (px(10), px(4)), "main": (px(12), px(4))}.get(kind, (px(13), px(6)))
        font = {"bar": ("Segoe UI", 10), "main": ("Segoe UI Semibold", 10)}.get(kind, FB if kind == "primary" else F)
        icon, _, rest = text.partition("  ")
        b = IconButton(parent, icon, rest, pad, font) if icon in bar_icons.SHAPES else RoundButton(parent, text, pad, font)
        b.enabled = True

        def paint(hover=False):
            if b.enabled:
                b.paint(pal[1] if hover else pal[0], pal[2], pal[3], "hand2")
            else:
                b.paint(pal[4], pal[5], pal[6], "arrow")

        def release(e):
            if b.enabled and 0 <= e.x < b.winfo_width() and 0 <= e.y < b.winfo_height():
                cmd()

        def set_enabled(v):
            b.enabled = v
            paint()

        def set_kind(k):  # e.g. a step already done turns from blue to grey
            pal[:] = BTN_PAL[k]
            paint()
        b.bind("<Enter>", lambda e: paint(True))
        b.bind("<Leave>", lambda e: paint(False))
        b.bind("<ButtonRelease-1>", release)
        b.set_enabled = set_enabled
        b.set_kind = set_kind
        paint()
        return b

    def entry(parent, var):
        return ttk.Entry(parent, textvariable=var, font=F)

    def checkbox(parent, var, bg):
        s = px(15)
        cv = tk.Canvas(parent, width=s, height=s, bg=bg, highlightthickness=0, bd=0, cursor="hand2")

        def draw(*_):
            cv.delete("all")
            on = bool(var.get())
            cv.img = rounded(s, s, C["accent"] if on else C["input"], C["accent"] if on else "#4f4f4f", bg, 3)
            cv.create_image(0, 0, image=cv.img, anchor="nw")
            if on:
                cv.create_line(s * .24, s * .52, s * .43, s * .71, s * .77, s * .30, fill="#ffffff",
                               width=max(2, px(2)), capstyle="round", joinstyle="round")
        cv.bind("<Button-1>", lambda e: var.set(not var.get()))
        var.trace_add("write", draw)
        draw()
        return cv

    def segmented(parent, var, options):
        bg = parent.cget("bg")
        f = tk.Frame(parent, bg=bg)
        for i, (val, txt) in enumerate(options):
            w, h = btn_fonts[F].measure(txt) + 2 * px(12), btn_fonts[F].metrics("linespace") + 2 * px(3)
            b = tk.Radiobutton(f, text=txt, variable=var, value=val, indicatoron=0, bg=bg, fg=C["text"], selectcolor=bg,
                               activebackground=bg, activeforeground="#ffffff", relief="flat", offrelief="flat", bd=0,
                               font=F, padx=0, pady=0, highlightthickness=0, cursor="hand2", compound="center")
            b.imgs = [rounded(w, h, "#2c2c2c", "#1a1a1a", bg, 2), rounded(w, h, C["accent"], "#005bb8", bg, 2)]
            b.configure(image=b.imgs[0], selectimage=b.imgs[1])
            b.pack(side="left", padx=(0 if i == 0 else px(4), 0), pady=1)
        return f

    def slider(parent, var, lo, hi, step, bg):
        h = px(18)
        cv = tk.Canvas(parent, height=h, bg=bg, highlightthickness=0, bd=0, cursor="hand2")

        def draw(*_):
            cv.delete("all")
            w = cv.winfo_width()
            try:
                val = int(var.get())
            except (tk.TclError, ValueError):
                val = lo
            t = (min(max(val, lo), hi) - lo) / (hi - lo)
            x0, x1, y = px(7), w - px(7), h / 2
            xk = x0 + t * (x1 - x0)
            cv.create_line(x0, y, x1, y, fill="#101010", width=px(4), capstyle="round")
            cv.create_line(x0, y, xk, y, fill="#4a4a4a", width=px(4), capstyle="round")
            r = px(5)
            cv.create_oval(xk - r, y - r, xk + r, y + r, fill="#e6e6e6", outline="")

        def setx(e):
            x0, x1 = px(7), cv.winfo_width() - px(7)
            t = min(max((e.x - x0) / max(1, x1 - x0), 0.0), 1.0)
            var.set(int(round((lo + t * (hi - lo)) / step) * step))
        cv.bind("<Button-1>", setx)
        cv.bind("<B1-Motion>", setx)
        cv.bind("<Configure>", draw)
        var.trace_add("write", draw)
        return cv

    def tooltip(w, text):
        tip = {"win": None, "job": None}

        def show():
            t = tk.Toplevel(w)
            t.wm_overrideredirect(True)
            t.configure(bg=C["border"])
            tk.Label(t, text=text, bg="#202020", fg=C["text"], font=F, justify="left", padx=px(8), pady=px(5),
                     wraplength=px(340)).pack(padx=1, pady=1)
            t.geometry(f"+{w.winfo_rootx() + px(14)}+{w.winfo_rooty() + w.winfo_height() + px(2)}")
            tip["win"] = t

        def enter(e):
            tip["job"] = w.after(450, show)

        def leave(e):
            if tip["job"]:
                w.after_cancel(tip["job"])
                tip["job"] = None
            if tip["win"]:
                tip["win"].destroy()
                tip["win"] = None
        w.bind("<Enter>", enter, add="+")
        w.bind("<Leave>", leave, add="+")
        w.bind("<ButtonPress>", leave, add="+")

    # ---------------- top bar: icon, name, tagline and the main actions, as in the other programs
    top = tk.Frame(root, bg=C["bar"], height=px(42))
    top.pack(fill="x")
    top.pack_propagate(False)
    tk.Frame(root, bg="#151515", height=int(43 * S + 0.5) - px(42)).pack(fill="x")
    head = tk.Frame(top, bg=C["bar"], width=px(342), height=px(42) - 2)  # as wide in every program
    head.pack(side="left", anchor="n")
    head.pack_propagate(False)
    logo = tk.Canvas(head, width=px(26), height=px(26), bg=C["bar"], highlightthickness=0)
    logo.pack(side="left", padx=(px(10), px(8)))
    try:  # autorig_logo.png holds the logo at these sizes, left to right: take the one that fits
        sizes = (22, 28, 33, 39, 44, 55, 66)
        size = max([n for n in sizes if n <= px(26)] or sizes[:1])
        x = sum(n for n in sizes if n < size)
        strip = tk.PhotoImage(file=os.path.join(HERE, "autorig_logo.png"))
        logo.image = tk.PhotoImage(width=size, height=size)
        logo.tk.call(logo.image, "copy", strip, "-from", x, 0, x + size, size)
        logo.create_image(px(13), px(13), image=logo.image)
    except tk.TclError:
        pass
    tk.Label(head, text="Rigsmith AutoRig", bg=C["bar"], fg="#f0f0f0", font=FT, bd=0, padx=0).pack(side="left")
    tk.Label(head, text="Auto bones · Rigging · Skinning", bg=C["bar"], fg=C["dim"], font=("Segoe UI", 7), bd=0, padx=0).pack(
        side="left", padx=(px(8), 0))
    eng_txt = tk.Label(top, text="", bg=C["bar"], fg=C["text"], font=F)
    eng_txt.pack(side="right", padx=(0, px(14)))
    eng_dot = tk.Label(top, text="●", bg=C["bar"], font=FS)
    eng_dot.pack(side="right", padx=(0, px(4)))

    def command(text, tip, cmd, kind="bar"):
        b = button(top, text, cmd, kind)
        b.pack(side="left", padx=(0, px(4)))
        tooltip(b, tip)
        return b
    b_model = command("open  Open Model", "Choose a character model. You can also drop one on the window.", lambda: browse_input())
    b_det = command("joints  Detect Joints", "Step 1: finds the joints of the loaded character and shows them for editing.  (F4)",
                    lambda: detect_joints(), "main")
    b_run = command("play  Auto Rig", "Step 2: builds the bones at the joints shown and rigs / skins the character.  (F5)",
                    lambda: start_rig(), "main")
    b_stop = command("stop  Stop", "Stops the running job.", lambda: stop())
    b_keep = command("confirm  Confirm", "Keeps the rigged character in Actorsmith Studio: it shows under My Characters on the left, ready for "
                     "the next step. No file has to be saved.", lambda: confirm_result())
    if not studio_link.active():
        b_keep.pack_forget()
    b_save = command("export  Save Result", "Saves the rig you checked in the viewport (FBX / GLB / BLEND) to the output folder.  (Ctrl+S)",
                     lambda: save_result())
    b_open = command("folder  Output Folder", "Opens the folder the results are saved to.", lambda: open_out())
    tk.Frame(top, bg=C["border"], width=1).pack(side="left", fill="y", padx=(px(2), px(6)), pady=px(11))
    b_reset = command("reset  Reset…", "Start again: the options back to their defaults, the model and its rig cleared (Ctrl+N), or everything. Nothing on disk is deleted.", lambda: show_reset_menu())
    b_sample = command("add  Sample", "Creates a test human / chibi character and sets it as the input.", lambda: make_sample())
    b_batch = command("list  Batch", "Rigs many models one after another with the current settings, without editing joints.",
                      lambda: open_batch())

    def set_progress(frac, color=None):
        state["progress"] = (frac, color)
        prog.delete("all")
        w, h = prog.winfo_width(), px(8)
        prog.create_rectangle(0, 0, w, h, fill=C["input"], outline="")
        if frac > 0:
            prog.create_rectangle(0, 0, int(w * min(frac, 1.0)), h, fill=color or C["accent"], outline="")
        pct.configure(text=f"{int(frac * 100)}%" if frac > 0 else "")

    def set_status(text, kind="idle"):
        v_status.set(text)
        st_lbl.configure(fg={"idle": C["dim"], "busy": C["stage"], "ok": C["ok"], "err": C["err"], "warn": C["warn"]}[kind])

    # ---------------- body: details | viewport / output log
    pw = tk.PanedWindow(root, orient="horizontal", bg=C["bg"], sashwidth=px(4), bd=0, sashrelief="flat",
                        opaqueresize=True)
    pw.pack(fill="both", expand=True)
    det = tk.Frame(pw, bg=C["panel2"])
    det_body = tk.Frame(det, bg=C["panel2"])
    det_body.pack(fill="both", expand=True)
    rpw = tk.PanedWindow(pw, orient="vertical", bg=C["bg"], sashwidth=px(4), bd=0, sashrelief="flat",
                         opaqueresize=True)
    pw.add(det, minsize=px(400), width=px(500), stretch="never")  # as wide in every program
    pw.add(rpw, minsize=px(400), stretch="always")
    vp = tk.Frame(rpw, bg=C["panel2"])
    vp_head = tk.Frame(vp, bg=C["bar"])  # the viewport header, as in the other programs; filled below
    vp_head.pack(fill="x")
    tk.Frame(vp, bg="#151515", height=px(1)).pack(fill="x")
    vp_body = tk.Frame(vp, bg=C["panel2"])
    vp_body.pack(fill="both", expand=True)
    vp_bar = tk.Frame(vp_body, bg=C["panel2"])
    vp_bar.pack(fill="x", padx=px(4))
    vp_row = tk.Frame(vp_bar, bg=C["panel2"])
    vp_row.pack(side="top", fill="x")
    vp_turn = tk.Frame(vp_row, bg=C["panel2"])
    vp_turn.pack(side="left")
    vp_acts = tk.Frame(vp_bar, bg=C["panel2"])
    # what can be done with the result shown in the viewport
    b_unrig = button(vp_acts, "↶  Back to Unrigged", lambda: unrig(), "small")
    tooltip(b_unrig, "Discards the rig result and shows the model as it was before rigging.")
    b_img = button(vp_acts, "▧  Preview Image", lambda: open_preview_image(), "small")
    tooltip(b_img, "Shows the rendered rest pose and test pose in a new window.")
    b_anim = button(vp_acts, "▶  Test Animation", lambda: open_anim_window(), "small")
    tooltip(b_anim, "Plays a test motion that bends and straightens the limbs in a new 3D window.")
    for i, b in enumerate((b_unrig, b_img, b_anim)):
        b.pack(side="left", padx=(px(12) if i == 0 else 0, px(4)), pady=px(4))
    rpw.add(vp, minsize=px(220), stretch="always")
    # the log: under the details, as in Vivo VideoMocap, Lissom Motion Refine and One Click Retarget
    lg = tk.Frame(det, bg="#1a1a1a")
    lg.pack(side="bottom", fill="x", before=det_body)
    lg_bar = tk.Frame(lg, bg=C["header"], height=px(28) - 2, cursor="hand2")
    lg_bar.pack(fill="x")
    tk.Frame(lg, bg="#151515", height=1).pack(fill="x", pady=(0, 1))
    lg_bar.pack_propagate(False)
    lg_arrow = tk.Label(lg_bar, text="▼", bg=C["header"], fg=C["text"], font=("Segoe UI", 6), width=2)
    lg_arrow.pack(side="left", padx=(px(6) + 1, 0), pady=(0, 1))
    lg_name = tk.Label(lg_bar, text="Log", bg=C["header"], fg=C["bright"], font=FB, bd=0, padx=0)
    lg_name.pack(side="left", padx=(int(2.6 * S), 0))
    lg_body = tk.Frame(lg, bg="#1a1a1a", height=px(172))  # with its header 200, as in every program
    lg_body.pack_propagate(False)
    lg_body.pack(fill="x")

    def fold_log(e):
        shown = bool(lg_body.winfo_manager())
        lg_body.pack_forget() if shown else lg_body.pack(fill="x")
        lg_arrow.configure(text="▶" if shown else "▼")
    for w in (lg_bar, lg_arrow, lg_name):
        w.bind("<Button-1>", fold_log)

    # what the program is doing: above the log, the same in every program
    run = tk.Frame(det, bg=C["bg"])
    run.pack(side="bottom", fill="x", before=det_body)
    run_box = tk.Frame(run, bg=C["panel2"], height=px(90))
    run_box.pack(fill="x", pady=px(4))
    run_box.pack_propagate(False)
    run_head = tk.Frame(run_box, bg=C["header"], height=px(28) - 2)
    run_head.pack(fill="x")
    run_head.pack_propagate(False)
    tk.Frame(run_box, bg="#151515", height=1).pack(fill="x")
    tk.Label(run_head, text="Progress", bg=C["header"], fg=C["bright"], font=FB, padx=0, bd=0).pack(side="left", padx=px(12), pady=(2, 0))
    pct = tk.Label(run_head, text="", bg=C["header"], fg=C["dim"], font=F, padx=0)
    pct.pack(side="right", padx=px(12))
    el_lbl = tk.Label(run_head, text="", bg=C["header"], fg=C["dim"], font=F, padx=0)
    el_lbl.pack(side="right")
    prog = tk.Canvas(run_box, height=px(8), bg=C["input"], highlightthickness=0)
    prog.pack(side="bottom", fill="x", padx=px(12), pady=(0, px(10)))
    prog.bind("<Configure>", lambda e: set_progress(*state.get("progress", (0,))))
    st_lbl = tk.Label(run_box, textvariable=v_status, bg=C["panel2"], fg=C["dim"], font=F, anchor="w", justify="left", padx=0, pady=0, bd=0)
    st_lbl.pack(fill="both", expand=True, padx=px(12))
    st_lbl.bind("<Configure>", lambda e: st_lbl.configure(wraplength=e.width))

    # ----- details: scroll area
    swrap = tk.Frame(det_body, bg=C["bg"])
    swrap.pack(fill="both", expand=True)
    dcv = tk.Canvas(swrap, bg=C["panel2"], highlightthickness=0, bd=0, yscrollincrement=px(20))
    dsb = ttk.Scrollbar(swrap, orient="vertical", command=dcv.yview, style="UE.Vertical.TScrollbar")
    inner = tk.Frame(dcv, bg=C["panel2"])
    win_id = dcv.create_window(0, 0, window=inner, anchor="nw")
    dcv.pack(side="left", fill="both", expand=True)

    def yscroll(a, b):
        dsb.set(a, b)
        if float(a) <= 0.0 and float(b) >= 1.0:
            dsb.pack_forget()
        elif not dsb.winfo_ismapped():
            dsb.pack(side="right", fill="y", before=dcv)
    dcv.configure(yscrollcommand=yscroll)
    inner.bind("<Configure>", lambda e: dcv.configure(scrollregion=dcv.bbox("all")))
    dcv.bind("<Configure>", lambda e: dcv.itemconfigure(win_id, width=e.width))

    def is_inside(w, parent):
        p = str(parent)
        return w is not None and (str(w) == p or str(w).startswith(p + "."))

    def on_wheel(e):
        try:
            w = root.winfo_containing(e.x_root, e.y_root)
        except (KeyError, tk.TclError):  # pointer over a popup menu / combobox list
            return
        # Windows sends the wheel to the widget with keyboard focus: a 3D view under the mouse
        # gets it anyway (a viewport that had the focus handled it already and stopped it here)
        av_mod = globals().get("autorig_view")
        v = w if av_mod is not None else None
        while v is not None and not isinstance(v, av_mod.Viewport):
            v = getattr(v, "master", None)
        if v is not None:
            v._wheel(e)
            return
        if is_inside(w, swrap) and dcv.yview() != (0.0, 1.0):
            dcv.yview_scroll(-3 if e.delta > 0 else 3, "units")
    root.bind_all("<MouseWheel>", on_wheel, add="+")

    # ----- categories / property rows
    cats = []

    def recolor(w, old, new):
        try:
            if w.cget("bg") == old:
                w.configure(bg=new)
        except tk.TclError:
            pass
        for ch in w.winfo_children():
            recolor(ch, old, new)

    def category(title):
        c = {"open": True}
        fr = tk.Frame(inner, bg=C["panel"])
        fr.pack(fill="x")
        h = tk.Frame(fr, bg=C["header"], height=px(28) - 2)
        h.pack(fill="x")
        tk.Frame(fr, bg="#151515", height=1).pack(fill="x", pady=(0, 1))
        h.pack_propagate(False)
        arrow = tk.Label(h, text="▼", bg=C["header"], fg=C["text"], font=("Segoe UI", 6), width=2)
        arrow.pack(side="left", padx=(px(6) + 1, 0), pady=(0, 1))
        tl = tk.Label(h, text=title, bg=C["header"], fg=C["bright"], font=FB, bd=0, padx=0)
        tl.pack(side="left", padx=(int(2.6 * S), 0))
        c["body"] = tk.Frame(fr, bg=C["row_line"])
        c["body"].pack(fill="x")

        def toggle(e=None):
            c["open"] = not c["open"]
            arrow.configure(text="▼" if c["open"] else "▶")
            show_rows()

        def hover(on):
            for w in (h, arrow, tl):
                w.configure(bg=C["header_h"] if on else C["header"])
        for w in (h, arrow, tl):
            w.bind("<Button-1>", toggle)
            w.configure(cursor="hand2")
        h.bind("<Enter>", lambda e: hover(True))
        h.bind("<Leave>", lambda e: hover(is_inside(root.winfo_containing(e.x_root, e.y_root), h)))
        c["arrow"] = arrow
        cats.append(c)
        return c

    def prop(c, label, tip=None, desc=None):
        r = tk.Frame(c["body"], bg=C["panel"])
        r.columnconfigure(0, minsize=px(198))  # the value starts at the same place in every program
        r.columnconfigure(2, weight=1)
        r.rowconfigure(0, minsize=px(28))
        lab = tk.Label(r, text=label, bg=C["panel"], fg=C["text"], font=F, anchor="w", bd=0, padx=0)
        lab.grid(row=0, column=0, sticky="w", padx=(px(22), px(6)))
        v = tk.Frame(r, bg=C["panel"])
        v.grid(row=0, column=2, sticky="ew", padx=(0, px(10)), pady=px(2))
        if tip:
            tooltip(lab, tip)
        if desc:  # a short explanation in small text under the setting
            d = tk.Label(r, text=desc, bg=C["panel"], fg=C["dim"], font=FS, anchor="w", justify="left", bd=0, padx=0)
            d.grid(row=1, column=2, sticky="ew", padx=(0, px(10)), pady=(0, px(6)))
            r.bind("<Configure>", lambda e, d=d: d.configure(wraplength=max(e.width - px(210), px(120))), add="+")

        def enter(e):
            recolor(r, C["panel"], C["row_h"])

        def leave(e):
            if not is_inside(root.winfo_containing(e.x_root, e.y_root), r):
                recolor(r, C["row_h"], C["panel"])
        r.bind("<Enter>", enter)
        r.bind("<Leave>", leave)
        r.pack(fill="x", pady=(0, 1))
        return v

    def show_rows():
        for c in cats:
            if c["open"]:
                c["body"].pack(fill="x")
            else:
                c["body"].pack_forget()

    def file_value(v, var, browse):
        e = entry(v, var)
        e.pack(side="left", fill="x", expand=True)
        button(v, "…", browse, "small").pack(side="left", padx=(px(4), 0))

        def show_end(*_):  # long paths: keep the file name visible
            if root.focus_get() is not e:
                e.after_idle(lambda: e.xview_moveto(1.0))
        var.trace_add("write", show_end)
        e.bind("<FocusOut>", show_end, add="+")
        e.after(50, show_end)

    def browse_input():
        p = filedialog.askopenfilename(title="Choose a character model", filetypes=[
            ("3D models", " ".join("*" + e for e in MODEL_EXTS)), ("All files", "*.*")])
        if p:
            v_input.set(p)
            if not v_out.get():
                v_out.set(os.path.join(os.path.dirname(p), "rigged"))

    def browse_out():
        p = filedialog.askdirectory(title="Choose the output folder")
        if p:
            v_out.set(p)

    def browse_blender():
        p = filedialog.askopenfilename(title="Engine executable", filetypes=[("Programs", "*.exe"), ("All files", "*.*")])
        if p:
            v_blender.set(p)

    def check_value(v, var):
        checkbox(v, var, C["panel"]).pack(side="left")

    # input / output
    c_io = category("Input / Output")
    v_in_row = prop(c_io, "Character Model", "FBX, OBJ, GLB, GLTF, STL, PLY, DAE, BLEND")
    file_value(v_in_row, v_input, browse_input)
    b_recent = button(v_in_row, "▾", lambda: show_recent(), "small")
    b_recent.pack(side="left", padx=(px(2), 0))
    tooltip(b_recent, "Recently opened models")

    def show_recent():
        mnu = tk.Menu(root, tearoff=0, bg=C["panel2"], fg=C["text"], activebackground=C["accent"],
                      activeforeground="#ffffff", bd=0, font=F)
        if not recent:
            mnu.add_command(label="No recent models", state="disabled")
        for f in recent:
            mnu.add_command(label=f, state="normal" if os.path.isfile(f) else "disabled",
                            command=lambda f=f: v_input.set(f) if not state["busy"] else None)
        if recent:
            mnu.add_separator()
            mnu.add_command(label="Clear the list", command=lambda: (recent.clear(), save_settings()))
        mnu.tk_popup(b_recent.winfo_rootx(), b_recent.winfo_rooty() + b_recent.winfo_height())

    def add_recent(f):
        f = os.path.abspath(f)
        if f in recent:
            recent.remove(f)
        recent.insert(0, f)
        del recent[12:]
        save_settings()

    # rigging
    c_rig = category("Rigging")
    vs = prop(c_rig, "Skinning Method", "How the weights (which vertices each bone moves, and how much) are calculated.")
    segmented(vs, v_skin, [(k, SKIN_SHORT[k]) for k, _ in SKIN_CHOICES]).pack(anchor="w")
    skin_desc = tk.Label(vs, text="", bg=C["panel"], fg=C["dim"], font=FS, anchor="w", justify="left")
    skin_desc.pack(anchor="w", fill="x", pady=(px(4), 0))
    v_skin.trace_add("write", lambda *_: skin_desc.configure(text=dict(SKIN_CHOICES)[skin_key()]))
    skin_desc.configure(text=dict(SKIN_CHOICES)[skin_key()])

    vr = prop(c_rig, "Voxel Resolution", "Higher is more precise but slower. Raise it if the fingers are close together. (64 - 256)",
              "Detail of the 3D grid used to find the joints and weights. Higher = finer but slower; raise it if legs or fingers merge.")
    ttk.Spinbox(vr, from_=64, to=256, increment=16, textvariable=v_res, width=5, font=F, justify="center").pack(side="left")
    slider(vr, v_res, 64, 256, 16, C["panel"]).pack(side="left", fill="x", expand=True, padx=(px(10), 0))

    vfb = prop(c_rig, "Finger Bones", "How many fingers get bones (3 bones each). Applied when you press Detect Joints.",
               "5: thumb to pinky.  3: thumb, index, middle (cartoon / mitten hands; on a 4-finger hand each takes two fingers).  "
               "None: the whole hand moves with one bone. Press Detect Joints again after changing it.")
    segmented(vfb, v_fing, [("5", "5 Fingers"), ("3", "3 Fingers"), ("0", "None")]).pack(anchor="w")
    vx = prop(c_rig, "Extra Bones", "Optional bones added when you rig. Leave them off for a plain Mixamo / Humanoid skeleton.",
              "Twist: forearm keeps its shape when the hand turns.  Face: jaw + eyes.  Chains: long hair, ponytail, cape, "
              "tail hanging behind the body. Applied when you press Auto Rig.")
    for k, (nm, tip) in EXTRA_BONES.items():
        cell = tk.Frame(vx, bg=C["panel"])
        cell.pack(side="top", anchor="w", pady=(0, px(2)))
        checkbox(cell, v_extra[k], C["panel"]).pack(side="left")
        lb = tk.Label(cell, text=nm, bg=C["panel"], fg=C["text"], font=F, cursor="hand2")
        lb.pack(side="left", padx=(px(5), 0))
        lb.bind("<Button-1>", lambda e, k=k: v_extra[k].set(not v_extra[k].get()))
        tooltip(lb, tip)
    check_value(prop(c_rig, "Auto Orientation", "Turns the model so that it faces -Y with +Z up.",
              "Stands the model up and turns it to face the front automatically. Off: used as it is in the file."), v_orient)
    check_value(prop(c_rig, "Force Symmetry", "Makes the left and right joint positions symmetric.",
              "Places the left and right joints as mirror images. Turn off for asymmetric poses or characters."), v_sym)

    # validation
    c_val = category("Validation")
    check_value(prop(c_val, "Export Animations", "Adds the chosen test animations to the exported file, to check the deformation right away in your engine. All of them can be played in the Test Animation window either way.",
              "Puts the test animations chosen below into the saved file, to check the rig in your engine."), v_anim)
    vf = prop(c_val, "Animations", "Which test animations go into the exported file. Applied when you rig.",
              "Which test animations (walk, run, dance…) are exported. Applied when you press Auto Rig.")
    clip_sum = tk.Label(vf, text="", bg=C["panel"], fg=C["text"], font=F, anchor="w")
    clip_sum.pack(side="left", fill="x", expand=True)

    def upd_clip_sum(*_):
        ks = chosen_clips()
        names = [clip_keys[k] for k in ks]
        clip_sum.configure(text=("none" if not names else ", ".join(names[:3]) + (f"  +{len(names) - 3}" if len(names) > 3 else "")),
                           fg=C["text"] if v_anim.get() else C["dim"])
    for _v in list(v_clips.values()) + [v_anim]:
        _v.trace_add("write", upd_clip_sum)
    button(vf, "Choose…", lambda: choose_clips(), "small").pack(side="left", padx=(px(4), 0))
    upd_clip_sum()
    check_value(prop(c_val, "Preview Image", "Renders the rest pose and a test pose. After rigging, open it with the 'Preview Image' button.",
              "Renders a picture of the rest pose and a test pose, saved with the result."), v_prev)

    # engine
    c_eng = category("Engine")
    file_value(prop(c_eng, "Engine Path", "The engine program used in the background.",
              "The program that does the rigging in the background. Found automatically; change it only if needed."),
               v_blender, browse_blender)

    def upd_engine(*_):
        b = v_blender.get().strip()
        if b and os.path.isfile(b):
            eng_txt.configure(text="", fg=C["text"])
            eng_dot.configure(text="")
        else:
            eng_txt.configure(text="Engine not found", fg=C["err"])
            eng_dot.configure(text="●", fg=C["err"])
    v_blender.trace_add("write", upd_engine)
    upd_engine()

    # ----- viewport (3D)
    vp_cap = tk.Label(vp_row, text="", bg=C["panel2"], fg=C["dim"], font=FS)
    vp_cap.pack(side="right", padx=px(10))
    vp_score = tk.Label(vp_acts, text="", bg=C["panel2"], font=FB)
    vp_score.pack(side="left", padx=px(8))

    def toggle_btn(parent, text, get, set_, tip=None):
        b = Chip(parent, text=text, font=F, padx=px(9), pady=px(3))

        def paint(*_):
            on = get()
            if not b.enabled:
                b.configure(bg="#242424", fg="#5a5a5a", cursor="arrow")
            else:
                b.configure(bg=C["accent"] if on else "#2c2c2c", fg="#ffffff" if on else "#cfcfcf", cursor="hand2")
        b.enabled = True

        def click(e):
            if b.enabled:
                set_(not get())
                paint()
        b.bind("<Button-1>", click)
        b.paint = paint

        def set_enabled(v):
            b.enabled = v
            paint()
        b.set_enabled = set_enabled
        paint()
        if tip:
            tooltip(b, tip)
        return b

    def two_rows(bar, first, second, fixed=None):
        """second stands beside first, or under it when the window is too narrow for both."""
        state_ = {}

        def fit(e=None):
            room = bar.winfo_width() - (fixed.winfo_reqwidth() + px(16) if fixed else 0)
            if room < px(50):  # not on screen yet
                return
            wide = first.winfo_reqwidth() + second.winfo_reqwidth() <= room
            if state_.get("wide") != wide:
                state_["wide"] = wide
                second.pack_forget()
                second.pack(**(dict(in_=first.master, side="left") if wide else dict(in_=bar, side="top", anchor="w", padx=(px(6), 0))))

        bar.bind("<Configure>", fit, add="+")
        if fixed is not None:  # its text changes, and with it the room that is left
            fixed.bind("<Configure>", fit, add="+")
        fit()

    def view_toolbar(bar, vw, views, anim=None):
        """The viewport header, in the same order as in the other programs: title, what to draw, the split, Reset View.
        anim: how the animation player turns Follow on and off."""
        row = tk.Frame(bar, bg=C["bar"], height=px(33))  # with its line 34, as in every program
        row.pack(side="top", fill="x")
        row.pack_propagate(False)
        common, own = tk.Frame(row, bg=C["bar"]), tk.Frame(bar, bg=C["bar"])
        title = tk.Frame(common, bg=C["bar"])
        title.pack(side="left", padx=(px(10), px(12)))
        tk.Label(title, text="3D Viewport", bg=C["bar"], fg="#e6e6e6", font=FB, padx=px(7), bd=0).pack()
        tk.Frame(title, bg=C["accent"], height=px(2)).pack(fill="x")
        tg = []

        def add(txt, attr, tip, set_=None, gap=0, to=common):
            b = toggle_btn(to, txt, lambda: getattr(vw, attr), set_ or (lambda v: (setattr(vw, attr, v), vw.request())), tip)
            b.pack(side="left", padx=(px(gap), px(4)), pady=px(5))
            b.attr = attr
            tg.append(b)
        add("Mesh", "show_mesh", "Shows or hides the character mesh.")
        add("Bones", "show_bones", "Shows or hides the bones (orange lines) and joints (blue dots). They show through the mesh.")
        add("Grid", "show_grid", "Ground grid.")
        if anim:
            add("Trail", "show_trail", "Path of the hips on the ground (bright part: already played).")
            add("Follow", "follow", "Camera follows the character. Off: the view shows the whole path, so you see it travel "
                                    "(walk, run and jump really move forward).", anim)
        lay = ttk.Combobox(common, values=[v[0] for v in autorig_view.LAYOUTS.values()], state="readonly", width=25, font=F)
        lay.current(0)
        lay.pack(side="left", pady=px(5))

        def set_layout(e=None):
            views.set(list(autorig_view.LAYOUTS)[lay.current()])
            vw.focus_set()
        lay.bind("<<ComboboxSelected>>", set_layout)
        tooltip(lay, "Several views at once. Click a view's name (bottom left) to change it; double click a view to show it big, "
                     "and again to go back. Joints are edited and weights painted in the main view.")
        bar.layout_box, bar.set_layout = lay, set_layout
        add("Weights", "show_weights", "Colours each vertex with the colour of the bone that moves it most. Available after rigging.",
            gap=12, to=own)
        add("Wire", "wire", "Shows the mesh as a wireframe.", to=own)
        add("🔒 Lock", "lock_view", "Keeps Front / Back / Side / Top / Bottom views fixed: left drag pans instead of turning "
                                   "the camera, so the view never changes while you edit joints. Perspective still orbits.", to=own)
        if not anim:
            add("✥ Edit Joints", "edit", "Move the joints by hand: click a blue dot and drag it, then re-rig. Available after rigging.",
                lambda v: set_edit_mode(v), 8, own)
            add("🖌 Paint Weights", "paint", "Fix the skin weights by hand: pick a bone, then paint where it should (Add) or should not "
                                           "(Subtract) move the mesh, or Smooth the edges. Available after rigging.",
                lambda v: set_paint_mode(v), to=own)
        reset = Chip(row, text="Reset View", font=F, padx=px(9), pady=px(3), cursor="hand2", bg="#2c2c2c", fg="#cfcfcf")
        reset.pack(side="right", padx=px(8), pady=px(5))
        reset.bind("<Button-1>", lambda e: [v.reset_view() for v in [vw] + vw.mirrors])
        common.pack(side="left")
        two_rows(bar, common, own, reset)
        tooltip(reset, "Camera back to the start. Left drag turns, right drag moves, the wheel zooms, F frames the whole model.")

        def refresh(*_):
            for b in tg:
                if b.attr == "show_weights":
                    b.set_enabled(vw.has_rig)
                if b.attr == "edit":
                    b.set_enabled(vw.can_edit and not state["busy"])
                if b.attr == "paint":
                    b.set_enabled(vw.has_rig and bool(state["result"]) and not state["busy"])
                b.paint()
        bar.refresh = refresh
        refresh()
        return bar

    vp_holder = tk.Frame(vp_body, bg="#1a1a1a")
    if VIEW_OK:
        vw = autorig_view.Viewport(vp_holder)

        def take_drops(v):  # a file can be dropped on every view
            try:
                v.drop_target_register(DND_FILES)
                v.dnd_bind("<<Drop>>", on_drop)
            except Exception:
                pass
        views = autorig_view.Views(vp_holder, vw, take_drops)
        vp_tools = view_toolbar(vp_head, vw, views)
        vw.on_change = lambda v: vp_tools.refresh()
        tk.Label(vp_turn, text="Orientation", bg=C["panel2"], fg=C["dim"], font=FS).pack(side="left", padx=(px(4), px(8)))
        Rz = lambda d: np.round([[math.cos(math.radians(d)), -math.sin(math.radians(d)), 0],
                                 [math.sin(math.radians(d)), math.cos(math.radians(d)), 0], [0, 0, 1]])
        Rx = lambda d: np.round([[1, 0, 0], [0, math.cos(math.radians(d)), -math.sin(math.radians(d))],
                                 [0, math.sin(math.radians(d)), math.cos(math.radians(d))]])
        Ry = lambda d: np.round([[math.cos(math.radians(d)), 0, math.sin(math.radians(d))], [0, 1, 0],
                                 [-math.sin(math.radians(d)), 0, math.cos(math.radians(d))]])
        turn_btns = []
        for txt, R, tip in (("↺ 90°", Rz(90), "Turns the character 90° to the left (around the vertical axis)."),
                            ("↻ 90°", Rz(-90), "Turns the character 90° to the right (around the vertical axis)."),
                            ("⇄ Front / Back", Rz(180), "Turns the character around 180°, for a model that faces backwards."),
                            ("⇅ Upside Down", Ry(180), "Flips the character upside down."),
                            ("⤓ Tip Forward 90°", Rx(-90), "Tips the character forward 90°: stands up a model lying on its back, lays down a standing one."),
                            ("⤒ Tip Back 90°", Rx(90), "Tips the character back 90°: stands up a model lying on its front.")):
            b = Chip(vp_turn, text=txt, font=FS, padx=px(7), pady=px(2), cursor="hand2", bg=C["btn"], fg=C["text"])
            b.pack(side="left", padx=(0, px(4)), pady=px(4))
            b.bind("<Button-1>", lambda e, R=R: turn_model(R))
            tooltip(b, tip)
            turn_btns.append(b)
        b_treset = Chip(vp_turn, text="Reset", font=FS, padx=px(7), pady=px(2), cursor="hand2", bg=C["btn"], fg=C["text"])
        b_treset.pack(side="left", padx=(px(4), px(4)), pady=px(4))
        b_treset.bind("<Button-1>", lambda e: turn_model(None))
        turn_btns.append(b_treset)
        tooltip(b_treset, "Back to the orientation of the file (automatic orientation is used again).")
        vp_turn_lbl = tk.Label(vp_row, text="", bg=C["panel2"], fg=C["dim"], font=FS)
        vp_turn_lbl.pack(side="right", padx=px(6))
        two_rows(vp_bar, vp_turn, vp_acts, fixed=vp_turn_lbl)
        # joint editing bar (shown in edit mode)
        vp_edit = tk.Frame(vp_body, bg="#2b2a20")
        el = tk.Label(vp_edit, text="✥ Edit", bg="#2b2a20", fg="#ffd84a", font=FB)
        el.pack(side="left", padx=(px(8), px(8)))
        tooltip(el, "Drag a dot or its arrows to move a joint; rings turn the joints below it.  "
                    "Double-click: + joints below · Shift+drag: box select · Shift+click: add/remove · "
                    "Ctrl+drag: unselect · W move · E rotate · Ctrl+Z undo")
        ed_joint = tk.Label(vp_edit, text="", bg="#2b2a20", fg=C["text"], font=FS, width=17, anchor="w")
        ed_joint.pack(side="left")
        ed_mirror = toggle_btn(vp_edit, "Mirror L/R", lambda: vw.mirror, lambda v: setattr(vw, "mirror", v),
                               "Moving a left joint also moves the right one as a mirror image (and the other way round).")
        ed_mirror.pack(side="left", padx=(0, 1), pady=px(4))
        ed_reset = Chip(vp_edit, text="Reset", font=FS, padx=px(7), pady=px(2), cursor="hand2",
                            bg=C["btn"], fg=C["text"])
        ed_reset.pack(side="left", padx=(px(4), 1), pady=px(4))
        ed_reset.bind("<Button-1>", lambda e: vw.reset_joints())
        tooltip(ed_reset, "Puts every joint back where the automatic rig placed it.")
        for txt, fn, tip in (("Save…", lambda: save_joint_preset(), "Saves these joint positions to a file, to reuse them on a similar character."),
                             ("Load…", lambda: load_joint_preset(), "Loads joint positions saved with 'Save…'. They are fitted to this model's height and position.")):
            jb = Chip(vp_edit, text=txt, font=FS, padx=px(7), pady=px(2), cursor="hand2", bg=C["btn"], fg=C["text"])
            jb.pack(side="left", padx=(1, 0), pady=px(4))
            jb.bind("<Button-1>", lambda e, fn=fn: fn())
            tooltip(jb, tip)
        ed_modes = {}
        for key, txt, tip in (("move", "✥ Move", "Arrows: move the joint along X / Y / Z  (W)"),
                              ("rotate", "⟲ Rotate", "Rings: turn the joints below the selected one around X / Y / Z  (E)")):
            mb = Chip(vp_edit, text=txt, font=FS, padx=px(7), pady=px(2), cursor="hand2", bg=C["btn"], fg=C["text"])
            mb.pack(side="left", padx=(px(6) if key == "move" else 1, 0), pady=px(4))
            mb.bind("<Button-1>", lambda e, k=key: vw.set_gizmo(k))
            tooltip(mb, tip)
            ed_modes[key] = mb
        for txt, fn, tip in (("↶", lambda: vw.undo(), "Undo the last joint move  (Ctrl+Z)"),
                             ("↷", lambda: vw.redo(), "Redo  (Ctrl+Shift+Z)")):
            ub = Chip(vp_edit, text=txt, font=FB, padx=px(8), pady=0, cursor="hand2", bg=C["btn"], fg=C["text"])
            ub.pack(side="left", padx=(px(4) if txt == "↶" else 1, 0), pady=px(4))
            ub.bind("<Button-1>", lambda e, fn=fn: fn())
            tooltip(ub, tip)
        # gizmo size: a share of the viewport height, the same on screen at any zoom
        v_giz = tk.IntVar(value=int(st.get("gizmo_size", 12)))
        tk.Label(vp_edit, text="Size", bg="#2b2a20", fg=C["dim"], font=FS).pack(side="left", padx=(px(8), px(2)))
        giz = slider(vp_edit, v_giz, 4, 30, 1, "#2b2a20")
        giz.configure(width=px(70))
        giz.pack(side="left", pady=px(4))
        tooltip(giz, "Size of the move arrows and rotation rings on screen. They keep this size whatever the zoom.")

        def set_giz(*_):
            vw.gizmo_frac = max(4, min(30, int(v_giz.get()))) / 100.0
            st["gizmo_size"] = int(v_giz.get())
            vw.request()
        v_giz.trace_add("write", set_giz)
        set_giz()
        ed_rerig = button(vp_edit, "▶  Auto Rig", lambda: rerig(), "primary")
        ed_rerig.pack(side="left", padx=px(8), pady=px(3))
        tooltip(ed_rerig, "Builds the bones at the joints you placed and computes the skinning again.")
        vp_paint = tk.Frame(vp_body, bg="#20262e")
        pl = tk.Label(vp_paint, text="🖌 Paint", bg="#20262e", fg="#8cc8ff", font=FB)
        pl.pack(side="left", padx=(px(8), px(8)))
        tooltip(pl, "Drag on the mesh to paint the chosen bone's weight.  Ctrl+click: pick the bone under the cursor.  "
                    "Alt+drag: orbit · RMB: pan · wheel: zoom · Ctrl+Z / Ctrl+Shift+Z: undo / redo a stroke.")
        v_pbone = tk.StringVar()
        cb_bone = ttk.Combobox(vp_paint, textvariable=v_pbone, state="readonly", width=14, font=FS)
        cb_bone.pack(side="left", pady=px(4))
        tooltip(cb_bone, "The bone whose weight you paint. Ctrl+click on the mesh picks the bone that moves that spot most.")
        v_pmode = tk.StringVar(value="add")
        segmented(vp_paint, v_pmode, [("add", "Add"), ("subtract", "Subtract"), ("smooth", "Smooth")]).pack(side="left", padx=(px(8), 0))
        v_prad = tk.IntVar(value=int(st.get("brush_px", 40)))
        v_pstr = tk.IntVar(value=int(st.get("brush_str", 50)))
        for txt, var, lo, hi, tip in (("Radius", v_prad, 8, 160, "Brush radius on screen (pixels)."),
                                      ("Strength", v_pstr, 5, 100, "How much one stroke changes the weight.")):
            tk.Label(vp_paint, text=txt, bg="#20262e", fg=C["dim"], font=FS).pack(side="left", padx=(px(8), px(2)))
            sc_ = slider(vp_paint, var, lo, hi, 1, "#20262e")
            sc_.configure(width=px(60))
            sc_.pack(side="left", pady=px(4))
            tooltip(sc_, tip)
        pb_undo = Chip(vp_paint, text="↶", font=FB, padx=px(8), pady=0, cursor="hand2", bg=C["btn"], fg=C["text"])
        pb_undo.pack(side="left", padx=(px(8), 0), pady=px(4))
        pb_undo.bind("<Button-1>", lambda e: vw.paint_undo())
        tooltip(pb_undo, "Undo the last stroke  (Ctrl+Z)")
        pb_redo = Chip(vp_paint, text="↷", font=FB, padx=px(8), pady=0, cursor="hand2", bg=C["btn"], fg=C["text"])
        pb_redo.pack(side="left", padx=(px(4), 0), pady=px(4))
        pb_redo.bind("<Button-1>", lambda e: vw.paint_redo())
        tooltip(pb_redo, "Redo the stroke  (Ctrl+Shift+Z)")
        pb_apply = button(vp_paint, "✔  Apply", lambda: apply_weights(), "primary")
        pb_apply.pack(side="left", padx=px(8), pady=px(3))
        tooltip(pb_apply, "Writes the painted weights into the rig result (FBX / GLB / BLEND in the work folder). "
                          "Then 'Save Result' saves them.")

        def paint_opts(*_):
            vw.paint_mode = v_pmode.get()
            vw.brush_px = int(v_prad.get())
            vw.brush_strength = int(v_pstr.get()) / 100.0
            st["brush_px"], st["brush_str"] = int(v_prad.get()), int(v_pstr.get())
            vw.request()
        for _v in (v_pmode, v_prad, v_pstr):
            _v.trace_add("write", paint_opts)
        paint_opts()

        def pick_bone_from_list(e=None):
            names = [str(x) for x in vw.model["names"]]
            if v_pbone.get() in names:
                vw.set_paint_bone(names.index(v_pbone.get()))
        cb_bone.bind("<<ComboboxSelected>>", pick_bone_from_list)
    else:
        vw = None
        vp_acts.pack(side="left")
    vp_holder.pack(fill="both", expand=True)
    vp_msg = tk.Label(vp_holder, bg="#292b30", fg="#8a8a8a", font=("Segoe UI", 11), justify="center")

    def vp_message(text):
        if text:
            vp_msg.configure(text=text)
            vp_msg.place(relx=0.5, rely=0.5, anchor="center")
        else:
            vp_msg.place_forget()
    if vw is not None:
        vp_msg.lift()
        vp_message("Drop a character model here, or choose one under 'Character Model' on the left")
    else:
        vp_message("Install the libraries for the 3D viewport with this command\n\n"
                   "python -m pip install numpy PyOpenGL pyopengltk tkinterdnd2\n\n" + (VIEW_ERR or ""))

    def show_score(sc):
        if sc is None:
            vp_score.configure(text="")
            return
        col = C["ok"] if sc >= 90 else (C["warn"] if sc >= 80 else C["err"])
        vp_score.configure(text=f"Quality score {sc:.1f}", fg=col)

    def set_edit_mode(on):
        if vw is None:
            return
        if on and vw.paint:
            set_paint_mode(False)
        vw.set_edit(on and not state["busy"])
        if vw.edit:
            vp_edit.pack(fill="x", before=vp_holder)
            vw.mirror = v_sym.get()
            ed_mirror.paint()
            set_status("Edit Joints  →  hover a dot to see its name, drag it or its arrows, then press 'Auto Rig'", "idle")
        else:
            vp_edit.pack_forget()
        on_joint_edit(vw)
        vp_tools.refresh()

    def on_joint_edit(v):
        for k, mb in ed_modes.items():
            mb.configure(bg=C["accent"] if v.gizmo == k else C["btn"])
        name = v.joint_name()
        if name is not None:
            p = v.model["jpos"][v.jsel]
            more = f"  +{len(v.jgroup) - 1}" if len(v.jgroup) > 1 else ""
            ed_joint.configure(text=f"{name}{more}   ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})")
        else:
            ed_joint.configure(text="no joint selected")
        ed_rerig.set_enabled((v.joints_changed or (state["joints"] is not None and not state["result"]))
                             and not state["busy"])
        b_run.set_kind("bar" if (state["result"] and not v.joints_changed) else "main")

    def edited_joints_file():
        """the shown joints (edited or not) as a --joints file, or None"""
        r = state["result"]
        src = (r or {}).get("rig") if r else state["joints"]
        if vw is None or not vw.can_edit or not src or not os.path.isfile(src):
            return None
        with open(src, encoding="utf-8") as f:
            E = json.load(f)
        m = vw.model
        for n, p in zip(m["jnames"], m["jpos"]):
            E["joints"][str(n)] = [float(x) for x in p]
        path = os.path.join(WORK, f"joints_{state['runs'] + 1}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(E, f)
        moved = [str(n) for n, a, b in zip(m["jnames"], m["jpos"], m["jpos0"]) if not np.allclose(a, b)]
        log("Rigging with the joints shown" + (": moved " + ", ".join(moved) if moved else " (none moved)"))
        return path

    def rerig():
        if state["busy"]:
            return
        if state["result"] or state["joints"]:
            path = edited_joints_file()
            if path is None:
                messagebox.showwarning("Auto Rig", "The joint data was not found. Press 'Detect Joints' again.")
                return
            start_rig(joints=path)

    # ----- joint presets (reuse joint positions on a similar character)
    def _fit_frame(m):
        lo, hi = m["V"].min(0), m["V"].max(0)
        return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]), float(hi[2] - lo[2]) or 1.0

    def save_joint_preset():
        if vw is None or not vw.can_edit:
            return
        path = filedialog.asksaveasfilename(title="Save joints", defaultextension=".json",
                                            initialfile=os.path.splitext(os.path.basename(v_input.get()))[0] + "_joints.json",
                                            filetypes=[("Rigsmith AutoRig joints", "*.json")])
        if not path:
            return
        base, hgt = _fit_frame(vw.model)
        d = {"autorig_joints": 1, "base": base.tolist(), "height": hgt,
             "joints": {str(n): [float(x) for x in p_] for n, p_ in zip(vw.model["jnames"], vw.model["jpos"])}}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1)
        log(f"Joints saved: {path}", "ok")
        set_status("Joints saved  ·  " + os.path.basename(path), "ok")

    def load_joint_preset():
        if vw is None or not vw.can_edit:
            return
        path = filedialog.askopenfilename(title="Load joints", filetypes=[("Rigsmith AutoRig joints", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            d = json.load(open(path, encoding="utf-8"))
            J = d["joints"]
        except Exception as e:
            messagebox.showerror("Load joints", f"Not a Rigsmith AutoRig joints file.\n\n{e}")
            return
        base, hgt = _fit_frame(vw.model)
        k = hgt / float(d.get("height") or hgt)
        b0 = np.array(d.get("base") or base, float)
        before = vw.model["jpos"].copy()
        n_ok = 0
        for i, n in enumerate(vw.model["jnames"]):
            if str(n) in J:
                vw.model["jpos"][i] = (np.array(J[str(n)], float) - b0) * k + base
                n_ok += 1
        vw._record(before)
        vw._posed = None
        vw.request()
        on_joint_edit(vw)
        log(f"Joints loaded from {os.path.basename(path)}: {n_ok} of {len(vw.model['jnames'])} matched"
            + (f", scaled x{k:.2f} to this model's height" if abs(k - 1) > 0.01 else ""), "ok")
        set_status(f"{n_ok} joints loaded  →  check them, then press 'Auto Rig' (F5)", "ok")

    # ----- weight painting
    def set_paint_mode(on):
        if vw is None:
            return
        if on:
            if state["busy"] or not state["result"] or not vw.has_rig:
                return
            if vw.edit:
                set_edit_mode(False)
            vw.stop()
            vw.set_frame(0) if vw.n_frames else None
            if vw._pw is None or vw.model is not getattr(vw, "_paint_model", None):
                if not vw.start_paint():
                    return
                vw._paint_model = vw.model
            names = [str(x) for x in vw.model["names"]]
            cb_bone.configure(values=names)
            if vw.paint_bone is None:
                vw.set_paint_bone(names.index("Spine") if "Spine" in names else 0)
            v_pbone.set(names[vw.paint_bone])
            vw.paint = True
            vw.show_weights = True
            vw._heat()
            vp_paint.pack(fill="x", before=vp_holder)
            set_status("Paint Weights  →  choose a bone (or Ctrl+click the mesh), paint, then 'Apply'", "idle")
        else:
            if vw.paint:
                vw.stop_paint()
            vp_paint.pack_forget()
        on_paint(vw)
        vp_tools.refresh()

    def on_paint(v):
        if v.paint_bone is not None and v.model is not None and "names" in v.model:
            v_pbone.set(str(v.model["names"][v.paint_bone]))
        pb_apply.set_enabled(v.weights_changed and not state["busy"])

    def apply_weights():
        r = state["result"]
        if vw is None or not r or state["busy"] or vw._pw is None:
            return
        outs = {os.path.splitext(f)[1].lower().lstrip("."): f for f in (r.get("outputs") or []) if os.path.isfile(f)}
        if "blend" not in outs:
            messagebox.showwarning("Apply Weights", "The rig file (.blend) of this result was not found. Rig again.")
            return
        b = check_blender()
        if not b:
            return
        names, idx, w = vw.paint_export()
        state["runs"] += 1
        npz = os.path.join(WORK, f"weights_{state['runs']}.npz")
        np.savez(npz, names=names, idx=idx, w=w)
        blend = outs["blend"]
        base = re.sub(r"_rigged$", "", os.path.splitext(os.path.basename(blend))[0])
        args = ["--rigged", blend, "--set-weights", npz, "--formats", ",".join(k for k in ("fbx", "glb", "blend") if k in outs),
                "--outdir", os.path.dirname(blend), "--name", base]

        def ok(done):
            vw.clear_paint_history()
            on_paint(vw)
            log("Painted weights applied to the rig result. Press '" + KEEP + "' to keep it.", "ok")
            set_status("Weights applied  →  'Save Result' saves them", "ok")
        launch(build_cmd(b, args), "Apply weights", ok)

    def open_batch():
        import autorig_batch
        autorig_batch.open_batch(dict(
            root=root, C=C, px=px, F=F, FB=FB, FS=FS, FT=FT, FM=FM, button=button, checkbox=checkbox,
            segmented=segmented, popup=popup, tooltip=tooltip, log=log, check_blender=check_blender,
            settings=lambda: dict(skin=skin_key(), res=res_value(), orient=v_orient.get(), symmetry=v_sym.get(),
                                  anim=v_anim.get(), preview=v_prev.get(), fingers=int(v_fing.get()),
                                  clips=chosen_clips(), extras=chosen_extras(), preset=v_preset.get(),
                                  in_place=v_inplace.get(), fbx=v_fbx.get(), glb=v_glb.get(), blend=v_blend.get()),
            outdir=v_out.get().strip(), st=st, save_settings=save_settings))

    def turn_text():
        t = state["turn"]
        if t is None:
            return "Auto orientation" if v_orient.get() else "As in the file"
        return "Set by hand  ·  face = blue arrow"

    def show_base(caption=None):
        """show the unrigged input model with the current turn"""
        m = state["base"]
        if vw is None or m is None:
            return
        set_edit_mode(False)
        set_paint_mode(False)
        if state["turn"] is not None:
            m = autorig_view.turned(m, state["turn"])
        state["model"] = m
        vp_message("")
        vw.set_model(m, keep_camera=caption is None)
        vp_tools.refresh()
        vp_turn_lbl.configure(text=turn_text())
        if caption:
            vp_cap.configure(text=caption)

    def drop_joints():
        had = state["joints"] is not None
        state["joints"] = None
        upd_result_btns()
        return had

    def drop_result(why=None):
        if drop_joints() and not state["result"]:
            return True
        if not state["result"]:
            return False
        state["result"] = None
        state["score"] = None
        show_score(None)
        close_anim_window()
        if why:
            log(why, "warn")
        upd_result_btns()
        return True

    def turn_locked():
        # the orientation is fixed once the joints are detected (they are placed in it)
        return state["busy"] or state["base"] is None or bool(state["joints"] or state["result"])

    def upd_turn_btns():
        if vw is None:
            return
        lock = turn_locked()
        for b in turn_btns:
            b.configure(fg="#555555" if lock else C["text"], cursor="arrow" if lock else "hand2")
        if state["base"] is not None:
            vp_turn_lbl.configure(text="Locked  ·  '↶ Back to Unrigged' to change" if (state["joints"] or state["result"])
                                  else turn_text())

    def turn_model(R):
        if turn_locked():
            return
        if R is None:
            state["turn"] = None
        else:
            t = state["turn"] if state["turn"] is not None else np.eye(3)
            state["turn"] = np.round(np.asarray(R, float) @ t)
            if np.allclose(state["turn"], np.eye(3)):
                state["turn"] = np.eye(3)  # turned back by hand: still no automatic orientation
        dropped = drop_result("Orientation changed: the joints / rig result were discarded. Press 'Detect Joints' again.")
        show_base("Loaded model  ·  " + os.path.basename(v_input.get()) if dropped else None)
        set_status("Orientation changed  →  press 'Detect Joints' (F4)", "idle")

    def unrig():
        if state["busy"] or not (state["result"] or state["joints"]) or state["base"] is None:
            return
        drop_result()
        show_base("Loaded model  ·  " + os.path.basename(v_input.get()))
        log("Back to the unrigged model. The joints / rig result were discarded.")
        set_status("Back to the unrigged model  →  press 'Detect Joints' (F4)", "idle")

    def show_reset_menu():
        """What can be reset, under the Reset button. The same three choices in every program."""
        mnu = tk.Menu(root, tearoff=0, bg=C["panel2"], fg=C["text"], activebackground=C["accent"], activeforeground="#ffffff", bd=0, font=F)
        mnu.add_command(label="Options Only", command=reset_options)
        mnu.add_command(label="Model and Result Only", accelerator="Ctrl+N", command=new_project)
        mnu.add_separator()
        mnu.add_command(label="Everything", command=lambda: new_project(options=True))
        mnu.tk_popup(b_reset.winfo_rootx(), b_reset.winfo_rooty() + b_reset.winfo_height())

    def reset_options(ask=True):
        """The options as in a new installation. The model, the output folder, the engine path and the recent models stay."""
        if state["busy"]:
            return
        fresh = [(v_fbx, True), (v_glb, False), (v_blend, False), (v_skin, "voxel"), (v_res, 128), (v_orient, True), (v_sym, True),
                 (v_anim, False), (v_prev, True), (v_fing, "5"), (v_preset, "unity"), (v_inplace, False),
                 *((v, k == "test") for k, v in v_clips.items()), *((v, False) for v in v_extra.values())]

        def differs(v, value):
            try:
                return v.get() != value
            except tk.TclError:  # a number field that was emptied
                return True
        changed = [(v, value) for v, value in fresh if differs(v, value)]
        if changed and ask and not messagebox.askyesno("Reset", "Put all options back to their defaults?\nThis cannot be undone."):
            return
        for v, value in changed:
            v.set(value)
        save_settings()
        log("The options are back to their defaults.")

    def new_project(options=False):
        if state["busy"]:
            return
        unsaved = state["result"] and state["saved_run"] != state["runs"]
        ask = ("The current rig result has not been saved to the output folder.\nDiscard it and start over?" if unsaved
               else "Clear the model and start over?" if v_input.get().strip() or state["base"] is not None else "")
        if options:
            ask = (ask or "Start over?") + "\nThe options go back to their defaults too. This cannot be undone."
        if ask and not messagebox.askyesno("Reset", ask):
            return
        state["view_tok"] += 1  # ignore a model that is still loading
        drop_result()
        state.update(base=None, model=None, turn=None, shown_input=None)
        v_input.set("")
        v_out.set("")
        if vw is not None:
            set_edit_mode(False)
            vw.set_model(None)
            vp_turn_lbl.configure(text="")
            vp_tools.refresh()
            vp_message("Drop a character model here, or choose one under 'Character Model' on the left")
        vp_cap.configure(text="")
        save_settings()
        log("──────── New ────────", "stage")
        if options:
            reset_options(ask=False)
        set_status("Ready", "idle")

    def show_model(path, caption):
        if vw is None or not path or not os.path.isfile(path):
            return False
        try:
            m = autorig_view.load_view(path)
        except Exception as e:
            log(f"Could not read the viewport data: {e}", "warn")
            return False
        state["model"] = m
        vp_message("")
        set_edit_mode(False)
        set_paint_mode(False)
        vw._pw = None
        vw.paint_bone = None
        vw.set_model(m)
        vp_tools.refresh()
        vp_cap.configure(text=caption)
        return True

    # ----- output log
    clr = button(lg_bar, "Clear", lambda: clear_log(), "head")
    clr.pack(side="right", fill="y", padx=px(8), pady=(int(4 * S), int(3.5 * S)))
    logbox = tk.Text(lg_body, height=1, wrap="word", font=FM, bg="#1a1a1a", fg=C["text"], relief="flat", bd=0,
                     padx=int(10 * S), pady=int(7.4 * S), highlightthickness=0, insertbackground=C["text"],
                     selectbackground=C["accent"], selectforeground="#ffffff")
    lsb = ttk.Scrollbar(lg_body, orient="vertical", command=logbox.yview, style="UE.Vertical.TScrollbar")

    def log_scroll(a, b):
        lsb.set(a, b)
        if float(a) <= 0.0 and float(b) >= 1.0:
            lsb.pack_forget()
        elif not lsb.winfo_manager():
            lsb.pack(side="right", fill="y", before=logbox)
    logbox.configure(yscrollcommand=log_scroll)
    logbox.pack(side="left", fill="both", expand=True)
    for tag, col in (("time", "#5a5a5a"), ("info", C["text"]), ("stage", C["stage"]), ("ok", C["ok"]),
                     ("warn", C["warn"]), ("err", C["err"]), ("raw", "#8b8b8b")):
        logbox.tag_configure(tag, foreground=col)
    logbox.configure(state="disabled")

    def log(s, kind="info", cat="LogRigsmith"):
        lvl = {"warn": "Warning: ", "err": "Error: "}.get(kind, "")
        logbox.configure(state="normal")
        for line in s.split("\n"):
            logbox.insert("end", time.strftime("[%H:%M:%S] "), "time")
            logbox.insert("end", f"{lvl}{line}\n", kind)
        logbox.configure(state="disabled")
        logbox.see("end")

    def clear_log():
        logbox.configure(state="normal")
        logbox.delete("1.0", "end")
        logbox.configure(state="disabled")

    # ---------------- actions
    def set_busy(b):
        state["busy"] = b
        b_sample.set_enabled(not b)
        b_model.set_enabled(not b)
        b_reset.set_enabled(not b)
        b_stop.set_enabled(b)
        if b and vw is not None and vw.edit:
            set_edit_mode(False)
        upd_result_btns()
        if vw is not None:
            vp_tools.refresh()

    def upd_result_btns():
        r = state["result"]
        b_save.set_enabled(bool(r) and not state["busy"])
        b_keep.set_enabled(bool(r) and not state["busy"])
        b_unrig.set_enabled(bool(r or state["joints"]) and not state["busy"] and state["base"] is not None)
        upd_turn_btns()
        has_model = state["base"] is not None or bool(v_input.get().strip())
        b_det.set_enabled(not state["busy"] and has_model)
        # once the joints are found, the next step (Auto Rig) is the blue one
        b_det.set_kind("bar" if (state["joints"] or r) else "main")
        # after rigging, saving is the next step (Auto Rig turns blue again if joints are edited)
        edited = bool(vw is not None and getattr(vw, "joints_changed", False))
        b_run.set_kind("bar" if (r and not edited) else "main")
        (b_keep if studio_link.active() else b_save).set_kind("main" if r else "bar")
        b_run.set_enabled(not state["busy"] and bool(state["joints"] or r))
        b_img.set_enabled(bool(r and r.get("preview") and os.path.isfile(r["preview"])))
        b_anim.set_enabled(bool(r) and vw is not None and state["model"] is not None and "anim" in state["model"])

    def check_blender():
        b = v_blender.get().strip()
        if not b or not os.path.isfile(b):
            messagebox.showerror("Engine not found", "The rigging engine was not found.\nSet its path under 'Engine'.")
            return None
        return b

    def launch(cmd, title, on_ok):
        state["t0"] = time.time()
        state["job_title"] = title
        set_busy(True)
        set_progress(0.02)
        set_status(title + "…", "busy")
        log(f"──────── {title}: start ────────", "stage")
        procs.clear()

        def work():
            ok, done, err = run_job(cmd, lambda line: q.put(("line", line)), procs)
            q.put(("end", (ok, done, err, on_ok)))
        threading.Thread(target=work, daemon=True).start()

    def detect_joints():
        if state["busy"]:
            return
        b = check_blender()
        if not b:
            return
        inp = v_input.get().strip()
        if not os.path.isfile(inp):
            messagebox.showwarning("No input", "Choose a character model file.")
            return
        if vw is None:  # no 3D viewport: joints cannot be edited, rig directly
            start_rig(direct=True)
            return
        if state["result"] and state["result"].get("rig") and vw.can_edit:
            # back from a rig result: keep the joints exactly as they were rigged / edited
            path = edited_joints_file()
            if path:
                m = {k: v for k, v in vw.model.items() if k not in ("anim", "anims", "clip_len", "clip_keys", "clip_names")}
                m["jpos"] = np.array(vw.model["jpos"], np.float32)
                drop_result()
                close_anim_window()
                state["joints"] = path
                state["model"] = m
                vw.set_model(m, keep_camera=True)
                vw.show_bones = True
                vp_cap.configure(text="Joints  ·  " + os.path.basename(inp) + "  ·  your last joints, edit them, then Auto Rig")
                set_edit_mode(True)
                upd_result_btns()
                set_status("Back to joint editing with your last joints  →  adjust, then press 'Auto Rig' (F5)", "ok")
                log("Back to joint editing: the joints are kept as you last placed them. "
                    "For a fresh detection press 'Back to Unrigged' first, then 'Detect Joints'.")
                return
        v_res.set(res_value())
        save_settings()
        state["runs"] += 1
        work = os.path.join(WORK, f"rig_{state['runs']}")
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work, exist_ok=True)
        view = os.path.join(work, "joints.npz")
        args = rig_args(os.path.abspath(inp), work, ["fbx"], skin_key(), res_value(),
                        v_orient.get(), v_sym.get(), False, False, int(v_fing.get())) + ["--detect-only", "--view", view]
        if state["turn"] is not None and state["base"] is not None:
            args.append("--turn=" + ",".join(f"{x:g}" for x in np.asarray(state["turn"]).ravel() + 0.0))
        drop_result()
        close_anim_window()
        log(f"Input: {inp}")

        def ok(done):
            shown = show_model(done.get("view"), "Joints  ·  " + os.path.basename(inp) + "  ·  check them, then Auto Rig")
            if not shown:
                return
            state["joints"] = done.get("rig")
            vw.show_bones = True
            set_edit_mode(True)
            upd_result_btns()
            on_joint_edit(vw)
            n = len(vw.model["jnames"])
            set_status(f"{n} joints detected  →  hover a dot to see its name, drag to fix it, then press 'Auto Rig' (F5)", "ok")
            log(f"Joints detected: {n}. Fix any that are off, then press 'Auto Rig'.", "ok")
            for wmsg in done.get("warnings") or []:
                log("Check the skeleton: " + wmsg, "warn")
        launch(build_cmd(b, args), "Detect joints", ok)

    def start_rig(joints=None, direct=False):
        if state["busy"]:
            return
        if joints is None and not direct:
            if state["joints"] or state["result"]:  # rig with the joints on screen
                rerig()
            else:  # step 1 first
                detect_joints()
            return
        b = check_blender()
        if not b:
            return
        inp = v_input.get().strip()
        if not os.path.isfile(inp):
            messagebox.showwarning("No input", "Choose a character model file.")
            return
        fm = ["fbx", "glb", "blend"]  # all of them in the work folder: 'Save Result' picks
        v_res.set(res_value())
        save_settings()
        state["runs"] += 1
        work = os.path.join(WORK, f"rig_{state['runs']}")
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work, exist_ok=True)
        view = os.path.join(work, "view.npz")
        args = rig_args(os.path.abspath(inp), work, fm, skin_key(), res_value(),
                        v_orient.get(), v_sym.get(), v_anim.get(), v_prev.get(), int(v_fing.get()), chosen_clips(),
                        chosen_extras())
        if vw is not None:
            args += ["--view", view]
        if joints:
            args += ["--joints", joints]
        elif state["turn"] is not None and state["base"] is not None:
            args.append("--turn=" + ",".join(f"{x:g}" for x in np.asarray(state["turn"]).ravel() + 0.0))
            log("Orientation: set by hand")
        log(f"Input: {inp}")
        state["result"] = None
        close_anim_window()
        upd_result_btns()

        def ok(done):
            score = done.get("score")
            state["joints"] = None
            state["result"] = dict(done, input=inp)
            if score is not None:
                state["score"] = float(score)
                show_score(float(score))
            shown = show_model(done.get("view"), "Rig result  ·  " + os.path.basename(inp))
            if shown:
                vw.show_bones = True
                vp_tools.refresh()
            upd_result_btns()
            set_status(f"Rigging done  ·  quality score {score} / 100  ·  check the joints in the viewport, then press '{KEEP}'",
                       "ok" if (score or 0) >= 80 else "warn")
            log("Rigging done. Nothing is saved yet: press '" + KEEP + "'.", "ok")
            for wmsg in done.get("warnings") or []:
                log("Check the skeleton: " + wmsg, "warn")
            if done.get("warnings"):
                log("Check that this is a full-body humanoid in a T-pose or A-pose. Arms touching the body, a pedestal or a mount can give wrong results.", "warn")
            elif score is not None and score < 80:
                log("The quality score is low. Try a higher voxel resolution or another skinning method.", "warn")
        launch(build_cmd(b, args), "Auto rig", ok)

    def confirm_result():
        """inside Actorsmith Studio: the rigged character goes into its library"""
        r = state["result"]
        if not r or state["busy"]:
            return
        if vw is not None and vw.weights_changed:
            messagebox.showinfo("Confirm", "The painted weights are not in the rig yet.\nPress 'Apply' in the paint bar first, then Confirm.")
            return
        outs = {os.path.splitext(f)[1].lower(): f for f in (r.get("outputs") or []) if os.path.isfile(f)}
        file = outs.get(".fbx") or outs.get(".glb")
        try:
            if not file:
                raise OSError("The rig result has no FBX or GLB file. Rig again.")
            name = studio_link.keep("characters", os.path.splitext(os.path.basename(file))[0], file, "Rigsmith AutoRig")
        except OSError as e:
            messagebox.showerror("Confirm", f"The character could not be confirmed.\n\n{e}")
            return
        state["saved_run"] = state["runs"]
        log(f"Confirmed. It is under My Characters on the left: {name}", "ok")
        set_status(f"Confirmed  ·  {name}  ·  see My Characters on the left", "ok")

    def open_from_studio():
        """opens what was picked in Actorsmith Studio's list"""
        root.after(250, open_from_studio)
        if root.grab_current() is not None:  # a window of its own waits for an answer
            return
        wanted = studio_link.receive()
        if not wanted:
            return
        if state["busy"]:
            messagebox.showinfo("Rigsmith AutoRig", "Pick it again when the current job has finished.")
            return
        if state["result"] and state["saved_run"] != state["runs"] and not messagebox.askyesno(
                "Rigsmith AutoRig", "The current rig result has not been confirmed or saved.\nOpen another character without keeping it?"):
            return
        v_input.set(wanted[1])
        log(f"Opened from My Characters: {wanted[1]}")
        set_status("Model loaded  →  press 'Detect Joints' (F4)", "idle")

    def save_result():
        """ask where and in which formats, then copy the result there"""
        r = state["result"]
        if not r or state["busy"]:
            return
        outs = {os.path.splitext(f)[1].lower().lstrip("."): f for f in (r.get("outputs") or []) if os.path.isfile(f)}
        win = popup("Save Result", 600, 500)
        win.transient(root)
        win.grab_set()
        body = tk.Frame(win, bg=C["bg"])
        body.pack(fill="both", expand=True, padx=px(18), pady=px(14))
        tk.Label(body, text="Save the rig result", bg=C["bg"], fg=C["text"], font=FB).pack(anchor="w")
        tk.Label(body, text="Choose the folder and the file formats. Nothing is written until you press Save.",
                 bg=C["bg"], fg=C["dim"], font=FS).pack(anchor="w", pady=(px(2), px(12)))
        # folder
        tk.Label(body, text="Save to folder", bg=C["bg"], fg=C["text"], font=F).pack(anchor="w")
        fr = tk.Frame(body, bg=C["bg"])
        fr.pack(fill="x", pady=(px(4), px(12)))
        v_dst = tk.StringVar(value=v_out.get().strip() or os.path.join(studio_link.outside(os.path.dirname(r["input"])), "rigged"))
        ttk.Entry(fr, textvariable=v_dst, font=F).pack(side="left", fill="x", expand=True)

        def pick():
            p_ = filedialog.askdirectory(title="Save to folder", initialdir=v_dst.get() if os.path.isdir(v_dst.get()) else None, parent=win)
            if p_:
                v_dst.set(p_)
        button(fr, "…", pick, "small").pack(side="left", padx=(px(6), 0))
        # formats
        tk.Label(body, text="File formats", bg=C["bg"], fg=C["text"], font=F).pack(anchor="w")
        fmts = (("fbx", "FBX", "Unity / Unreal / Maya / most 3D tools", v_fbx),
                ("glb", "GLB", "web, three.js, Godot, general glTF viewers", v_glb),
                ("blend", "BLEND", "Editable source file (.blend), to keep working on the rig", v_blend))
        for key, name, what, var in fmts:
            row = tk.Frame(body, bg=C["bg"])
            row.pack(fill="x", pady=px(2))
            checkbox(row, var, C["bg"]).pack(side="left")
            lb = tk.Label(row, text=name, bg=C["bg"], fg=C["text"] if key in outs else C["dim"], font=F, width=7, anchor="w", cursor="hand2")
            lb.pack(side="left", padx=(px(6), 0))
            lb.bind("<Button-1>", lambda e, var=var: var.set(not var.get()))
            tk.Label(row, text=what if key in outs else "not available for this result", bg=C["bg"], fg=C["dim"], font=FS).pack(side="left")
        v_extra = tk.BooleanVar(value=True)
        row = tk.Frame(body, bg=C["bg"])
        row.pack(fill="x", pady=(px(6), 0))
        checkbox(row, v_extra, C["bg"]).pack(side="left")
        tk.Label(row, text="Also save the preview image and the quality report", bg=C["bg"], fg=C["text"], font=FS).pack(side="left", padx=(px(6), 0))
        # export options
        tk.Label(body, text="Target engine", bg=C["bg"], fg=C["text"], font=F).pack(anchor="w", pady=(px(12), px(3)))
        segmented(body, v_preset, PRESETS).pack(anchor="w")
        tk.Label(body, text="Unreal adds a 'root' bone at the origin that carries the root motion of walk / run / jump.",
                 bg=C["bg"], fg=C["dim"], font=FS).pack(anchor="w", pady=(px(2), 0))
        row = tk.Frame(body, bg=C["bg"])
        row.pack(fill="x", pady=(px(8), 0))
        checkbox(row, v_inplace, C["bg"]).pack(side="left")
        tk.Label(row, text="Animations in place (walk / run / jump do not travel; sway and bounce stay)",
                 bg=C["bg"], fg=C["text"], font=FS).pack(side="left", padx=(px(6), 0))
        summary = tk.Label(body, text="", bg=C["bg"], fg=C["accent"], font=FS, anchor="w", justify="left")
        summary.pack(fill="x", pady=(px(12), 0))

        def chosen():
            files = [outs[k] for k, _, _, var in fmts if var.get() and k in outs]
            if v_extra.get():
                files += [f for f in (r.get("preview"), r.get("report")) if f and os.path.isfile(f)]
            return files

        def upd(*_):
            fs = chosen()
            summary.configure(text=("Will save:  " + ",  ".join(os.path.basename(f) for f in fs) + "\n→  " + v_dst.get().strip())
                              if fs else "Choose at least one format.", fg=C["accent"] if fs else C["warn"])
            b_ok.set_enabled(bool(fs) and bool(v_dst.get().strip()))
        bar = tk.Frame(win, bg=C["panel2"])
        bar.pack(fill="x", side="bottom")

        def do_save():
            out = v_dst.get().strip()
            files = chosen()
            if not files or not out:
                return
            fm = [k for k, _, _, var in fmts if var.get() and k in outs]
            if fm and (v_preset.get() != "unity" or v_inplace.get()) and "blend" in outs:
                # export options: the engine writes the files again from the rig
                b = check_blender()
                if not b:
                    return
                base = re.sub(r"_rigged$", "", os.path.splitext(os.path.basename(outs["blend"]))[0])
                args = ["--rigged", outs["blend"], "--dest-only", "--formats", ",".join(fm), "--outdir", out,
                        "--name", base, "--preset", v_preset.get()] + (["--in-place"] if v_inplace.get() else [])
                extra = [f for f in files if os.path.splitext(f)[1].lower() not in (".fbx", ".glb", ".blend")]
                v_out.set(out)
                save_settings()
                win.destroy()

                def ok(done):
                    saved = list(done.get("outputs") or [])
                    try:
                        for f in extra:
                            dst = os.path.join(out, os.path.basename(f))
                            shutil.copy2(f, dst)
                            saved.append(dst)
                    except OSError as e:
                        log(f"Could not copy {e}", "warn")
                    log(f"Saved: {out}  ({dict(PRESETS)[v_preset.get()]}{', in place' if v_inplace.get() else ''})", "ok")
                    for f in saved:
                        log("  ✔ " + os.path.basename(f), "ok")
                    state["saved_run"] = state["runs"]
                    set_status(f"Saved  ·  {', '.join(x.upper() for x in fm)}  ·  {out}", "ok")
                    messagebox.showinfo("Saved", f"Saved {len(saved)} file{'s' if len(saved) != 1 else ''} to:\n\n{out}", parent=root)
                launch(build_cmd(b, args), "Save", ok)
                return
            try:
                os.makedirs(out, exist_ok=True)
                saved = []
                for f in files:
                    dst = os.path.join(out, os.path.basename(f))
                    shutil.copy2(f, dst)
                    saved.append(dst)
            except OSError as e:
                messagebox.showerror("Save failed", f"Could not save to the folder.\n\n{e}", parent=win)
                return
            v_out.set(out)
            save_settings()
            win.destroy()
            log(f"Saved: {out}", "ok")
            for f in saved:
                log("  ✔ " + os.path.basename(f), "ok")
            fm_txt = ", ".join(n for k, n, _, var in fmts if var.get() and k in outs)
            state["saved_run"] = state["runs"]
            set_status(f"Saved  ·  {fm_txt}  ·  {out}", "ok")
            messagebox.showinfo("Saved", f"Saved {len(saved)} file{'s' if len(saved) != 1 else ''} ({fm_txt}) to:\n\n{out}", parent=root)
        b_ok = button(bar, "export  Save", do_save, "primary")
        b_ok.pack(side="right", padx=(px(6), px(14)), pady=px(10))
        button(bar, "Cancel", win.destroy, "normal").pack(side="right", pady=px(10))
        for var in [v_dst, v_extra] + [f[3] for f in fmts]:
            tr = var.trace_add("write", upd)
            win.bind("<Destroy>", lambda e, var=var, tr=tr: e.widget is win and var.trace_remove("write", tr), add="+")
        win.bind("<Escape>", lambda e: win.destroy())
        win.bind("<Return>", lambda e: do_save())
        upd()

    def load_input_view(*_):
        """show the chosen model in the viewport before rigging"""
        path = v_input.get().strip()
        if vw is None or not os.path.isfile(path) or path == state["shown_input"]:
            return
        b = v_blender.get().strip()
        if not b or not os.path.isfile(b):
            return
        state["shown_input"] = path
        state["view_tok"] += 1
        tok = state["view_tok"]
        out = os.path.join(WORK, f"input_{tok}.npz")
        vp_message("Loading model…")
        vp_cap.configure(text=os.path.basename(path))

        def work():
            ok_, done, err = run_job(build_cmd(b, ["--input", os.path.abspath(path), "--view-only", "--view", out]),
                                     lambda line: None)
            q.put(("view", (tok, ok_, out, err, path)))
        threading.Thread(target=work, daemon=True).start()

    def on_input_change(*_):
        if state.get("in_job"):
            root.after_cancel(state["in_job"])
        state["in_job"] = root.after(400, load_input_view)
    v_input.trace_add("write", on_input_change)
    v_input.trace_add("write", lambda *_: upd_result_btns())
    if vw is not None:
        vw.on_edit = on_joint_edit
        vw.on_paint = on_paint
        v_orient.trace_add("write", lambda *_: upd_turn_btns())

    def on_drop(e):
        files = [f for f in root.tk.splitlist(e.data) if f.lower().endswith(MODEL_EXTS)]
        if not files:
            set_status("Unsupported file (FBX, OBJ, GLB, GLTF, STL, PLY, DAE, BLEND)", "warn")
            return e.action
        f = files[0]
        v_input.set(f)
        if not v_out.get():
            v_out.set(os.path.join(os.path.dirname(f), "rigged"))
        log(f"Dropped model: {f}")
        set_status("Model loaded  →  press 'Detect Joints' (F4)", "idle")
        return e.action

    def popup(title, w, h):
        win = tk.Toplevel(root)
        win.title(title)
        win.configure(bg=C["bg"])
        win.geometry(f"{px(w)}x{px(h)}+{root.winfo_rootx() + px(60)}+{root.winfo_rooty() + px(60)}")
        win.after(10, lambda: dark_titlebar(win))
        return win

    def open_preview_image():
        r = state["result"]
        p = r and r.get("preview")
        if not p or not os.path.isfile(p):
            return
        win = popup("Preview Image  ·  " + os.path.basename(p), 1200, 680)
        hd = tk.Frame(win, bg=C["panel2"])
        hd.pack(fill="x")
        tk.Label(hd, text="Left: rest pose + bones     Right: test pose (colour = weights per bone)", bg=C["panel2"],
                 fg=C["text"], font=F, padx=px(12), pady=px(6)).pack(side="left")
        cv = tk.Canvas(win, bg="#1c1c1c", highlightthickness=0)
        cv.pack(fill="both", expand=True)
        src = tk.PhotoImage(file=p)
        cache = {}

        def draw(e=None):
            cv.delete("all")
            w, h = cv.winfo_width(), cv.winfo_height()
            f = max(1, -(-src.width() // max(1, w - 16)), -(-src.height() // max(1, h - 16)))
            if f not in cache:
                cache[f] = src.subsample(f, f) if f > 1 else src
            cv.create_image(w // 2, h // 2, image=cache[f])
        cv.bind("<Configure>", draw)
        win.bind("<Escape>", lambda e: win.destroy())

    def close_anim_window():
        w = state.get("anim_win")
        if w is not None:
            try:
                w.destroy()
            except tk.TclError:
                pass
        state["anim_win"] = None

    def open_anim_window():
        m = state["model"]
        if vw is None or m is None or "anim" not in m:
            return
        if state.get("anim_win") is not None:
            try:
                state["anim_win"].lift()
                return
            except tk.TclError:
                pass
        r = state["result"] or {}
        win = popup("Test Animation  ·  " + os.path.basename(r.get("input", "")), 1180, 760)
        state["anim_win"] = win
        holder = tk.Frame(win, bg="#1c1c1c")
        av = autorig_view.Viewport(holder)
        tools = view_toolbar(tk.Frame(win, bg=C["bar"]), av, autorig_view.Views(holder, av), anim=lambda v: set_follow(v))
        tools.pack(fill="x", padx=px(4))
        holder.pack(fill="both", expand=True, padx=px(4))
        ctl = tk.Frame(win, bg="#1a1a1a", padx=px(8), pady=px(5))  # the playback bar, as in the other programs
        ctl.pack(side="bottom", fill="x", padx=px(4), pady=(0, px(4)), before=tools)
        # clip list on the left
        side = tk.Frame(win, bg=C["panel2"], width=px(150))
        side.pack(side="left", fill="y", padx=(px(4), 0), pady=(0, px(4)), before=holder)
        tk.Label(side, text="Animations", bg=C["panel2"], fg=C["dim"], font=FS).pack(anchor="w", padx=px(8), pady=(px(8), px(4)))
        has_clips = "anims" in m and "clip_len" in m
        names = [str(x) for x in m["clip_names"]] if has_clips else ["Bend Test"]
        offs = np.r_[0, np.cumsum(m["clip_len"])] if has_clips else None
        cbtn = []
        cur = {"i": 0}
        icons = {kind: tk.PhotoImage(data=autorig_view.transport_icon(kind, px(20)))
                 for kind in ("first", "back", "reverse", "play", "pause", "next", "last")}

        def small(kind, cmd, tip):
            b = Chip(ctl, image=icons[kind], bg=C["btn"], padx=px(10), pady=px(3))
            b.pack(side="left", padx=(0, px(8)))
            b.bind("<Button-1>", lambda e: cmd())
            b.bind("<Enter>", lambda e: b.configure(bg=C["btn_h"]), add="+")
            b.bind("<Leave>", lambda e: b.configure(bg=C["btn"]), add="+")
            tooltip(b, tip)
            return b
        small("first", lambda: av.seek(0), "First frame (Home)")
        small("back", lambda: av.seek(av.frame - 1), "One frame back (Left)")
        b_rev = small("reverse", lambda: av.toggle_play(-1), "Play backwards / pause")
        b_play = small("play", lambda: av.toggle_play(1), "Play / pause (Space)")
        small("next", lambda: av.seek(av.frame + 1), "One frame on (Right)")
        small("last", lambda: av.seek(av.n_frames - 1), "Last frame (End)")
        keep = tk.Frame(ctl, bg="#1a1a1a")  # In / Out / All
        keep.pack(side="left")
        v_loop = tk.BooleanVar(value=av.repeat)
        v_loop.trace_add("write", lambda *_: setattr(av, "repeat", v_loop.get()))
        lb_loop = tk.Label(ctl, text="Loop", bg="#1a1a1a", fg=C["text"], font=F, padx=0)
        lb_loop.pack(side="right", padx=(px(8), px(2)))
        lb_loop.bind("<Button-1>", lambda e: v_loop.set(not v_loop.get()))
        b_loop = checkbox(ctl, v_loop, "#1a1a1a")
        b_loop.pack(side="right")
        for w in (lb_loop, b_loop):
            tooltip(w, "Start again at the end. Off: stop there.")
        right = tk.Frame(ctl, bg="#1a1a1a")
        right.pack(side="right")
        lab = tk.Label(right, text="", bg="#1a1a1a", fg=C["text"], font=F, anchor="e", width=22)
        lab.pack(side="left", padx=(0, px(8)))
        sc = autorig_view.SeekBar(ctl, px(100) / 100, "#1a1a1a", lambda f: (av.stop(), av.set_frame(f)))
        sc.pack(side="left", fill="x", expand=True, padx=(0, px(8)))

        def set_follow(v):
            av.follow = v
            if not v:
                av.fit_path()
            else:
                av.frame_all()
                p_ = av.hip_path()
                if p_ is not None:
                    d = p_[av.frame] - p_[0]
                    av.target = av.target + np.array([d[0], d[1], 0.0], np.float32)
                av.request()
        # playback speed
        speeds = {"0.1x": 0.1, "0.25x": 0.25, "0.5x": 0.5, "1x": 1.0, "2x": 2.0}
        cb_speed = ttk.Combobox(right, values=list(speeds), state="readonly", width=6, font=F)
        cb_speed.set(next((k for k, v in speeds.items() if f"{v:g}" == str(st.get("anim_speed", "1"))), "1x"))
        tooltip(cb_speed, "Playback speed")

        def set_speed(*_):
            av.speed = speeds[cb_speed.get()]
            st["anim_speed"] = f"{av.speed:g}"
            av.focus_set()
        cb_speed.bind("<<ComboboxSelected>>", set_speed)
        cb_speed.pack(side="left", padx=(0, px(8)))
        set_speed()

        # loop range: [ = start here, ] = end here
        def set_loop(which):
            n_ = av.n_frames
            a, b = av.loop or (0, n_ - 1)
            if which == "in":
                a = av.frame
            elif which == "out":
                b = av.frame
            av.loop = None if which == "clear" or (a <= 0 and b >= n_ - 1) else (min(a, b), max(a, b))
            changed(av)
        for txt, key, tip in (("[ In", "in", "Loop starts at this frame  ( [ )"), ("Out ]", "out", "Loop ends at this frame  ( ] )"),
                              ("⟲ All", "clear", "Play the whole clip again")):
            lb_ = Chip(keep, text=txt, font=F, padx=px(9), pady=px(3), cursor="hand2", bg=C["btn"], fg=C["text"])
            lb_.pack(side="left", padx=(0, px(8)))
            lb_.bind("<Button-1>", lambda e, k=key: set_loop(k))
            tooltip(lb_, tip)
        win.bind("<bracketleft>", lambda e: set_loop("in"))
        win.bind("<bracketright>", lambda e: set_loop("out"))

        def changed(v):
            tools.refresh()
            sc.show(v.frame, 0, v.n_frames - 1)
            text = (f"⟲{v.loop[0] + 1}-{v.loop[1] + 1}      " if v.loop else "") + f"{v.frame + 1} / {v.n_frames}    {v.frame / 30:5.2f} s"
            lab.configure(text=text, width=max(22, len(text) + 2))
            b_play.configure(image=icons["pause" if v.playing and v.direction > 0 else "play"])
            b_rev.configure(image=icons["pause" if v.playing and v.direction < 0 else "reverse"])
        av.on_change = changed

        def pick(i):
            cur["i"] = i
            am = dict(m)
            if has_clips:
                am["anim"] = m["anims"][offs[i]:offs[i + 1]]
            playing = av.playing or av.model is None
            av.set_model(am, keep_camera=av.model is not None)
            set_follow(av.follow)  # new clip: frame its path (or the character)
            av.loop = None
            for j, b in enumerate(cbtn):
                on = j == i
                b.configure(bg=C["accent"] if on else C["btn"], fg="#ffffff" if on else C["text"])
            win.title("Test Animation  ·  " + names[i] + "  ·  " + os.path.basename(r.get("input", "")))
            changed(av)
            if playing:
                av.play()
        for i, nm in enumerate(names):
            b = tk.Label(side, text=nm, font=F, anchor="w", padx=px(10), pady=px(4), cursor="hand2",
                         bg=C["btn"], fg=C["text"])
            b.pack(fill="x", padx=px(6), pady=1)
            b.bind("<Button-1>", lambda e, i=i: pick(i))
            cbtn.append(b)
        tk.Label(side, text="↑ / ↓ switch", bg=C["panel2"], fg=C["dim"], font=FS).pack(anchor="w", padx=px(8), pady=px(8))
        b_load = button(side, "＋ Load Animation…", lambda: load_animation(), "small")
        b_load.pack(fill="x", padx=px(6), pady=(px(4), px(8)), side="bottom")
        tooltip(b_load, "Copies an animation file (Mixamo FBX, BVH, Unreal mannequin, GLB) onto this rig. "
                        "It is added to the list and to the exported files.")
        win.bind("<Up>", lambda e: pick((cur["i"] - 1) % len(names)))
        win.bind("<Down>", lambda e: pick((cur["i"] + 1) % len(names)))
        av.anim_at_zero = True
        av.show_bones = True
        pick(min(state.pop("anim_pick", 0), len(names) - 1))
        win.after(300, av.play)
        win.bind("<space>", lambda e: av.toggle_play(av.direction))
        win.bind("<Left>", lambda e: av.seek(av.frame - 1))
        win.bind("<Right>", lambda e: av.seek(av.frame + 1))
        win.bind("<Home>", lambda e: av.seek(0))
        win.bind("<End>", lambda e: av.seek(av.n_frames - 1))

        def close():
            av.stop()
            state["anim_win"] = None
            win.destroy()
        win.protocol("WM_DELETE_WINDOW", close)
        win.bind("<Escape>", lambda e: close())

    def load_animation():
        r = state["result"]
        m = state["model"]
        if not r or m is None or state["busy"]:
            return
        outs = {os.path.splitext(f)[1].lower().lstrip("."): f for f in (r.get("outputs") or []) if os.path.isfile(f)}
        if "blend" not in outs:
            messagebox.showwarning("Load Animation", "The rig file (.blend) of this result was not found. Rig again.")
            return
        path = filedialog.askopenfilename(title="Animation to copy onto the rig", parent=state.get("anim_win") or root,
                                          filetypes=[("Animations", "*.fbx *.bvh *.glb *.gltf *.dae"), ("All files", "*.*")])
        if not path:
            return
        b = check_blender()
        if not b:
            return
        state["runs"] += 1
        npz = os.path.join(WORK, f"anim_{state['runs']}.npz")
        blend = outs["blend"]
        base = re.sub(r"_rigged$", "", os.path.splitext(os.path.basename(blend))[0])
        args = ["--rigged", blend, "--retarget", os.path.abspath(path), "--view", npz,
                "--formats", ",".join(k for k in ("fbx", "glb", "blend") if k in outs),
                "--outdir", os.path.dirname(blend), "--name", base]

        def ok(done):
            try:
                d = np.load(npz)
                A = d["anim"]
                nm = str(d["name"])
            except Exception as e:
                log(f"Animation data could not be read: {e}", "err")
                return
            if "anims" not in m or "clip_len" not in m:
                m["anims"], m["clip_len"] = m["anim"], np.array([len(m["anim"])])
                m["clip_keys"], m["clip_names"] = np.array(["test"]), np.array(["Bend Test"])
            m["anims"] = np.concatenate([m["anims"], A])
            m["clip_len"] = np.r_[m["clip_len"], len(A)]
            m["clip_keys"] = np.r_[m["clip_keys"], ["ext_" + nm]]
            m["clip_names"] = np.r_[m["clip_names"], [nm.replace("_", " ")]]
            log(f"Animation added: {nm} ({len(A)} frames). It is also in the exported files now.", "ok")
            set_status(f"Animation '{nm}' added  ·  'Save Result' saves it with the rig", "ok")
            state["anim_pick"] = len(m["clip_len"]) - 1
            close_anim_window()
            open_anim_window()
        launch(build_cmd(b, args), "Load animation", ok)

    def choose_clips():
        win = tk.Toplevel(root)
        win.title("Test Animations")
        win.configure(bg=C["panel2"])
        win.resizable(False, False)
        win.transient(root)
        win.after(10, lambda: dark_titlebar(win))
        tk.Label(win, text="Test animations to export", bg=C["panel2"], fg=C["bright"], font=FB).pack(
            anchor="w", padx=px(16), pady=(px(12), px(2)))
        tk.Label(win, text="Applied when you rig. All of them can be played in the Test Animation window.",
                 bg=C["panel2"], fg=C["dim"], font=FS).pack(anchor="w", padx=px(16), pady=(0, px(8)))
        grid = tk.Frame(win, bg=C["panel2"])
        grid.pack(padx=px(16), fill="x")
        for i, (k, nm) in enumerate(CLIP_LIST):
            cell = tk.Frame(grid, bg=C["panel2"])
            cell.grid(row=i // 2, column=i % 2, sticky="w", padx=(0, px(24)), pady=px(3))
            checkbox(cell, v_clips[k], C["panel2"]).pack(side="left")
            lb = tk.Label(cell, text=nm, bg=C["panel2"], fg=C["text"], font=F, cursor="hand2")
            lb.pack(side="left", padx=(px(6), 0))
            lb.bind("<Button-1>", lambda e, k=k: v_clips[k].set(not v_clips[k].get()))
        ft = tk.Frame(win, bg=C["panel2"])
        ft.pack(fill="x", padx=px(16), pady=px(12))

        def all_(v):
            for var in v_clips.values():
                var.set(v)
        button(ft, "All", lambda: all_(True), "small").pack(side="left")
        button(ft, "None", lambda: all_(False), "small").pack(side="left", padx=px(4))

        def done():
            if chosen_clips():
                v_anim.set(True)
            save_settings()
            win.destroy()
        button(ft, "OK", done, "primary").pack(side="right")
        win.protocol("WM_DELETE_WINDOW", done)
        win.update_idletasks()
        win.geometry(f"+{root.winfo_rootx() + px(200)}+{root.winfo_rooty() + px(160)}")
        win.grab_set()

    def make_sample():
        if state["busy"]:
            return
        b = check_blender()
        if not b:
            return
        win = tk.Toplevel(root)
        win.withdraw()
        win.title("Create Sample Character")
        win.configure(bg=C["panel2"])
        win.resizable(False, False)
        win.transient(root)
        v_style = tk.StringVar(value="human")
        v_pose = tk.StringVar(value="T")
        hd = tk.Frame(win, bg=C["bg"])
        hd.pack(fill="x")
        tk.Label(hd, text="Create Sample Character", bg=C["bg"], fg=C["bright"], font=FT, padx=px(16),
                 pady=px(10)).pack(side="left")
        body = tk.Frame(win, bg=C["bg"])
        body.pack(fill="x", padx=0, pady=(1, 0))
        for label, var, opts in (("Body", v_style, [("human", "Realistic"), ("chibi", "Chibi (2 heads tall)")]),
                                 ("Pose", v_pose, [("T", "T-pose"), ("A", "A-pose")])):
            r = tk.Frame(body, bg=C["panel"])
            r.pack(fill="x", pady=(0, 1))
            r.columnconfigure(0, minsize=px(110))
            r.rowconfigure(0, minsize=px(38))
            tk.Label(r, text=label, bg=C["panel"], fg=C["text"], font=F).grid(row=0, column=0, sticky="w",
                                                                              padx=(px(18), px(8)))
            tk.Frame(r, bg=C["bg"], width=1).grid(row=0, column=1, sticky="ns")
            segmented(r, var, opts).grid(row=0, column=2, sticky="w", padx=(px(12), px(18)))
        ft = tk.Frame(win, bg=C["panel2"])
        ft.pack(fill="x")

        def go():
            path = filedialog.asksaveasfilename(parent=win, title="Save the sample as", defaultextension=".glb",
                                                initialfile=f"sample_{v_style.get()}_{v_pose.get()}pose.glb",
                                                filetypes=[("GLB", "*.glb"), ("FBX", "*.fbx"), ("OBJ", "*.obj")])
            if not path:
                return
            win.destroy()
            args = ["--make-sample", os.path.abspath(path), "--sample-style", v_style.get()]
            if v_pose.get() == "A":
                args.append("--apose")

            def ok(done):
                v_input.set(path)
                if not v_out.get():
                    v_out.set(os.path.join(os.path.dirname(path), "rigged"))
                set_status("Sample created  →  try 'Auto Rig'", "ok")
                log(f"Sample saved: {path}", "ok")
            launch(build_cmd(b, args), "Create sample", ok)
        button(ft, "Cancel", win.destroy, "normal").pack(side="right", padx=(px(6), px(14)), pady=px(12))
        button(ft, "Create", go, "primary").pack(side="right", pady=px(12))
        win.bind("<Return>", lambda e: go())
        win.bind("<Escape>", lambda e: win.destroy())
        win.update_idletasks()
        x = root.winfo_rootx() + (root.winfo_width() - win.winfo_reqwidth()) // 2
        y = root.winfo_rooty() + (root.winfo_height() - win.winfo_reqheight()) // 3
        win.geometry(f"+{max(0, x)}+{max(0, y)}")
        win.deiconify()
        dark_titlebar(win)
        win.grab_set()

    def open_out():
        p = v_out.get().strip()
        if p and os.path.isdir(p):
            if os.name == "nt":
                os.startfile(p)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", p])
            else:
                subprocess.Popen(["xdg-open", p])
        else:
            set_status("The output folder does not exist yet", "warn")

    def stop():
        for p in procs:
            try:
                p.kill()
            except Exception:
                pass
        if state["busy"]:
            log("Stopped by the user.", "warn")

    def poll():
        try:
            while True:
                kind, val = q.get_nowait()
                if kind == "view":
                    tok, ok_, path, err, src = val
                    if tok != state["view_tok"]:
                        continue
                    m = None
                    if ok_ and vw is not None:
                        try:
                            m = autorig_view.load_view(path)
                        except Exception as e:
                            err = str(e)
                    if m is not None:
                        state["base"] = m
                        state["turn"] = None
                        show_base("Loaded model  ·  " + os.path.basename(src))
                        state["result"] = None
                        state["joints"] = None
                        state["score"] = None
                        show_score(None)
                        close_anim_window()
                        upd_result_btns()
                        log(f"Shown in the viewport: {os.path.basename(src)}")
                        add_recent(src)
                        set_status("Model loaded  →  press 'Detect Joints' (F4)", "idle")
                    else:
                        vp_message("Could not show the model")
                        state["shown_input"] = None
                        log(f"Viewport display failed: {err}", "warn")
                    continue
                if kind == "line":
                    if val.startswith("@@STAGE"):
                        parts = val.split()
                        n, tot = (int(x) for x in parts[1].split("/"))
                        name = STAGE_KO.get(parts[2], parts[2])
                        set_progress(n / tot)
                        set_status(f"[{parts[1]}]  {name}…", "busy")
                        log(name, "stage")
                    elif val.startswith("@@ERROR"):
                        log(val[8:], "err")
                    elif val.startswith("[AutoRig"):
                        log(val, "raw", "LogEngine")
                    elif val.startswith("Traceback") or val.startswith("  File"):
                        log(val, "err", "LogEngine")
                else:
                    ok, done, err, on_ok = val
                    set_busy(False)
                    el_lbl.configure(text=f"{time.time() - state.get('t0', time.time()):.0f} s")
                    if ok:
                        set_progress(1.0)
                        on_ok(done)
                    else:
                        set_progress(1.0, C["err"])
                        set_status("Failed", "err")
                        log(f"Failed: {err}", "err")
                        messagebox.showerror("Failed", f"Processing failed.\n\n{err}")
        except queue.Empty:
            pass
        if state["busy"] and state.get("t0"):
            t = int(time.time() - state["t0"])
            el_lbl.configure(text=f"{t} s  ·  Esc to stop")
        root.after(100, poll)

    def on_close():
        if state["busy"]:
            if not messagebox.askyesno("Rigsmith AutoRig", "A job is still running.\nStop it and quit?", default="no", icon="warning"):
                return
        elif state["result"] and state["saved_run"] != state["runs"]:
            if not messagebox.askyesno("Rigsmith AutoRig", "The rig result has not been saved to the output folder.\nQuit without saving it?",
                                       default="no", icon="warning"):
                return
        save_settings()
        if state["busy"]:
            stop()
        root.destroy()
        work_lock.close()
        shutil.rmtree(WORK, ignore_errors=True)

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.bind("<F5>", lambda e: start_rig())
    root.bind("<F4>", lambda e: detect_joints())
    root.bind("<Control-s>", lambda e: save_result())
    root.bind("<Control-n>", lambda e: new_project())
    root.bind("<Escape>", lambda e: stop() if state["busy"] else None, add="+")

    def joint_history(redo):
        # only while editing joints: undo / redo joint moves (never touches the rig result)
        if vw is not None and vw.edit and (vw.redo() if redo else vw.undo()):
            set_status(("Redo" if redo else "Undo") + " joint move", "idle")
        elif vw is not None and vw.paint and (vw.paint_redo() if redo else vw.paint_undo()):
            set_status(("Redo" if redo else "Undo") + " paint stroke", "idle")
        return "break"

    def history_key(e):
        # by the key, not the letter it types: with Caps Lock on, Ctrl+Z types a capital Z too
        key = {90: "z", 89: "y"}.get(e.keycode) if os.name == "nt" else e.keysym.lower()
        if key == "z":
            return joint_history(bool(e.state & 0x0001))  # with Shift: redo
        if key == "y":
            return joint_history(True)
    root.bind("<Control-KeyPress>", history_key)

    def gizmo_key(mode, e):
        # W / E switch the joint gizmo while editing (not while typing in a text field)
        if vw is not None and vw.edit and not isinstance(e.widget, (tk.Entry, ttk.Entry, tk.Text, ttk.Combobox)):
            vw.set_gizmo(mode)
    root.bind("<KeyPress-w>", lambda e: gizmo_key("move", e))
    root.bind("<KeyPress-e>", lambda e: gizmo_key("rotate", e))
    if DND_FILES:
        for w_ in (root, vp_holder) + ((vw,) if vw is not None else ()):
            try:
                w_.drop_target_register(DND_FILES)
                w_.dnd_bind("<<Drop>>", on_drop)
            except Exception:
                pass
    set_busy(False)
    set_progress(0)
    dark_titlebar(root)
    poll()
    if not v_blender.get():
        log("The rigging engine was not found. Set its path under 'Engine'.", "warn")
    else:
        log("Engine ready.")
    log("Ready. Choose a model or drop one on the window, press 'Detect Joints' (F4), fix the joints, then 'Auto Rig' (F5).")
    if model and os.path.isfile(model):  # opened with a model: the same as dropping it on the window
        v_input.set(os.path.abspath(model))
        if not v_out.get():
            v_out.set(os.path.join(os.path.dirname(os.path.abspath(model)), "rigged"))
        log(f"Opened model: {model}")
    root.after(300, load_input_view)
    if studio_link.active():
        open_from_studio()
    if autorun:  # start rigging right away with the last settings
        root.after(600, lambda: start_rig(direct=True))
    root.mainloop()


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args != ["--autorun"]:
        sys.exit(cli(args))
    gui(autorun="--autorun" in args)
