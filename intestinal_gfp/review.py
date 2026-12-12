"""Per-image review: set the region of interest and find the puncta by hand.

The analysis worker unmixes an image, then this window shows the GFP image (right)
and the smoothed autofluorescence image (left).  The user

  1. sets the region of interest (the intestine outline) in one of two ways:
       - draws it freehand on the GFP image (Draw, then Add / Erase to refine), or
       - thresholds the autofluorescence image with a slider (the automatic method);
  2. finds the puncta in one of two ways:
       - Thresholds: lower and upper intensity limits, as in MetaMorph's inclusive
         threshold (the upper limit is off unless moved), or
       - Classifier: paint a few strokes on puncta and on background, press Train,
         and a random-forest pixel classifier (the Trainable Weka Segmentation /
         ilastik method) labels the rest; a probability cutoff sets how sure it must
         be.  The classifier carries over to the next images, where more strokes can
         be added and it can be retrained, or applied to all remaining images.

If background subtraction is switched on, the GFP shown and segmented here is the
background-subtracted image.  The window returns its decision to the worker, which
measures the image exactly as the automatic analysis would.
"""

from __future__ import annotations

import os

import numpy as np
from scipy import ndimage as ndi

from .core import intestine_mask_at, roi_robust_stats, remove_small

ROI_COLOUR = "#ffd400"        # yellow, dotted: reads on grayscale
PUNCTA_COLOUR = "#ff3fd2"     # magenta
STROKE_COLOUR = "#00e5ff"     # cyan: the lasso while drawing
PAINT_PUNCTA = (0.22, 1.0, 0.08, 0.85)    # green strokes
PAINT_BG = (0.24, 0.55, 1.0, 0.85)        # blue strokes


def mask_from_path(verts, shape) -> np.ndarray:
    """Pixels whose centres fall inside a closed freehand path."""
    from matplotlib.path import Path
    v = np.asarray(verts, float)
    h, w = shape
    m = np.zeros(shape, bool)
    if v.ndim != 2 or v.shape[0] < 3:
        return m
    x0, y0 = max(int(np.floor(v[:, 0].min())), 0), max(int(np.floor(v[:, 1].min())), 0)
    x1, y1 = min(int(np.ceil(v[:, 0].max())) + 1, w), min(int(np.ceil(v[:, 1].max())) + 1, h)
    if x1 <= x0 or y1 <= y0:
        return m
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = Path(v).contains_points(np.column_stack([xx.ravel(), yy.ravel()]))
    m[y0:y1, x0:x1] = inside.reshape(y1 - y0, x1 - x0)
    return m


def stamp_line(labels: np.ndarray, p0, p1, radius: int, value: int):
    """Paint a stroke of the given radius from p0 to p1 (x, y) into ``labels``."""
    h, w = labels.shape
    (x0, y0), (x1, y1) = p0, p1
    n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    r = max(int(radius), 0)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (xx ** 2 + yy ** 2) <= r * r + r       # round-ish brush
    for t in np.linspace(0.0, 1.0, n):
        cx, cy = int(round(x0 + t * (x1 - x0))), int(round(y0 + t * (y1 - y0)))
        ya, yb, xa, xb = cy - r, cy + r + 1, cx - r, cx + r + 1
        sy0, sx0 = max(-ya, 0), max(-xa, 0)
        sy1, sx1 = disk.shape[0] - max(yb - h, 0), disk.shape[1] - max(xb - w, 0)
        if sy1 <= sy0 or sx1 <= sx0:
            continue
        sub = labels[max(ya, 0):min(yb, h), max(xa, 0):min(xb, w)]
        sub[disk[sy0:sy1, sx0:sx1]] = value


class ThresholdReview:
    def __init__(self, parent, prep: dict, params, index: int, total: int, done,
                 start_mode: str = "threshold", session: "dict | None" = None,
                 start_method: str = "threshold"):
        import tkinter as tk
        from tkinter import ttk
        from matplotlib.figure import Figure
        from matplotlib.widgets import LassoSelector
        from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                                       NavigationToolbar2Tk)
        self.tk, self.ttk = tk, ttk
        self.prep, self.params, self.done = prep, params, done
        self.session = session if session is not None else {}
        self.finished = False
        self.name = os.path.basename(prep["path"])
        acq = prep["acq"]
        self.px_nm = acq.pixel_size_nm
        self.px_um2 = (acq.pixel_size_nm / 1000.0) ** 2
        self.sm_af = prep["roi_smoothed"]
        self.bg_sub = bool(getattr(params, "background_radius_um", 0) or 0)
        self.gfp = prep.get("gfp_seg", prep["gfp"])
        sp = params.puncta_smooth_px
        self.sm_gfp = ndi.gaussian_filter(self.gfp, sp) if sp else self.gfp
        self.min_px = max(int(params.puncta_min_area_um2 / self.px_um2), 1)
        self.roi_auto_thr = prep["roi_threshold_auto"]
        self.drawn = np.zeros(self.gfp.shape, bool)
        self.strokes = np.zeros(self.gfp.shape, np.uint8)    # 0 / 1 background / 2 puncta
        self.strokes_added = np.zeros(self.gfp.shape, bool)   # already given to the classifier
        self.puncta_linked = True       # lower threshold follows the automatic value
        self.g_max = float(self.sm_gfp.max())
        self.upper_on = False           # no upper limit until the upper slider is moved
        self._prob, self._prob_key = None, None
        self._painting, self._last_xy = False, None
        self._job = None
        self._artists = []

        win = self.win = tk.Toplevel(parent)
        win.title(f"Region and puncta - image {index + 1} of {total}: {self.name}")
        win.transient(parent)
        win.protocol("WM_DELETE_WINDOW", self._ask_stop)

        head = ttk.Frame(win, padding=(10, 8, 10, 0))
        head.pack(fill="x")
        ttk.Label(head, text=f"Image {index + 1} of {total}:  {self.name}",
                  font=("", 12, "bold")).pack(side="left")
        ttk.Label(head, text="   1. region   2. puncta   3. Accept",
                  foreground="#555").pack(side="left")

        # ---------------- region controls ---------------- #
        reg = ttk.Frame(win, padding=(10, 6, 10, 0))
        reg.pack(fill="x")
        ttk.Label(reg, text="1. Region:", font=("", 11, "bold")).pack(side="left")
        self.mode = tk.StringVar(value=start_mode)
        ttk.Radiobutton(reg, text="Draw on GFP", variable=self.mode,
                        value="drawn", command=self._mode_changed).pack(side="left", padx=6)
        ttk.Radiobutton(reg, text="Threshold autofluorescence", variable=self.mode,
                        value="threshold", command=self._mode_changed).pack(side="left")
        ttk.Separator(reg, orient="vertical").pack(side="left", fill="y", padx=10)
        ttk.Label(reg, text="Pen:").pack(side="left")
        self.tool = tk.StringVar(value="draw" if start_mode == "drawn" else "off")
        for val, lab in (("draw", "Draw"), ("add", "Add"), ("erase", "Erase"),
                         ("off", "Off")):
            ttk.Radiobutton(reg, text=lab, variable=self.tool, value=val,
                            command=self._tool_changed).pack(side="left", padx=3)
        ttk.Button(reg, text="Clear drawing", command=self._clear).pack(side="left", padx=8)
        self.pen_note = ttk.Label(win, text="", foreground="#555", padding=(10, 2, 10, 0))
        self.pen_note.pack(fill="x")

        # ---------------- figure ---------------- #
        self.fig = Figure(figsize=(9.5, 4.4), dpi=100)
        self.ax1 = self.fig.add_subplot(121)
        self.ax2 = self.fig.add_subplot(122, sharex=self.ax1, sharey=self.ax1)
        for ax in (self.ax1, self.ax2):
            ax.set_xticks([])
            ax.set_yticks([])
        lo, hi = np.percentile(self.sm_af, [1, 99.5])
        self.ax1.imshow(self.sm_af, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        self.ax1.set_title("Autofluorescence (smoothed)", fontsize=10)
        self.g_lo = float(np.percentile(self.gfp, 1))
        self.g_pcts = np.percentile(self.gfp, [90, 95, 98, 99, 99.5, 99.8, 99.95, 100])
        self.gfp_im = self.ax2.imshow(self.gfp, cmap="gray", vmin=self.g_lo,
                                      vmax=float(self.g_pcts[5]), interpolation="nearest")
        self.stroke_im = self.ax2.imshow(np.zeros(self.gfp.shape + (4,), np.float32),
                                         interpolation="nearest")
        self.showprob_var = tk.BooleanVar(value=False)
        self._gfp_title()
        self.fig.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.fig, master=win)
        tb = ttk.Frame(win)
        tb.pack(fill="x", padx=10)
        # display controls first, so the toolbar cannot squeeze them out
        ttk.Label(tb, text="dimmer").pack(side="right", padx=2)
        self.bright = tk.DoubleVar(value=5.0)
        ttk.Scale(tb, from_=0, to=7, variable=self.bright, orient="horizontal", length=120,
                  command=lambda v: self._brightness()).pack(side="right")
        ttk.Label(tb, text="GFP display: brighter").pack(side="right", padx=(12, 2))
        self.fill_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(tb, text="Highlight puncta", variable=self.fill_var,
                        command=self._schedule).pack(side="right", padx=(12, 0))
        self.showprob_cb = ttk.Checkbutton(tb, text="Show probability",
                                           variable=self.showprob_var,
                                           command=self._show_prob_changed)
        self.showprob_cb.pack(side="right", padx=(12, 0))
        self.toolbar = NavigationToolbar2Tk(self.canvas, tb, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side="left")
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10)
        self.lasso = LassoSelector(self.ax2, onselect=self._on_lasso,
                                   props=dict(color=STROKE_COLOUR, linewidth=1.5))
        self.canvas.mpl_connect("button_press_event", self._paint_press)
        self.canvas.mpl_connect("motion_notify_event", self._paint_move)
        self.canvas.mpl_connect("button_release_event", self._paint_release)

        cw = self.canvas.get_tk_widget()
        bar = ttk.Frame(win, padding=(10, 8))
        bar.pack(fill="x", side="bottom", before=cw)   # buttons always visible
        ctl = ttk.Frame(win, padding=(10, 6))
        ctl.pack(fill="x", side="bottom", before=cw)
        ctl.columnconfigure(1, weight=1)

        # region threshold slider: range of the smoothed autofluorescence
        a_lo, a_hi = (float(v) for v in np.percentile(self.sm_af, [0.5, 99.9]))
        a_lo, a_hi = min(a_lo, self.roi_auto_thr), max(a_hi, self.roi_auto_thr)
        self.roi_var = tk.DoubleVar(value=self.roi_auto_thr)
        self.roi_txt = tk.StringVar()
        self.roi_widgets = self._row(ctl, 0, "Region threshold", self.roi_var, a_lo, a_hi,
                                     self.roi_txt, self._roi_moved, "Automatic (Otsu)",
                                     self._roi_auto)
        self.roi_info = ttk.Label(ctl, text="", foreground="#333")
        self.roi_info.grid(row=1, column=1, columnspan=3, sticky="w", pady=(0, 4))

        # puncta method
        mrow = ttk.Frame(ctl)
        mrow.grid(row=2, column=0, columnspan=4, sticky="w", pady=(2, 4))
        ttk.Label(mrow, text="2. Puncta:", font=("", 11, "bold")).pack(side="left")
        self.method = tk.StringVar(value=start_method)
        ttk.Radiobutton(mrow, text="Thresholds", variable=self.method, value="threshold",
                        command=self._method_changed).pack(side="left", padx=6)
        ttk.Radiobutton(mrow, text="Classifier (paint and train)", variable=self.method,
                        value="classifier", command=self._method_changed).pack(side="left")

        # thresholds: lower from the image's median GFP; upper up to the brightest pixel
        self.thr_frame = ttk.Frame(ctl)
        self.thr_frame.grid(row=3, column=0, columnspan=4, sticky="ew")
        self.thr_frame.columnconfigure(1, weight=1)
        p_auto = prep["puncta_threshold_auto"]
        roi0 = prep["roi_auto"]
        g_all = self.gfp[roi0] if roi0.any() else self.gfp.ravel()
        p_lo = float(np.median(self.gfp))
        p_hi = float(np.percentile(g_all, 99.95))
        if np.isfinite(p_auto):
            p_lo, p_hi = min(p_lo, p_auto), max(p_hi, p_auto * 1.05)
        self.p_var = tk.DoubleVar(value=p_auto if np.isfinite(p_auto) else p_lo)
        self.p_txt = tk.StringVar()
        self._row(self.thr_frame, 0, "Lower threshold", self.p_var, p_lo, p_hi, self.p_txt,
                  self._p_moved, "Automatic (median + k·SD)", self._p_auto)
        self.u_var = tk.DoubleVar(value=self.g_max)
        self.u_txt = tk.StringVar()
        self._row(self.thr_frame, 1, "Upper threshold", self.u_var, p_lo, self.g_max,
                  self.u_txt, self._u_moved, "No upper limit", self._u_off)

        # classifier: paint, train, cutoff
        self.clf_frame = ttk.Frame(ctl)
        self.clf_frame.grid(row=3, column=0, columnspan=4, sticky="ew")
        self.clf_frame.columnconfigure(1, weight=1)
        crow = ttk.Frame(self.clf_frame)
        crow.grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 2))
        ttk.Label(crow, text="Paint:").pack(side="left")
        for val, lab in (("puncta", "Puncta (green)"), ("bg", "Background (blue)"),
                         ("off", "Off")):
            ttk.Radiobutton(crow, text=lab, variable=self.tool, value=val,
                            command=self._tool_changed).pack(side="left", padx=3)
        ttk.Label(crow, text="  brush").pack(side="left")
        self.brush = tk.IntVar(value=1)
        ttk.Spinbox(crow, from_=0, to=8, width=3, textvariable=self.brush).pack(side="left", padx=3)
        ttk.Button(crow, text="Train", command=self._train).pack(side="left", padx=(10, 3))
        ttk.Button(crow, text="Check", command=self._check).pack(side="left", padx=3)
        ttk.Button(crow, text="Clear strokes", command=self._clear_strokes).pack(side="left", padx=3)
        self.clf_status = ttk.Label(self.clf_frame, text="", foreground="#333")
        self.clf_status.grid(row=2, column=1, columnspan=3, sticky="w")
        c0 = self.session.get("clf")
        self.cut_var = tk.DoubleVar(value=float(self.session.get("cut", c0.cutoff if c0 else 0.5)))
        self.cut_txt = tk.StringVar()
        self._row(self.clf_frame, 1, "Probability cutoff", self.cut_var, 0.05, 0.95,
                  self.cut_txt, self._cut_moved, "Default (0.50)", self._cut_default)
        self.cut_txt.set(f"{self.cut_var.get():.2f}")

        self.p_info = ttk.Label(ctl, text="", foreground="#333", wraplength=950)
        self.p_info.grid(row=4, column=1, columnspan=3, sticky="w")

        ttk.Button(bar, text="Stop run", command=self._ask_stop).pack(side="left")
        ttk.Button(bar, text="Skip this image",
                   command=lambda: self._finish({"action": "skip"})).pack(side="left", padx=6)
        ttk.Button(bar, text="Accept  ⏎", command=self._accept).pack(side="right")
        self.auto_btn = ttk.Button(bar, text="Automatic for all remaining",
                                   command=lambda: self._finish({"action": "auto_rest"}))
        self.auto_btn.pack(side="right", padx=6)
        self.clfrest_btn = ttk.Button(bar, text="Classifier for all remaining",
                                      command=self._classifier_rest)
        self.clfrest_btn.pack(side="right", padx=6)
        win.bind("<Return>", lambda e: self._accept())

        self._mode_changed(redraw=False)
        self._method_changed(redraw=False)
        self._tool_changed()
        self._redraw()
        # fit the screen: the figure shrinks with the window
        sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
        w, h = min(1150, sw - 60), min(940, sh - 90)
        win.geometry(f"{w}x{h}+{max((sw - w) // 2, 0)}+20")
        win.update_idletasks()
        win.grab_set()
        win.focus_force()

    # ---------------- layout helper ---------------- #
    def _row(self, parent, r, label, var, lo, hi, txtvar, moved, auto_label, auto_cmd):
        ttk = self.ttk
        ttk.Label(parent, text=label, width=18).grid(row=r, column=0, sticky="w")
        sc = ttk.Scale(parent, from_=lo, to=hi, variable=var, orient="horizontal",
                       command=lambda v: moved())
        sc.grid(row=r, column=1, sticky="ew", padx=6)
        ent = ttk.Entry(parent, textvariable=txtvar, width=10)
        ent.grid(row=r, column=2, padx=4)
        ent.bind("<Return>", lambda e: self._typed(var, txtvar, moved))
        ent.bind("<FocusOut>", lambda e: self._typed(var, txtvar, moved))
        btn = ttk.Button(parent, text=auto_label, command=auto_cmd)
        btn.grid(row=r, column=3, padx=4)
        txtvar.set(f"{var.get():.4g}")
        return (sc, ent, btn)

    def _typed(self, var, txtvar, moved):
        try:
            var.set(float(txtvar.get()))
        except ValueError:
            pass
        moved()

    def _gfp_title(self):
        t = "GFP (background subtracted)" if self.bg_sub else "GFP"
        if self.showprob_var.get():
            t = "Puncta probability (classifier)"
        self.ax2.set_title(f"{t}: draw / paint here; puncta in magenta", fontsize=10)

    # ---------------- region: mode, pen and drawing ---------------- #
    def _mode_changed(self, redraw=True):
        drawn = self.mode.get() == "drawn"
        for w in self.roi_widgets:
            w.state(["disabled"] if drawn else ["!disabled"])
        if drawn and self.tool.get() == "off" and not self.drawn.any():
            self.tool.set("draw")
            self._tool_changed()
        if redraw:
            self._schedule()

    def _method_changed(self, redraw=True):
        clf = self.method.get() == "classifier"
        if clf:
            self.thr_frame.grid_remove()
            self.clf_frame.grid()
            region_first = self.mode.get() == "drawn" and not self.drawn.any()
            if self.tool.get() == "off" and not region_first:
                self.tool.set("puncta")
                self._tool_changed()
        else:
            self.clf_frame.grid_remove()
            self.thr_frame.grid()
            if self.tool.get() in ("puncta", "bg"):
                self.tool.set("off")
                self._tool_changed()
            if self.showprob_var.get():
                self.showprob_var.set(False)
                self._show_prob_changed(redraw=False)
        self._update_clf_widgets()
        if redraw:
            self._schedule()

    def _tool_changed(self):
        t = self.tool.get()
        self.lasso.set_active(t in ("draw", "add", "erase"))
        if t != "off" and self.toolbar.mode:          # leave zoom/pan so the pen works
            if "zoom" in str(self.toolbar.mode).lower():
                self.toolbar.zoom()
            else:
                self.toolbar.pan()
        notes = {"draw": "drag on the GFP image to outline the region (replaces any drawing)",
                 "add": "drag to add an area to the region",
                 "erase": "drag to cut an area out of the region",
                 "puncta": "paint over a few GFP puncta (green); include dim ones you want "
                           "counted. Zoom in first (pen Off, magnifier) for small puncta.",
                 "bg": "paint over background inside the region (blue), including haze and "
                       "spots you do NOT want counted",
                 "off": "pen off: use the magnifier or hand to zoom and pan"}
        self.pen_note.config(text=notes[t])

    def _on_lasso(self, verts):
        t = self.tool.get()
        if t not in ("draw", "add", "erase") or self.toolbar.mode:
            return
        m = mask_from_path(verts, self.gfp.shape)
        if m.sum() < 20:
            return
        if t == "draw":
            self.drawn = m
            self.tool.set("add")                      # next strokes refine it
            self._tool_changed()
        elif t == "add":
            self.drawn = self.drawn | m
        else:
            self.drawn = self.drawn & ~m
        if self.mode.get() != "drawn":
            self.mode.set("drawn")
            self._mode_changed(redraw=False)
        self._schedule()

    def _clear(self):
        self.drawn = np.zeros(self.gfp.shape, bool)
        if self.mode.get() == "drawn":
            self.tool.set("draw")
            self._tool_changed()
        self._schedule()

    def _brightness(self):
        if self.showprob_var.get():
            return
        i = int(round(self.bright.get()))
        self.gfp_im.set_clim(self.g_lo, float(self.g_pcts[min(max(i, 0), 7)]))
        self.canvas.draw_idle()

    # ---------------- painting classifier strokes ---------------- #
    def _paint_value(self):
        return {"puncta": 2, "bg": 1}.get(self.tool.get(), 0)

    def _paint_press(self, ev):
        if (self._paint_value() and ev.inaxes is self.ax2 and ev.button == 1
                and not self.toolbar.mode and ev.xdata is not None):
            self._painting = True
            self._last_xy = (ev.xdata, ev.ydata)
            self._stamp(self._last_xy, self._last_xy)

    def _paint_move(self, ev):
        if self._painting and ev.inaxes is self.ax2 and ev.xdata is not None:
            xy = (ev.xdata, ev.ydata)
            self._stamp(self._last_xy, xy)
            self._last_xy = xy

    def _paint_release(self, ev):
        if self._painting:
            self._painting = False
            self._last_xy = None
            self._update_clf_widgets()

    def _stamp(self, p0, p1):
        try:
            r = int(self.brush.get())
        except Exception:
            r = 1
        before = self.strokes.copy()
        stamp_line(self.strokes, p0, p1, r, self._paint_value())
        self.strokes_added &= before == self.strokes      # repainted pixels count as new
        self._draw_strokes()

    def paint(self, points, value, radius=1):
        """Paint a stroke through (x, y) points (used by tests and scripts)."""
        pts = list(points)
        before = self.strokes.copy()
        for a, b in zip(pts[:1] + pts[:-1], pts):
            stamp_line(self.strokes, a, b, radius, value)
        self.strokes_added &= before == self.strokes
        self._draw_strokes()
        self._update_clf_widgets()

    def _draw_strokes(self):
        rgba = np.zeros(self.strokes.shape + (4,), np.float32)
        rgba[self.strokes == 2] = PAINT_PUNCTA
        rgba[self.strokes == 1] = PAINT_BG
        self.stroke_im.set_data(rgba)
        self.canvas.draw_idle()

    def _clear_strokes(self):
        """Clear the strokes shown here; strokes already used for training stay in the
        classifier."""
        self.strokes[:] = 0
        self.strokes_added[:] = False
        self._draw_strokes()
        self._update_clf_widgets()

    def _pending(self):
        """Strokes painted (or repainted) since the last Train."""
        return (self.strokes > 0) & ~self.strokes_added

    def _train(self):
        from tkinter import messagebox
        from .classifier import PunctaClassifier
        roi = self._current_roi()
        new = self._pending()
        c = self.session.get("clf")
        if c is None:
            if not roi.any():
                messagebox.showwarning("Classifier", "Set the region first.", parent=self.win)
                return
            c = PunctaClassifier(PunctaClassifier.scale_for(self.gfp, roi),
                                 cutoff=float(self.cut_var.get()))
        if new.any():
            c.add_strokes(self.gfp, np.where(new, self.strokes, 0).astype(np.uint8), self.name)
            self.strokes_added |= new
        self.session["clf"] = c
        if not c.can_train():
            messagebox.showwarning("Classifier", "Paint some puncta (green) and some "
                                   "background (blue) first.", parent=self.win)
            self._update_clf_widgets()
            return
        self.win.config(cursor="watch")
        self.win.update_idletasks()
        try:
            c.train()
        finally:
            self.win.config(cursor="")
        self._prob_key = None
        self._update_clf_widgets()
        self._schedule()

    def _check(self):
        """Cross-check the classifier on strokes held out of training."""
        from tkinter import messagebox
        c = self.session.get("clf")
        if c is None or not c.trained:
            messagebox.showinfo("Check classifier", "Train the classifier first.",
                                parent=self.win)
            return
        if self._pending().any():
            messagebox.showinfo("Check classifier", "Press Train first so the newest "
                                "strokes are included.", parent=self.win)
            return
        self.win.config(cursor="watch")
        self.win.update_idletasks()
        try:
            v = c.validate(cutoff=float(self.cut_var.get()))
        except Exception as exc:
            messagebox.showwarning("Check classifier", str(exc), parent=self.win)
            return
        finally:
            self.win.config(cursor="")
        messagebox.showinfo(
            "Check classifier",
            f"Strokes were held out whole, {v['folds']} times in turn, and predicted by a "
            f"classifier trained on the rest (cutoff {v['cutoff']:.2f}):\n\n"
            f"  puncta pixels called puncta:          {v['puncta_agreement_pct']:.0f}%\n"
            f"  background pixels called background:  {v['background_agreement_pct']:.0f}%\n"
            f"  balanced agreement:                   {v['balanced_pct']:.0f}%\n\n"
            f"({v['puncta_strokes']} puncta and {v['background_strokes']} background "
            f"strokes.) Low puncta agreement: paint more puncta, especially dim ones, or "
            f"lower the cutoff. Low background agreement: paint more of what it wrongly "
            f"calls puncta. Painting on several images, including each genotype, makes "
            f"the check more meaningful. The result is saved with the classifier.",
            parent=self.win)
        self._update_clf_widgets()

    def _update_clf_widgets(self):
        c = self.session.get("clf")
        is_clf = self.method.get() == "classifier"
        trained = c is not None and c.trained
        pend = int(self._pending().sum())
        if c is not None:
            n = c.n_samples()
            v = c.validation if trained else None
            chk = (f"; check: puncta {v['puncta_agreement_pct']:.0f}%, background "
                   f"{v['background_agreement_pct']:.0f}%"
                   if v and v.get("revision") == c.revision else "")
            txt = (f"trained (version {c.revision}) on {n[2]} puncta / {n[1]} background "
                   f"pixels from {len(c.trained_on)} image(s){chk}" if trained else
                   f"{n[2]} puncta / {n[1]} background pixels collected, not trained yet")
        else:
            txt = "not trained: paint puncta and background, then press Train"
        if pend:
            txt += f"; {pend} new pixels painted: press Train to add them"
        self.clf_status.config(text=txt)
        state = ["!disabled"] if (is_clf and trained) else ["disabled"]
        self.clfrest_btn.state(state)
        self.showprob_cb.state(state)

    def _show_prob_changed(self, redraw=True):
        if self.showprob_var.get() and self._prob is not None:
            self.gfp_im.set_data(self._prob)
            self.gfp_im.set_cmap("magma")
            self.gfp_im.set_clim(0, 1)
        else:
            self.gfp_im.set_data(self.gfp)
            self.gfp_im.set_cmap("gray")
            i = int(round(self.bright.get()))
            self.gfp_im.set_clim(self.g_lo, float(self.g_pcts[min(max(i, 0), 7)]))
        self._gfp_title()
        self.canvas.draw_idle()
        if redraw:
            self._schedule()

    # ---------------- slider callbacks ---------------- #
    def _roi_moved(self):
        self.roi_txt.set(f"{self.roi_var.get():.4g}")
        self._schedule()

    def _roi_auto(self):
        self.roi_var.set(self.roi_auto_thr)
        self._roi_moved()

    def _p_moved(self):
        self.puncta_linked = False
        self.p_txt.set(f"{self.p_var.get():.4g}")
        self._schedule()

    def _p_auto(self):
        self.puncta_linked = True
        self._schedule()

    def _u_moved(self):
        u = float(self.u_var.get())
        self.upper_on = u < self.g_max * (1 - 1e-6)
        self.u_txt.set(f"{u:.4g}")
        self._schedule()

    def _u_off(self):
        self.u_var.set(self.g_max)
        self._u_moved()

    def _cut_moved(self):
        self.cut_txt.set(f"{self.cut_var.get():.2f}")
        self.session["cut"] = float(self.cut_var.get())
        self._schedule()

    def _cut_default(self):
        self.cut_var.set(0.5)
        self._cut_moved()

    def _schedule(self):
        if self._job is not None:
            self.win.after_cancel(self._job)
        self._job = self.win.after(120, self._redraw)

    # ---------------- drawing the overlays ---------------- #
    def _current_roi(self):
        if self.mode.get() == "drawn":
            return self.drawn
        p = self.params
        return intestine_mask_at(self.sm_af, float(self.roi_var.get()), self.px_nm,
                                 close_um=p.roi_close_um, dilate_um=p.roi_dilate_um,
                                 min_area_um2=p.roi_min_area_um2,
                                 keep_largest=p.roi_keep_largest)

    def _probability(self, roi):
        c = self.session.get("clf")
        if c is None or not c.trained or not roi.any():
            return None
        ys, xs = np.nonzero(roi)
        key = (c.revision, id(c), int(roi.sum()), ys.min(), ys.max(), xs.min(), xs.max())
        if key != self._prob_key:
            self.win.config(cursor="watch")
            self.win.update_idletasks()
            try:
                self._prob = c.probability(self.gfp, roi)
            finally:
                self.win.config(cursor="")
            self._prob_key = key
            if self.showprob_var.get():
                self._show_prob_changed(redraw=False)
        return self._prob

    def _redraw(self):
        self._job = None
        roi = self._current_roi()
        self.roi = roi
        med, sig = roi_robust_stats(self.gfp, roi) if roi.any() else (float("nan"),) * 2
        use_clf = self.method.get() == "classifier"
        upper = None
        n_obj = 0
        fg = np.zeros(self.gfp.shape, bool)
        if use_clf:
            prob = self._probability(roi)
            if prob is not None:
                c = self.session["clf"]
                lbl = c.segment(self.gfp, roi, self.px_nm, float(self.cut_var.get()),
                                min_area_um2=self.params.puncta_min_area_um2,
                                smooth_px=self.params.puncta_smooth_px, prob=prob)
                fg, n_obj = lbl > 0, int(lbl.max())
        else:
            if self.puncta_linked and roi.any():
                self.p_var.set(med + self.params.puncta_k_sigma * sig)
                self.p_txt.set(f"{self.p_var.get():.4g}")
            thr = float(self.p_var.get())
            fg = (self.sm_gfp > thr) & roi
            upper = float(self.u_var.get()) if self.upper_on else None
            if upper is not None:
                fg &= self.sm_gfp <= upper
            fg = remove_small(fg, self.min_px)
            n_obj = int(ndi.label(fg)[1])

        for art in self._artists:
            try:
                art.remove()
            except Exception:
                pass
        self._artists = []
        if roi.any():
            for ax, lw in ((self.ax1, 1.6), (self.ax2, 1.2)):
                self._artists.append(ax.contour(roi, levels=[0.5], colors=ROI_COLOUR,
                                                linewidths=lw, linestyles=":"))
        if fg.any():
            if self.fill_var.get() and not self.showprob_var.get():
                rgba = np.zeros(fg.shape + (4,), np.float32)
                rgba[fg] = (1.0, 0.25, 0.82, 0.45)
                self._artists.append(self.ax2.imshow(rgba, interpolation="nearest"))
            self._artists.append(self.ax2.contour(fg, levels=[0.5], colors=PUNCTA_COLOUR,
                                                  linewidths=0.8))
        self.canvas.draw_idle()

        area = roi.sum() * self.px_um2
        if self.mode.get() == "drawn":
            how = "drawn by hand" if roi.any() else "nothing drawn yet: drag on the GFP image"
        else:
            how = ("threshold automatic" if np.isclose(self.roi_var.get(), self.roi_auto_thr)
                   else f"threshold set by hand (automatic {self.roi_auto_thr:.4g})")
        self.roi_info.config(text=f"region covers {roi.mean() * 100:.1f}% of the field, "
                                  f"{area:,.0f} µm²  ({how})")
        if not roi.any():
            self.p_info.config(text="no region yet: draw one, or lower the region threshold")
        elif use_clf:
            c = self.session.get("clf")
            if c is None or not c.trained:
                self.p_info.config(text="classifier: paint some puncta (green) and some "
                                        "background (blue), then press Train")
            else:
                self.p_info.config(text=f"pixels with probability ≥ {self.cut_var.get():.2f} "
                                        f"are puncta: {n_obj} object{'' if n_obj == 1 else 's'} "
                                        f"(final count). To correct it, paint over mistakes "
                                        f"and press Train again.")
        elif sig > 0:
            thr = float(self.p_var.get())
            k = (thr - med) / sig
            ptag = ("automatic" if self.puncta_linked
                    else f"automatic would be {med + self.params.puncta_k_sigma * sig:.4g}")
            utag = (f"; upper {upper:.4g} ({(upper - med) / sig:.1f} SD), brighter pixels "
                    f"left out" if upper is not None else "; no upper limit")
            self.p_info.config(text=f"lower {k:.2f} SD above the region's median GFP "
                                    f"({ptag}){utag}; "
                                    f"{n_obj} object{'' if n_obj == 1 else 's'}"
                                    + (" (connected patches of selected pixels)"
                                       if upper is not None else
                                       " (touching puncta are split in the final count)"))

    # ---------------- finishing ---------------- #
    def _region_decision(self):
        if self.mode.get() == "drawn":
            return {"mask": self.drawn.copy(), "roi": None, "mode": "drawn"}
        roi_t = float(self.roi_var.get())
        return {"mask": None, "mode": "threshold",
                "roi": None if np.isclose(roi_t, self.roi_auto_thr) else roi_t}

    def _accept(self):
        from tkinter import messagebox
        if self._job is not None:
            self.win.after_cancel(self._job)
            self._redraw()
        if not self.roi.any():
            messagebox.showwarning("Region and puncta",
                                   "The region is empty. Draw it on the GFP image or lower "
                                   "the region threshold, or skip the image.",
                                   parent=self.win)
            return
        decision = {"action": "accept", **self._region_decision()}
        if self.method.get() == "classifier":
            c = self.session.get("clf")
            if c is None or not c.trained:
                messagebox.showwarning("Region and puncta",
                                       "The classifier is not trained yet. Paint puncta and "
                                       "background and press Train, or choose Thresholds.",
                                       parent=self.win)
                return
            if self._pending().any() and not messagebox.askyesno(
                    "Region and puncta", "Some strokes on this image have not been used "
                    "for training yet. Accept without them? (No: go back and press Train.)",
                    parent=self.win):
                return
            decision.update(method="classifier", classifier=c,
                            prob_cut=float(self.cut_var.get()), puncta=None, upper=None,
                            puncta_method="classifier")
        else:
            # left on automatic, the lower cutoff is median + k*SD of the region actually
            # used, which the analysis recomputes itself
            decision.update(puncta=None if self.puncta_linked else float(self.p_var.get()),
                            upper=float(self.u_var.get()) if self.upper_on else None,
                            puncta_method="threshold")
        self._finish(decision)

    def _classifier_rest(self, confirm=True):
        from tkinter import messagebox
        c = self.session.get("clf")
        if c is None or not c.trained:
            return
        if confirm and not messagebox.askyesno(
                "Classifier for all remaining",
                "Analyse this image and every remaining image with this classifier "
                f"(version {c.revision}, cutoff {self.cut_var.get():.2f}), without "
                "reviewing them?\n\nThis image keeps the region set here; the remaining "
                "images get the automatic region.", parent=self.win):
            return
        if not self.roi.any():
            messagebox.showwarning("Region and puncta", "The region is empty.", parent=self.win)
            return
        self._finish({"action": "classifier_rest", "classifier": c,
                      "prob_cut": float(self.cut_var.get()), "puncta_method": "classifier",
                      **self._region_decision()})

    def _ask_stop(self):
        from tkinter import messagebox
        if messagebox.askyesno("Stop run", "Stop the run here? Images already accepted "
                               "are saved; the rest are not analysed.", parent=self.win):
            self._finish({"action": "stop"})

    def _finish(self, decision):
        if self.finished:
            return
        self.finished = True
        try:
            self.lasso.set_active(False)
            self.win.grab_release()
            self.win.destroy()
        finally:
            self.done(decision)
