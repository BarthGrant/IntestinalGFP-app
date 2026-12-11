"""Per-image review: draw the region of interest and set the thresholds by hand.

The analysis worker unmixes an image, then this window shows the GFP image (right)
and the smoothed autofluorescence image (left).  The user

  1. sets the region of interest (the intestine outline) in one of two ways:
       - draws it freehand on the GFP image (Draw, then Add / Erase to refine), or
       - thresholds the autofluorescence image with a slider (the automatic method);
  2. sets the puncta thresholds with two sliders, as in MetaMorph's inclusive
     threshold: GFP pixels inside the region between the lower and upper limits count
     as labelled structures (highlighted in magenta).  The upper limit is off (at the
     brightest pixel) unless it is moved.

Both panels redraw as the outline or sliders change.  The window returns the decision
(outline mask or threshold, puncta threshold; or skip / automatic-for-the-rest / stop)
to the worker, which measures the image exactly as the automatic analysis would.
"""

from __future__ import annotations

import os

import numpy as np
from scipy import ndimage as ndi

from .core import intestine_mask_at, roi_robust_stats, remove_small

ROI_COLOUR = "#ffd400"        # yellow, dotted: reads on grayscale
PUNCTA_COLOUR = "#ff3fd2"     # magenta
STROKE_COLOUR = "#00e5ff"     # cyan: the lasso while drawing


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


class ThresholdReview:
    def __init__(self, parent, prep: dict, params, index: int, total: int, done,
                 start_mode: str = "threshold"):
        import tkinter as tk
        from tkinter import ttk
        from matplotlib.figure import Figure
        from matplotlib.widgets import LassoSelector
        from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                                       NavigationToolbar2Tk)
        self.tk, self.ttk = tk, ttk
        self.prep, self.params, self.done = prep, params, done
        self.finished = False
        acq = prep["acq"]
        self.px_nm = acq.pixel_size_nm
        self.px_um2 = (acq.pixel_size_nm / 1000.0) ** 2
        self.sm_af = prep["roi_smoothed"]
        self.gfp = prep["gfp"]
        sp = params.puncta_smooth_px
        self.sm_gfp = ndi.gaussian_filter(self.gfp, sp) if sp else self.gfp
        self.min_px = max(int(params.puncta_min_area_um2 / self.px_um2), 1)
        self.roi_auto_thr = prep["roi_threshold_auto"]
        self.drawn = np.zeros(self.gfp.shape, bool)
        self.puncta_linked = True       # puncta follow the automatic value until moved
        self.g_max = float(self.sm_gfp.max())
        self.upper_on = False           # no upper limit until the upper slider is moved
        self._job = None
        self._artists = []

        win = self.win = tk.Toplevel(parent)
        name = os.path.basename(prep["path"])
        win.title(f"Region and thresholds - image {index + 1} of {total}: {name}")
        win.transient(parent)
        win.protocol("WM_DELETE_WINDOW", self._ask_stop)

        head = ttk.Frame(win, padding=(10, 8, 10, 0))
        head.pack(fill="x")
        ttk.Label(head, text=f"Image {index + 1} of {total}:  {name}",
                  font=("", 12, "bold")).pack(side="left")
        ttk.Label(head, text="   1. region   2. lower / upper thresholds   3. Accept",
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
        self.fig = Figure(figsize=(9.5, 4.6), dpi=100)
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
        self.ax2.set_title("GFP: draw the region here; puncta in magenta", fontsize=10)
        self.fig.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.fig, master=win)
        tb = ttk.Frame(win)
        tb.pack(fill="x", padx=10)
        # brightness control first, so the toolbar cannot squeeze it out
        ttk.Label(tb, text="dimmer").pack(side="right", padx=2)
        self.bright = tk.DoubleVar(value=5.0)
        ttk.Scale(tb, from_=0, to=7, variable=self.bright, orient="horizontal", length=140,
                  command=lambda v: self._brightness()).pack(side="right")
        ttk.Label(tb, text="GFP display: brighter").pack(side="right", padx=(12, 2))
        self.fill_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(tb, text="Highlight selected pixels", variable=self.fill_var,
                        command=self._schedule).pack(side="right", padx=(12, 0))
        self.toolbar = NavigationToolbar2Tk(self.canvas, tb, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side="left")
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10)
        self.lasso = LassoSelector(self.ax2, onselect=self._on_lasso,
                                   props=dict(color=STROKE_COLOUR, linewidth=1.5))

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
        self.roi_info.grid(row=1, column=1, columnspan=3, sticky="w", pady=(0, 6))

        # puncta slider: from the image's median GFP to the brightest GFP
        p_auto = prep["puncta_threshold_auto"]
        roi0 = prep["roi_auto"]
        g_all = self.gfp[roi0] if roi0.any() else self.gfp.ravel()
        p_lo = float(np.median(self.gfp))
        p_hi = float(np.percentile(g_all, 99.95))
        if np.isfinite(p_auto):
            p_lo, p_hi = min(p_lo, p_auto), max(p_hi, p_auto * 1.05)
        self.p_var = tk.DoubleVar(value=p_auto if np.isfinite(p_auto) else p_lo)
        self.p_txt = tk.StringVar()
        self._row(ctl, 2, "2. Lower threshold", self.p_var, p_lo, p_hi, self.p_txt,
                  self._p_moved, "Automatic (median + k·SD)", self._p_auto)
        # upper limit: from the same floor to the brightest (smoothed) GFP pixel
        self.u_var = tk.DoubleVar(value=self.g_max)
        self.u_txt = tk.StringVar()
        self._row(ctl, 3, "    Upper threshold", self.u_var, p_lo, self.g_max, self.u_txt,
                  self._u_moved, "No upper limit", self._u_off)
        self.p_info = ttk.Label(ctl, text="", foreground="#333", wraplength=950)
        self.p_info.grid(row=4, column=1, columnspan=3, sticky="w")

        ttk.Button(bar, text="Stop run", command=self._ask_stop).pack(side="left")
        ttk.Button(bar, text="Skip this image",
                   command=lambda: self._finish({"action": "skip"})).pack(side="left", padx=6)
        ttk.Button(bar, text="Accept  ⏎", command=self._accept).pack(side="right")
        ttk.Button(bar, text="Automatic for all remaining",
                   command=lambda: self._finish({"action": "auto_rest"})).pack(
            side="right", padx=6)
        win.bind("<Return>", lambda e: self._accept())

        self._mode_changed(redraw=False)
        self._tool_changed()
        self._redraw()
        # fit the screen: the figure shrinks with the window
        sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
        w, h = min(1150, sw - 60), min(900, sh - 90)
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

    def _tool_changed(self):
        t = self.tool.get()
        self.lasso.set_active(t != "off")
        if t != "off" and self.toolbar.mode:          # leave zoom/pan so the pen works
            if "zoom" in str(self.toolbar.mode).lower():
                self.toolbar.zoom()
            else:
                self.toolbar.pan()
        notes = {"draw": "drag on the GFP image to outline the region (replaces any drawing)",
                 "add": "drag to add an area to the region",
                 "erase": "drag to cut an area out of the region",
                 "off": "pen off: use the magnifier or hand to zoom and pan"}
        self.pen_note.config(text=notes[t])

    def _on_lasso(self, verts):
        t = self.tool.get()
        if t == "off" or self.toolbar.mode:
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
        i = int(round(self.bright.get()))
        self.gfp_im.set_clim(self.g_lo, float(self.g_pcts[min(max(i, 0), 7)]))
        self.canvas.draw_idle()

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

    def _redraw(self):
        self._job = None
        roi = self._current_roi()
        self.roi = roi
        med, sig = roi_robust_stats(self.gfp, roi) if roi.any() else (float("nan"),) * 2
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
            if self.fill_var.get():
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
        if roi.any() and sig > 0:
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
        else:
            self.p_info.config(text="no region yet: draw one, or lower the region threshold")

    # ---------------- finishing ---------------- #
    def _accept(self):
        from tkinter import messagebox
        if self._job is not None:
            self.win.after_cancel(self._job)
            self._redraw()
        if not self.roi.any():
            messagebox.showwarning("Region and thresholds",
                                   "The region is empty. Draw it on the GFP image or lower "
                                   "the region threshold, or skip the image.",
                                   parent=self.win)
            return
        # left on automatic, the puncta cutoff is median + k*SD of the region actually
        # used, which the analysis recomputes itself
        puncta = None if self.puncta_linked else float(self.p_var.get())
        upper = float(self.u_var.get()) if self.upper_on else None
        if self.mode.get() == "drawn":
            decision = {"action": "accept", "mask": self.drawn.copy(), "roi": None,
                        "puncta": puncta, "upper": upper, "mode": "drawn"}
        else:
            roi_t = float(self.roi_var.get())
            decision = {"action": "accept", "mask": None, "mode": "threshold",
                        "roi": None if np.isclose(roi_t, self.roi_auto_thr) else roi_t,
                        "puncta": puncta, "upper": upper}
        self._finish(decision)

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
