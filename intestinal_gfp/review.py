"""Per-image threshold review: set the intestine and puncta thresholds by hand.

The analysis worker unmixes an image, then this window shows

  1. the smoothed autofluorescence image with the intestine outline it gives, and
  2. the GFP image with the puncta found inside that outline,

each with a slider.  Moving a slider redraws the outline at once.  The window returns
the chosen thresholds (or skip / automatic-for-the-rest / stop) to the worker, which
then measures the image exactly as the automatic analysis would, at these values.
"""

from __future__ import annotations

import os

import numpy as np
from scipy import ndimage as ndi

from .core import intestine_mask_at, roi_robust_stats, remove_small

ROI_COLOUR = "#ffd400"        # yellow, dotted: reads on grayscale
PUNCTA_COLOUR = "#ff3fd2"     # magenta


class ThresholdReview:
    def __init__(self, parent, prep: dict, params, index: int, total: int, done):
        import tkinter as tk
        from tkinter import ttk
        from matplotlib.figure import Figure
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
        self.puncta_linked = True       # puncta follow the automatic value until moved
        self._job = None
        self._artists = []

        win = self.win = tk.Toplevel(parent)
        name = os.path.basename(prep["path"])
        win.title(f"Set thresholds - image {index + 1} of {total}: {name}")
        win.transient(parent)
        win.protocol("WM_DELETE_WINDOW", self._ask_stop)

        head = ttk.Frame(win, padding=(10, 8, 10, 0))
        head.pack(fill="x")
        ttk.Label(head, text=f"Image {index + 1} of {total}:  {name}",
                  font=("", 12, "bold")).pack(side="left")
        ttk.Label(head, text="   Set the intestine outline first, then the puncta. "
                  "Zoom with the magnifier; the two panels move together.",
                  foreground="#555").pack(side="left")

        self.fig = Figure(figsize=(11, 5.2), dpi=100)
        self.ax1 = self.fig.add_subplot(121)
        self.ax2 = self.fig.add_subplot(122, sharex=self.ax1, sharey=self.ax1)
        for ax in (self.ax1, self.ax2):
            ax.set_xticks([])
            ax.set_yticks([])
        lo, hi = np.percentile(self.sm_af, [1, 99.5])
        self.ax1.imshow(self.sm_af, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        self.ax1.set_title("1. Intestine outline (smoothed autofluorescence)", fontsize=10)
        roi0 = prep["roi_auto"]
        gv = self.gfp[roi0] if roi0.any() else self.gfp.ravel()
        self.ax2.imshow(self.gfp, cmap="gray", vmin=float(np.percentile(gv, 1)),
                        vmax=float(np.percentile(gv, 99.7)), interpolation="nearest")
        self.ax2.set_title("2. Puncta inside the outline (GFP)", fontsize=10)
        self.fig.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.fig, master=win)
        tb = ttk.Frame(win)
        tb.pack(fill="x", padx=10)
        NavigationToolbar2Tk(self.canvas, tb).update()
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10)

        ctl = ttk.Frame(win, padding=(10, 6))
        ctl.pack(fill="x")
        ctl.columnconfigure(1, weight=1)

        # intestine slider: range of the smoothed autofluorescence
        a_lo, a_hi = (float(v) for v in np.percentile(self.sm_af, [0.5, 99.9]))
        a_lo, a_hi = min(a_lo, self.roi_auto_thr), max(a_hi, self.roi_auto_thr)
        self.roi_var = tk.DoubleVar(value=self.roi_auto_thr)
        self.roi_txt = tk.StringVar()
        self._row(ctl, 0, "Intestine threshold", self.roi_var, a_lo, a_hi, self.roi_txt,
                  self._roi_moved, "Automatic (Otsu)", self._roi_auto)
        self.roi_info = ttk.Label(ctl, text="", foreground="#333")
        self.roi_info.grid(row=1, column=1, columnspan=3, sticky="w", pady=(0, 6))

        # puncta slider: from the ROI median to the brightest GFP
        p_auto = prep["puncta_threshold_auto"]
        g_all = self.gfp[roi0] if roi0.any() else self.gfp.ravel()
        p_lo = float(np.median(g_all))
        p_hi = float(np.percentile(g_all, 99.95))
        if np.isfinite(p_auto):
            p_lo, p_hi = min(p_lo, p_auto), max(p_hi, p_auto * 1.05)
        self.p_var = tk.DoubleVar(value=p_auto if np.isfinite(p_auto) else p_lo)
        self.p_txt = tk.StringVar()
        self._row(ctl, 2, "Puncta threshold", self.p_var, p_lo, p_hi, self.p_txt,
                  self._p_moved, "Automatic (median + k·SD)", self._p_auto)
        self.p_info = ttk.Label(ctl, text="", foreground="#333")
        self.p_info.grid(row=3, column=1, columnspan=3, sticky="w")

        bar = ttk.Frame(win, padding=(10, 8))
        bar.pack(fill="x")
        ttk.Button(bar, text="Stop run", command=self._ask_stop).pack(side="left")
        ttk.Button(bar, text="Skip this image",
                   command=lambda: self._finish({"action": "skip"})).pack(side="left", padx=6)
        ttk.Button(bar, text="Accept  ⏎", command=self._accept).pack(side="right")
        ttk.Button(bar, text="Automatic for this and all remaining images",
                   command=lambda: self._finish({"action": "auto_rest"})).pack(
            side="right", padx=6)
        win.bind("<Return>", lambda e: self._accept())

        self._redraw()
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
        ttk.Button(parent, text=auto_label, command=auto_cmd).grid(row=r, column=3, padx=4)
        txtvar.set(f"{var.get():.4g}")

    def _typed(self, var, txtvar, moved):
        try:
            var.set(float(txtvar.get()))
        except ValueError:
            pass
        moved()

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

    def _schedule(self):
        if self._job is not None:
            self.win.after_cancel(self._job)
        self._job = self.win.after(120, self._redraw)

    # ---------------- drawing ---------------- #
    def _current_roi(self):
        p = self.params
        return intestine_mask_at(self.sm_af, float(self.roi_var.get()), self.px_nm,
                                 close_um=p.roi_close_um, dilate_um=p.roi_dilate_um,
                                 min_area_um2=p.roi_min_area_um2,
                                 keep_largest=p.roi_keep_largest)

    def _redraw(self):
        self._job = None
        roi = self._current_roi()
        self.roi = roi
        med, sig = roi_robust_stats(self.gfp, roi)
        self.med, self.sig = med, sig
        if self.puncta_linked and roi.any():
            self.p_var.set(med + self.params.puncta_k_sigma * sig)
            self.p_txt.set(f"{self.p_var.get():.4g}")
        thr = float(self.p_var.get())
        fg = (self.sm_gfp > thr) & roi
        fg = remove_small(fg, self.min_px)
        n_obj = int(ndi.label(fg)[1])

        for art in self._artists:
            try:
                art.remove()
            except Exception:
                pass
        self._artists = []
        if roi.any():
            for ax, lw in ((self.ax1, 1.6), (self.ax2, 1.0)):
                self._artists.append(ax.contour(roi, levels=[0.5], colors=ROI_COLOUR,
                                                linewidths=lw, linestyles=":"))
        if fg.any():
            self._artists.append(self.ax2.contour(fg, levels=[0.5], colors=PUNCTA_COLOUR,
                                                  linewidths=0.8))
        self.canvas.draw_idle()

        area = roi.sum() * self.px_um2
        auto_tag = ("  (automatic)" if np.isclose(self.roi_var.get(), self.roi_auto_thr)
                    else f"  (automatic: {self.roi_auto_thr:.4g})")
        self.roi_info.config(text=f"outline covers {roi.mean() * 100:.1f}% of the field, "
                                  f"{area:,.0f} µm²{auto_tag}")
        if roi.any() and sig > 0:
            k = (thr - med) / sig
            ptag = ("automatic" if self.puncta_linked
                    else f"automatic would be {med + self.params.puncta_k_sigma * sig:.4g}")
            self.p_info.config(text=f"{k:.2f} SD above the outline's median GFP ({ptag}); "
                                    f"about {n_obj} punct{'um' if n_obj == 1 else 'a'} "
                                    f"(touching puncta are split in the final count)")
        else:
            self.p_info.config(text="no intestine outline at this threshold: lower it")

    # ---------------- finishing ---------------- #
    def _accept(self):
        from tkinter import messagebox
        if self._job is not None:
            self.win.after_cancel(self._job)
            self._redraw()
        if not self.roi.any():
            messagebox.showwarning("Set thresholds", "The intestine outline is empty at "
                                   "this threshold. Lower it, or skip the image.",
                                   parent=self.win)
            return
        roi_t = float(self.roi_var.get())
        p_t = float(self.p_var.get())
        decision = {"action": "accept",
                    "roi": None if np.isclose(roi_t, self.roi_auto_thr) else roi_t,
                    # left on automatic, the puncta cutoff is median + k*SD of the
                    # outline actually used, which the analysis recomputes itself
                    "puncta": None if self.puncta_linked else p_t}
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
            self.win.grab_release()
            self.win.destroy()
        finally:
            self.done(decision)
