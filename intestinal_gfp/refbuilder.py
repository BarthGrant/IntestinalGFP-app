"""'Build reference set' window: draw regions or import FIJI RoiSet.zip outlines."""

from __future__ import annotations

import os
import zipfile
import struct
import datetime as _dt

import numpy as np

from .core import read_metadata, spectral_angle
from .references import (build_reference_set, compare_genotype_autofluorescence,
                         GENOTYPE_ANGLE_WARN_DEG, ReferenceError, load_projected_stack,
                         add_ranges_from_image)

EXTRA_COLOURS = ("#d1495b", "#3b6fb6", "#e08e0b", "#7b4fa0")


# --------------------------------------------------------------------------- #
# FIJI ROI import
# --------------------------------------------------------------------------- #

def read_imagej_roi(data: bytes) -> dict:
    """Minimal ImageJ .roi reader: polygon, freehand, rectangle and oval types.

    Returns ``{'type', 'left', 'top', 'right', 'bottom', 'x', 'y'}`` with x/y in
    absolute image coordinates for polygonal types.
    """
    if data[:4] != b"Iout":
        raise ReferenceError("not an ImageJ ROI (missing 'Iout' magic)")
    get16 = lambda o: struct.unpack(">h", data[o:o + 2])[0]
    get32 = lambda o: struct.unpack(">i", data[o:o + 4])[0]
    roi_type = data[6]
    top, left, bottom, right = get16(8), get16(10), get16(12), get16(14)
    n = get16(16)
    out = {"type": roi_type, "left": left, "top": top, "right": right, "bottom": bottom,
           "x": None, "y": None}
    if roi_type in (0, 3, 4, 7) and n > 0:   # polygon, polyline, freeline, freehand
        base = 64
        xs = [get16(base + 2 * i) for i in range(n)]
        ys = [get16(base + 2 * n + 2 * i) for i in range(n)]
        out["x"] = np.array(xs) + left
        out["y"] = np.array(ys) + top
    return out


def roi_to_mask(roi: dict, shape: tuple) -> np.ndarray:
    """Rasterise one ImageJ ROI onto a boolean mask of ``shape`` (H, W)."""
    from skimage.draw import polygon as _poly, ellipse as _ellipse
    m = np.zeros(shape, bool)
    if roi["x"] is not None:
        rr, cc = _poly(roi["y"], roi["x"], shape=shape)
        m[rr, cc] = True
    elif roi["type"] == 2:                   # oval
        cy = (roi["top"] + roi["bottom"]) / 2.0
        cx = (roi["left"] + roi["right"]) / 2.0
        rr, cc = _ellipse(cy, cx, (roi["bottom"] - roi["top"]) / 2.0,
                          (roi["right"] - roi["left"]) / 2.0, shape=shape)
        m[rr, cc] = True
    else:                                     # rectangle / traced fallback
        m[max(roi["top"], 0):max(roi["bottom"], 0),
          max(roi["left"], 0):max(roi["right"], 0)] = True
    if not m.any():
        raise ReferenceError("ROI rasterised to an empty mask")
    return m


def masks_from_roiset(path: str, shape: tuple) -> np.ndarray:
    """Union of every ROI in a FIJI RoiSet.zip (or a single .roi file)."""
    if path.lower().endswith(".roi"):
        with open(path, "rb") as fh:
            return roi_to_mask(read_imagej_roi(fh.read()), shape)
    out = np.zeros(shape, bool)
    n = 0
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.lower().endswith(".roi"):
                continue
            out |= roi_to_mask(read_imagej_roi(z.read(name)), shape)
            n += 1
    if n == 0:
        raise ReferenceError(f"{path}: no .roi entries found")
    return out


# --------------------------------------------------------------------------- #
# Builder window
# --------------------------------------------------------------------------- #

def open_builder(parent, ref_folder, on_saved=None):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    from matplotlib.widgets import LassoSelector
    from matplotlib.path import Path as MplPath

    win = tk.Toplevel(parent)
    win.title("Build reference set")
    win.transient(parent)

    state = {"path": None, "stack": None, "acq": None, "display": None,
             "gfp": [], "autofluor": [], "af_b": [], "extra": {}, "target": "gfp",
             "mask": None}

    top = ttk.Frame(win); top.pack(fill="x", padx=8, pady=6)
    ttk.Button(top, text="Open CZI...", command=lambda: _open(None)).pack(side="left")
    ttk.Label(top, text="   region is:").pack(side="left")
    tgt = tk.StringVar(value="gfp")
    sig_name = tk.StringVar(value="gfp")
    extra_name = tk.StringVar(value="tagRFP-t")
    ttk.Radiobutton(top, text="main signal, named", variable=tgt, value="gfp").pack(side="left", padx=3)
    ttk.Entry(top, textvariable=sig_name, width=9).pack(side="left")
    for val, lab in (("autofluor", "autofluorescence"),
                     ("af_b", "autofluorescence, 2nd genotype")):
        ttk.Radiobutton(top, text=lab, variable=tgt, value=val).pack(side="left", padx=3)
    ttk.Radiobutton(top, text="another fluorophore, named", variable=tgt,
                    value="extra").pack(side="left", padx=3)
    ttk.Entry(top, textvariable=extra_name, width=10).pack(side="left")
    tools = ttk.Frame(win); tools.pack(fill="x", padx=8)
    ttk.Button(tools, text="Import FIJI RoiSet...",
               command=lambda: _import_roiset()).pack(side="left")
    ttk.Button(tools, text="Add band ranges to an older reference set...",
               command=lambda: _add_ranges()).pack(side="right")

    def _key():
        """(state key, label, colour) for the current region type."""
        k = tgt.get()
        if k == "extra":
            n = extra_name.get().strip() or "fluorophore"
            names = list(state["extra"]) + ([n] if n not in state["extra"] else [])
            return ("extra", n, EXTRA_COLOURS[names.index(n) % len(EXTRA_COLOURS)])
        lab = {"gfp": sig_name.get().strip() or "gfp", "autofluor": "autofluorescence",
               "af_b": "autofluorescence 2"}[k]
        return (k, lab, {"gfp": "#2f8f4e", "autofluor": "#8a8a8a", "af_b": "#c0392b"}[k])

    def _add_region(mask):
        k, lab, col = _key()
        if k == "extra":
            state["extra"].setdefault(lab, []).append((state["path"], mask))
        else:
            state[k].append((state["path"], mask))
        ax.contour(mask, levels=[0.5], colors=col, linewidths=1.2)
        canvas.draw_idle()
        extra_txt = "".join(f", {n} {len(v)}" for n, v in state["extra"].items())
        say(f"added {lab} region: {int(mask.sum())} px from {os.path.basename(state['path'])} "
            f"(totals: {sig_name.get() or 'gfp'} {len(state['gfp'])}, "
            f"AF {len(state['autofluor'])}, AF-2 {len(state['af_b'])}{extra_txt})")

    def _add_ranges():
        rp = filedialog.askopenfilename(title="Choose the reference set (.json)",
                                        filetypes=[("reference set", "*.json")],
                                        initialdir=ref_folder)
        if not rp:
            return
        cp = filedialog.askopenfilename(title="Choose one CZI taken with that set's settings",
                                        filetypes=[("Carl Zeiss Image", "*.czi")])
        if not cp:
            return
        try:
            rs = add_ranges_from_image(rp, cp)
        except Exception as exc:
            messagebox.showerror("Build reference set", str(exc))
            return
        say(f"recorded the band ranges of '{rs.name}' from {os.path.basename(cp)}; it can now "
            f"be converted to images taken with other bands")

    fig = Figure(figsize=(7.2, 5.2), dpi=100)
    ax = fig.add_subplot(111)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("open a CZI, then drag to outline a region")
    canvas = FigureCanvasTkAgg(fig, master=win)
    canvas.get_tk_widget().pack(fill="both", expand=True, padx=8)

    info = tk.Text(win, height=8, wrap="word")
    info.pack(fill="x", padx=8, pady=6)

    bottom = ttk.Frame(win); bottom.pack(fill="x", padx=8, pady=8)
    ttk.Label(bottom, text="name:").pack(side="left")
    name_var = tk.StringVar(value=f"reference_{_dt.date.today().isoformat()}")
    ttk.Entry(bottom, textvariable=name_var, width=34).pack(side="left", padx=4)
    strip_var = tk.BooleanVar(value=True)
    ttk.Checkbutton(bottom, text="GFP regions contain gut granules (strip autofluorescence)",
                    variable=strip_var).pack(side="left", padx=8)

    def say(msg):
        info.insert("end", msg.rstrip() + "\n")
        info.see("end")

    def _open(path=None):
        p = path or filedialog.askopenfilename(title="Choose a CZI image",
                                               filetypes=[("Carl Zeiss Image", "*.czi")])
        if not p:
            return
        try:
            acq = read_metadata(p)
            stack = load_projected_stack(p)
        except Exception as exc:
            messagebox.showerror("Build reference set", str(exc))
            return
        state.update(path=p, stack=stack, acq=acq)
        disp = stack.sum(axis=0)
        state["display"] = disp
        ax.clear(); ax.set_xticks([]); ax.set_yticks([])
        ax.imshow(disp, cmap="gray", vmax=max(np.percentile(disp, 99.5), 1))
        ax.set_title(f"{os.path.basename(p)} — {len(acq.bands)} channels — "
                     f"drag to outline a {tgt.get()} region")
        canvas.draw_idle()
        say(f"opened {os.path.basename(p)}: {len(acq.bands)} channels, "
            f"{acq.pixel_size_nm:.2f} nm/px")

    def _on_select(verts):
        if state["stack"] is None:
            return
        h, w = state["stack"].shape[1:]
        yy, xx = np.mgrid[:h, :w]
        pts = np.vstack([xx.ravel(), yy.ravel()]).T
        mask = MplPath(verts).contains_points(pts).reshape(h, w)
        if mask.sum() < 20:
            say("region too small (<20 px) — ignored")
            return
        _add_region(mask)

    lasso = LassoSelector(ax, onselect=_on_select)
    state["lasso"] = lasso

    def _import_roiset():
        if state["stack"] is None:
            messagebox.showinfo("Build reference set", "Open a CZI image first.")
            return
        p = filedialog.askopenfilename(title="Choose RoiSet.zip or .roi",
                                       filetypes=[("FIJI ROIs", "*.zip *.roi")])
        if not p:
            return
        try:
            m = masks_from_roiset(p, state["stack"].shape[1:])
        except Exception as exc:
            messagebox.showerror("Build reference set", str(exc))
            return
        _add_region(m)
        say(f"(imported from {os.path.basename(p)})")

    def _preview_and_save():
        signame = sig_name.get().strip() or "gfp"
        if not state["gfp"] or not state["autofluor"]:
            messagebox.showerror("Build reference set",
                                 f"Need at least one {signame} region and one "
                                 f"autofluorescence region.")
            return
        try:
            rs = build_reference_set(
                name=name_var.get().strip() or "unnamed",
                gfp_regions=state["gfp"], autofluor_regions=state["autofluor"],
                af_removal=1.0 if strip_var.get() else 0.0,
                signal_name=signame, extra_regions=state["extra"],
                notes=(f"{len(state['gfp'])} {signame} region(s), "
                       f"{len(state['autofluor'])} autofluorescence region(s)"
                       + "".join(f", {len(v)} {n} region(s)" for n, v in state["extra"].items())
                       + f"; autofluorescence "
                       f"{'stripped' if strip_var.get() else 'not stripped'} from the "
                       f"{signame} regions and stripped from any other fluorophore's."))
        except Exception as exc:
            messagebox.showerror("Build reference set", str(exc))
            return

        geno_msg = ""
        if state["af_b"]:
            cmpres = compare_genotype_autofluorescence(
                state["autofluor"], state["af_b"],
                label_a="genotype 1", label_b="genotype 2")
            geno_msg = (f"\nautofluorescence angle between genotypes: "
                        f"{cmpres['angle_deg']:.1f} deg"
                        + (f"\n{cmpres['message']}" if cmpres["warn"] else
                           f"  (below the {GENOTYPE_ANGLE_WARN_DEG:.0f} deg threshold - "
                           f"one shared reference is fine)"))
            say(geno_msg)

        pv = tk.Toplevel(win); pv.title("Confirm reference set")
        f2 = Figure(figsize=(6.4, 3.8), dpi=100)
        a2 = f2.add_subplot(111)
        wl = [int(b.split("-Ch")[0]) for b in rs.bands]
        dets = sorted({int(b.split("-Ch")[1]) for b in rs.bands})
        colours = ["#8a8a8a", "#2f8f4e"] + list(EXTRA_COLOURS)
        for d, ls, mk in zip(dets, ("-", "--", ":"), ("o", "s", "^")):
            ii = [i for i, b in enumerate(rs.bands) if b.endswith(f"Ch{d}")]
            for (cname, spec), col in zip(zip(rs.component_names, rs.matrix), colours):
                a2.plot([wl[i] for i in ii], spec[ii] / max(spec.max(), 1e-12), ls,
                        marker=mk, color=col, label=f"{cname} (Ch{d})")
        a2.set_xlabel("lambda-scan step (nm)")
        a2.set_ylabel("normalised to own peak")
        a2.legend(frameon=False, fontsize=7)
        a2.set_title(f"angle {rs.angle_deg:.1f}°   condition number {rs.condition_number:.2f}")
        f2.tight_layout()
        c2 = FigureCanvasTkAgg(f2, master=pv)
        c2.get_tk_widget().pack(fill="both", expand=True)
        warn = rs.check_quality()
        txt = (f"angle {rs.angle_deg:.2f}°, condition number {rs.condition_number:.2f}"
               + geno_msg + ("\n\n" + "\n".join(warn) if warn else ""))
        tk.Label(pv, text=txt, justify="left", fg=("#a00" if warn else "#111"),
                 wraplength=560).pack(anchor="w", padx=10, pady=6)

        def confirm():
            p = rs.save(ref_folder)
            say(f"saved {p}")
            pv.destroy(); win.destroy()
            if on_saved:
                on_saved(rs.name)
        bar = ttk.Frame(pv); bar.pack(anchor="e", padx=10, pady=8)
        ttk.Button(bar, text="Discard", command=pv.destroy).pack(side="left", padx=4)
        ttk.Button(bar, text="Save reference set", command=confirm).pack(side="left")

    ttk.Button(bottom, text="Preview and save...", command=_preview_and_save).pack(side="right")
    ttk.Button(bottom, text="Clear regions",
               command=lambda: (state.update(gfp=[], autofluor=[], af_b=[], extra={}),
                                _open(state["path"]) if state["path"] else None,
                                say("cleared all regions"))).pack(side="right", padx=6)
    say("Open a CZI, choose what the region is, then drag to outline it. Add other "
        "fluorophores (e.g. tagRFP-t) as 'another fluorophore', each with its own name. "
        "Regions from several files are averaged with equal weight. "
        "For a GFP reference, draw in tissue without gut granules (e.g. coelomocytes) "
        "and untick the stripping box; if you must draw in intestine, leave it ticked.")
    return win
