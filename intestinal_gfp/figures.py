"""Figure panels from the unmixed stacks a run saved in ``unmixed/``.

Every panel of one batch is shown with the same display range, so images of different
conditions can be compared by eye; the range, colour, projection and scale bar are
written to ``panels_settings.txt`` next to the panels for the figure legend.
"""

from __future__ import annotations

import csv
import json
import os
import time

import numpy as np

from .params import Params  # noqa: F401  (keeps the package import order simple)

COLOURS = {                       # name -> RGB multiplier (or 'inverted')
    "gray": (1, 1, 1), "green": (0, 1, 0), "magenta": (1, 0, 1), "red": (1, 0, 0),
    "cyan": (0, 1, 1), "yellow": (1, 1, 0), "inverted gray": "inverted",
}
PROJECTIONS = ("max", "sum", "slice")


def find_stacks(results_dir: str) -> list:
    """[(stem, tif path, json record)] for the unmixed stacks of a results folder."""
    d = os.path.join(results_dir, "unmixed")
    out = []
    if not os.path.isdir(d):
        return out
    for f in sorted(os.listdir(d)):
        if f.endswith("_unmixed.tif") and not f.startswith("."):
            stem = f[: -len("_unmixed.tif")]
            js = os.path.join(d, stem + "_unmixed.json")
            rec = {}
            try:
                with open(js) as fh:
                    rec = json.load(fh)
            except Exception:
                pass
            out.append((stem, os.path.join(d, f), rec))
    return out


def conditions_for(results_dir: str, stacks: list) -> dict:
    """stem -> condition, from the run's per_animal.csv; images not analysed yet get
    the name of the folder their raw stack is in."""
    cond = {}
    pa = os.path.join(results_dir, "per_animal.csv")
    if os.path.exists(pa):
        with open(pa, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                if r.get("image_stem"):
                    cond[r["image_stem"]] = (r.get("condition") or "").strip()
    for stem, _, rec in stacks:
        if not cond.get(stem):
            src = rec.get("from", "")
            cond[stem] = os.path.basename(os.path.dirname(src)) if src else "(no condition)"
    return cond


def measured_slices(results_dir: str) -> dict:
    """stem -> slice number (1-based) that was measured, for images measured on one
    slice, from the run's per_animal.csv."""
    out = {}
    pa = os.path.join(results_dir, "per_animal.csv")
    if os.path.exists(pa):
        with open(pa, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                zp = (r.get("z_projection") or "").strip()
                if r.get("image_stem") and zp.startswith("slice "):
                    try:
                        out[r["image_stem"]] = int(zp.split()[1])
                    except (IndexError, ValueError):
                        pass
    return out


def project(stack: np.ndarray, how: str, z: "int | None" = None) -> np.ndarray:
    stack = np.asarray(stack, np.float32)
    if stack.ndim == 2:
        return stack
    if how == "sum":
        return stack.sum(axis=0)
    if how == "slice":
        k = (stack.shape[0] // 2) if z is None else int(np.clip(z - 1, 0, stack.shape[0] - 1))
        return stack[k]
    return stack.max(axis=0)


def _outline(results_dir: str, stem: str):
    import tifffile
    p = os.path.join(results_dir, "rois", f"{stem}_outline.tif")
    return (tifffile.imread(p) > 0) if os.path.exists(p) else None


def to_rgb(img: np.ndarray, lo: float, hi: float, colour: str) -> np.ndarray:
    x = np.clip((img - lo) / max(hi - lo, 1e-12), 0, 1)
    c = COLOURS.get(colour, (1, 1, 1))
    if c == "inverted":
        g = (1 - x) * 255
        return np.repeat(g[..., None], 3, axis=2).astype(np.uint8)
    return (np.stack([x * c[0], x * c[1], x * c[2]], axis=-1) * 255).round().astype(np.uint8)


def add_scale_bar(rgb: np.ndarray, px_um: float, length_um: float, colour: str) -> np.ndarray:
    if not length_um or not px_um:
        return rgb
    h, w = rgb.shape[:2]
    n = int(round(length_um / px_um))
    if n < 2 or n > w * 0.8:
        return rgb
    t = max(3, int(round(h * 0.012)))
    m = max(6, int(round(min(h, w) * 0.04)))
    val = 0 if COLOURS.get(colour) == "inverted" else 255
    out = rgb.copy()
    out[h - m - t:h - m, w - m - n:w - m] = val
    return out


def make_panels(results_dir: str, how: str = "max", z: "int | None" = None,
                colour: str = "gray", display: "tuple | None" = None,
                percentiles: tuple = (0.05, 99.95), scale_bar_um: float = 5.0,
                crop_to_outline: bool = False, margin_um: float = 2.0,
                out_name: str = "figure_panels", progress=None) -> dict:
    """Write one RGB TIFF panel per unmixed stack, a contact sheet (PDF and PNG)
    grouped by condition, and panels_settings.txt.  ``display`` = (min, max) for every
    panel; None = one range for all, from the pooled ``percentiles`` of all images."""
    import tifffile
    stacks = find_stacks(results_dir)
    if not stacks:
        raise ValueError(f"no unmixed stacks in {os.path.join(results_dir, 'unmixed')}; "
                         f"run an analysis into this folder first")
    cond = conditions_for(results_dir, stacks)
    measured = measured_slices(results_dir) if (how == "slice" and z is None) else {}
    imgs = []
    for k, (stem, path, rec) in enumerate(stacks):
        if progress:
            progress(k, len(stacks), stem)
        img = project(tifffile.imread(path), how, z if z is not None else measured.get(stem))
        px = float(rec.get("pixel_um") or 0) or None
        box = None
        if crop_to_outline:
            m = _outline(results_dir, stem)
            if m is not None and m.shape == img.shape and m.any():
                ys, xs = np.nonzero(m)
                g = int(round(margin_um / px)) if px else 20
                box = (max(ys.min() - g, 0), min(ys.max() + g + 1, img.shape[0]),
                       max(xs.min() - g, 0), min(xs.max() + g + 1, img.shape[1]))
                img = img[box[0]:box[1], box[2]:box[3]]
        imgs.append((stem, img, px, box))
    if display is None:
        pool = np.concatenate([im[::4, ::4].ravel() for _, im, _, _ in imgs])
        lo, hi = (float(v) for v in np.percentile(pool, percentiles))
        how_range = (f"the same for every panel: {percentiles[0]:g}th to {percentiles[1]:g}th "
                     f"percentile of all {len(imgs)} images pooled")
    else:
        lo, hi = float(display[0]), float(display[1])
        how_range = "the same for every panel, set by hand"
    outdir = os.path.join(results_dir, out_name)
    os.makedirs(outdir, exist_ok=True)
    written = []
    shown = []
    for stem, img, px, box in imgs:
        rgb = add_scale_bar(to_rgb(img, lo, hi, colour), px, scale_bar_um, colour)
        p = os.path.join(outdir, f"{stem}_{how}{'' if how != 'slice' else (z or 'mid')}_{colour.replace(' ', '-')}.tif")
        kw = {}
        if px:
            kw = dict(resolution=(1e4 / px, 1e4 / px), resolutionunit="CENTIMETER")
        tifffile.imwrite(p, rgb, photometric="rgb", **kw)
        written.append(p)
        shown.append((cond.get(stem, ""), stem, rgb))
    sheet = _contact_sheet(shown, outdir, scale_bar_um, order=list(dict.fromkeys(cond.values())))
    written += sheet
    proj = {"max": "maximum projection", "sum": "sum projection",
            "slice": (f"slice {z}" if z else "the slice measured for each image (the middle "
                      "slice where none was)" if measured else "the middle slice")}[how]
    with open(os.path.join(outdir, "panels_settings.txt"), "w") as fh:
        fh.write(f"Figure panels made {time.strftime('%Y-%m-%d %H:%M')} from the unmixed "
                 f"stacks in {os.path.join(results_dir, 'unmixed')}\n\n")
        fh.write(f"projection:     {proj} of the unmixed z-stack\n")
        fh.write(f"display range:  {lo:.6g} to {hi:.6g} (unmixed intensity), {how_range}; "
                 f"linear, no gamma\n")
        fh.write(f"colour:         {colour}\n")
        fh.write(f"scale bar:      {scale_bar_um:g} µm\n" if scale_bar_um else "scale bar:      none\n")
        fh.write(f"cropped:        {'to each drawn outline, ' + format(margin_um, 'g') + ' µm margin' if crop_to_outline else 'no (full frame)'}\n")
        fh.write("\npanels (condition, image):\n")
        for c, stem, _ in sorted(shown, key=lambda t: (t[0], t[1])):
            fh.write(f"  {c}\t{stem}\n")
    if progress:
        progress(len(stacks), len(stacks), "done")
    return {"folder": outdir, "files": written, "range": (lo, hi), "n": len(imgs)}


def _contact_sheet(shown: list, outdir: str, scale_bar_um: float, order=None) -> list:
    """One page per batch: conditions in rows (in run order, each labelled in its own
    colour, as in Stats and the report), images across."""
    from .colours import colour_map
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = {}
    for c, stem, rgb in shown:
        groups.setdefault(c or "(no condition)", []).append((stem, rgb))
    ncol = min(6, max(len(v) for v in groups.values()))
    names = [c for c in (order or []) if c in groups] + sorted(c for c in groups
                                                              if c not in (order or []))
    cmap = colour_map(names)
    rows = []
    for c in names:
        items = sorted(groups[c])
        for k in range(0, len(items), ncol):
            rows.append((c if k == 0 else "", items[k:k + ncol]))
    fig, axes = plt.subplots(len(rows), ncol, figsize=(2.2 * ncol, 2.45 * len(rows)),
                             squeeze=False)
    for r, (c, items) in enumerate(rows):
        for j in range(ncol):
            ax = axes[r][j]
            ax.axis("off")
            if j < len(items):
                stem, rgb = items[j]
                ax.imshow(rgb, interpolation="nearest")
                ax.set_title(stem, fontsize=6)
        if c:
            axes[r][0].text(-0.06, 0.5, c, transform=axes[r][0].transAxes, rotation=90,
                            ha="right", va="center", fontsize=9, fontweight="bold",
                            color=cmap.get(c, "#333"))
    note = f"same display range for every panel; scale bar {scale_bar_um:g} µm" if scale_bar_um \
        else "same display range for every panel"
    fig.suptitle(note, fontsize=8)
    fig.tight_layout(rect=(0.03, 0, 1, 0.97))
    out = []
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, f"contact_sheet.{ext}")
        fig.savefig(p, dpi=200)
        out.append(p)
    plt.close(fig)
    return out
