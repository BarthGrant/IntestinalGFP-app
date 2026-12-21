"""Read FIJI / ImageJ outlines (.roi files and RoiSet.zip) as pixel masks."""

from __future__ import annotations

import struct
import zipfile

import numpy as np

from .references import ReferenceError


def read_imagej_roi(data: bytes) -> dict:
    """Minimal ImageJ .roi reader: polygon, freehand, rectangle and oval types.

    Returns ``{'type', 'left', 'top', 'right', 'bottom', 'x', 'y'}`` with x/y in
    absolute image coordinates for polygonal types.
    """
    if data[:4] != b"Iout":
        raise ReferenceError("not an ImageJ ROI (missing 'Iout' magic)")
    get16 = lambda o: struct.unpack(">h", data[o:o + 2])[0]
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
