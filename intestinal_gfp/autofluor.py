"""Autofluorescence spectra taken from the experiment itself.

Two alternatives to the reference set's stored autofluorescence spectrum:

* Control images (e.g. N2 worms with no fluorescent protein, imaged in the same
  session).  The brightest pixels of such an image are gut granules, so their mean
  spectrum is the autofluorescence spectrum under that day's conditions.  Controls
  taken with different bands are converted to each image's bands with the same
  wavelength model the reference sets use.

* Each image's own pixels.  After a first unmixing with the reference spectra, the
  brightest autofluorescence pixels that carry the least signal are taken as nearly
  pure autofluorescence, and their mean spectrum replaces the reference one.  This
  follows drift from image to image without controls, but it assumes such granule
  pixels exist; where the signal sits in or on granules it will absorb some of it
  (the angle to the reference spectrum is reported, and large changes are flagged).
"""

from __future__ import annotations

import os

import numpy as np

from .spectral import read_metadata, read_planes, unmix, spectral_angle
from .references import band_detectors

TOP_FRACTION = 0.01          # brightest pixels of a control image used
PER_IMAGE_AF_PERCENTILE = 98.0
PER_IMAGE_SIGNAL_PERCENTILE = 20.0
PER_IMAGE_MIN_PIXELS = 50
PER_IMAGE_WARN_DEG = 15.0


class ControlAutofluorescence:
    """Autofluorescence spectra measured from control images, per acquisition."""

    def __init__(self):
        self.groups = []        # dicts: bands, ranges, detector_gain, spectrum, files

    @classmethod
    def from_files(cls, paths, top_fraction: float = TOP_FRACTION):
        obj = cls()
        per = {}
        for p in paths:
            acq = read_metadata(p)
            planes = read_planes(p, acq)                         # T, Z, C, Y, X
            stack = planes.max(axis=(0, 1)) if planes.shape[0] * planes.shape[1] > 1 \
                else planes[0, 0]
            tot = stack.sum(axis=0)
            k = max(int(tot.size * top_fraction), 10)
            sel = np.argpartition(tot.ravel(), -k)[-k:]
            spec = stack.reshape(stack.shape[0], -1)[:, sel].mean(axis=1)
            spec = spec / spec.sum() if spec.sum() > 0 else spec
            key = (tuple(acq.bands), tuple(acq.band_ranges))
            g = per.setdefault(key, {"bands": tuple(acq.bands),
                                     "ranges": tuple(acq.band_ranges),
                                     "detector_gain": tuple(acq.detector_gain),
                                     "spectra": [], "files": []})
            g["spectra"].append(spec)
            g["files"].append(p)
        for g in per.values():
            s = np.mean(g.pop("spectra"), axis=0)
            g["spectrum"] = s / s.sum() if s.sum() > 0 else s
            g["model"] = None
            obj.groups.append(g)
        if not obj.groups:
            raise ValueError("no control images given")
        return obj

    def describe(self) -> str:
        parts = []
        for g in self.groups:
            parts.append(f"{len(g['files'])} control image(s) with {len(g['bands'])} bands "
                         f"({', '.join(os.path.basename(f) for f in g['files'][:4])}"
                         f"{', ...' if len(g['files']) > 4 else ''})")
        return "; ".join(parts)

    def spectrum_for(self, acq, plan, stack_used=None) -> np.ndarray:
        """Autofluorescence spectrum for the bands ``plan`` uses in an image."""
        idx = plan["band_idx"]
        img_ranges = tuple(acq.band_ranges)
        # same acquisition: the measured control spectrum itself
        for g in self.groups:
            if g["bands"] == tuple(acq.bands) and (not g["ranges"] or not img_ranges or
                                                    _close(g["ranges"], img_ranges)):
                s = np.asarray(g["spectrum"])[idx]
                return s / s.sum()
        # otherwise convert through the wavelength model
        if not img_ranges:
            raise ValueError("the control images were taken with other bands, and this "
                             "image's metadata has no band ranges to convert them with")
        for g in self.groups:
            if not g["ranges"]:
                continue
            from .spectra import SpectralModel
            if g["model"] is None:
                g["model"] = SpectralModel.fit(["autofluorescence"], [g["spectrum"]],
                                               g["ranges"], band_detectors(g["bands"]))
            m = g["model"]
            rr = [img_ranges[j] for j in idx]
            dd = [band_detectors(acq.bands)[j] for j in idx]
            if not m.covered(rr).all():
                continue
            if tuple(acq.detector_gain) == g["detector_gain"]:
                ratio = m.ratio
            elif plan.get("ratio") is not None:
                ratio = plan["ratio"]
            elif stack_used is not None:
                ratio, _ = m.fit_ratio_to_image(stack_used, rr, dd)
            else:
                ratio = m.ratio
            return m.predict(rr, dd, ratio=ratio)[0]
        raise ValueError("none of the control images covers this image's bands; take "
                         "controls with the same lambda settings")


def _close(a, b, tol=0.5):
    return len(a) == len(b) and all(abs(x[0] - y[0]) <= tol and abs(x[1] - y[1]) <= tol
                                    for x, y in zip(a, b))


def estimate_image_autofluorescence(stack: np.ndarray, refs: np.ndarray):
    """Autofluorescence spectrum from an image's own, nearly signal-free granule pixels.

    ``stack`` (n_bands, H, W) holds the bands used and ``refs`` the spectra (row 0
    autofluorescence).  Returns ``(spectrum, n_pixels, angle_to_reference_deg)`` or
    ``(None, n_pixels, nan)`` when too few suitable pixels exist.
    """
    A, _ = unmix(stack, refs)
    af = A[0]
    sig = A[1:].sum(axis=0)
    bright = af >= np.percentile(af, PER_IMAGE_AF_PERCENTILE)
    if bright.sum() < PER_IMAGE_MIN_PIXELS:
        return None, int(bright.sum()), float("nan")
    frac = sig[bright] / np.maximum(af[bright] + sig[bright], 1e-12)
    keep = frac <= np.percentile(frac, PER_IMAGE_SIGNAL_PERCENTILE)
    ys, xs = np.nonzero(bright)
    ys, xs = ys[keep], xs[keep]
    if ys.size < PER_IMAGE_MIN_PIXELS:
        return None, int(ys.size), float("nan")
    spec = stack[:, ys, xs].mean(axis=1).astype(float)
    if spec.sum() <= 0:
        return None, int(ys.size), float("nan")
    spec /= spec.sum()
    return spec, int(ys.size), spectral_angle(spec, refs[0])
