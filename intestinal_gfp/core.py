"""Core analysis for intestinal endosomal GFP quantification from spectral CZI images.

Nothing in this module is specific to any particular GFP-tagged protein: the reporter
is whatever the user's GFP reference spectrum describes.  Channel wavelengths, pixel
size and acquisition settings are always read from the CZI metadata, never assumed.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import czifile
from scipy.optimize import nnls
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import disk, closing, dilation, h_maxima
from skimage.segmentation import watershed
from skimage.measure import regionprops_table

BAND_RE = re.compile(r"^(\d+)-Ch(\d+)$")


def remove_small(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Drop connected components smaller than ``min_px`` pixels.

    Implemented directly rather than via ``skimage.morphology.remove_small_objects``,
    whose parameter name and boundary semantics have changed across versions; this
    keeps behaviour identical wherever the app is installed.
    """
    if min_px <= 1 or not mask.any():
        return mask
    lbl, n = ndi.label(mask, structure=np.ones((3, 3), int))
    if n == 0:
        return mask
    counts = np.bincount(lbl.ravel())
    keep = counts >= min_px
    keep[0] = False
    return keep[lbl]


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #

@dataclass
class Acquisition:
    """Acquisition settings read from CZI metadata."""
    bands: tuple = ()             # ('500-Ch1', '500-Ch2', ...) in stored order
    components: tuple = ()        # non-band channels (e.g. ZEN unmixed components)
    wavelengths_nm: tuple = ()    # lambda-scan step per band
    detectors: tuple = ()         # detector id per band
    pixel_size_nm: float = float("nan")
    bit_depth: Any = None
    laser_nm: tuple = ()
    attenuation: tuple = ()
    detector_gain: tuple = ()
    digital_gain: tuple = ()
    pinhole_um: tuple = ()
    pinhole_airy: tuple = ()
    dwell_us: tuple = ()
    average_frames: Any = None
    magnification: Any = None
    numerical_aperture: Any = None
    date: str = ""
    shape: tuple = ()
    band_ranges: tuple = ()       # (start_nm, end_nm) detection range per band, if recorded
    n_z: int = 1                  # z-slices
    n_t: int = 1                  # time points

    def to_dict(self) -> dict:
        return asdict(self)

    # --- comparison used by the reference-library match check ---------------- #
    CRITICAL = ("bands",)
    ADVISORY = ("pixel_size_nm", "bit_depth", "laser_nm", "attenuation",
                "detector_gain", "digital_gain", "pinhole_airy", "dwell_us",
                "average_frames", "magnification", "numerical_aperture")

    def diff(self, other: "Acquisition") -> dict:
        """Return {field: (mine, theirs)} for every field that differs."""
        out = {}
        for f in self.CRITICAL + self.ADVISORY:
            a, b = getattr(self, f), getattr(other, f)
            if isinstance(a, float) and isinstance(b, float):
                if not (np.isnan(a) and np.isnan(b)) and not np.isclose(a, b, rtol=1e-6):
                    out[f] = (a, b)
            elif a != b:
                out[f] = (a, b)
        return out


def _uniq(root, tag, cast=None, exclude=("0", "None", "")):
    vals = []
    for e in root.iter(tag):
        t = (e.text or "").strip()
        if not t or t in exclude:
            continue
        if cast is not None:
            try:
                t = cast(t)
            except (TypeError, ValueError):
                pass
        if t not in vals:
            vals.append(t)
    return tuple(vals)


def read_metadata(path: str) -> Acquisition:
    """Read acquisition settings from a CZI file's embedded XML."""
    cz = czifile.CziFile(path)
    root = ET.fromstring(cz.metadata())

    names = []
    for c in root.iter("Channel"):
        n = c.attrib.get("Name")
        if n and n not in names:
            names.append(n)
    bands = tuple(n for n in names if BAND_RE.match(n))
    comps = tuple(n for n in names if not BAND_RE.match(n))

    # each band's detection range, e.g. 400-537.5 (Ch1) and 537.5-650 (Ch2)
    ranges = {}
    for c in root.iter("Channel"):
        n = c.attrib.get("Name")
        r = c.find(".//DetectionWavelength/Ranges")
        if n and n not in ranges and r is not None and r.text:
            try:
                a, b = (float(x) for x in r.text.strip().split(",")[0].split("-")[:2])
                ranges[n] = (a, b)
            except ValueError:
                pass
    band_ranges = (tuple(ranges[b] for b in bands)
                   if bands and all(b in ranges for b in bands) else ())

    sizes = {}
    for ax in ("Z", "T"):
        for e in root.iter(f"Size{ax}"):
            try:
                sizes[ax] = max(sizes.get(ax, 1), int(e.text))
            except (TypeError, ValueError):
                pass

    scaling = {}
    for e in root.iter("Distance"):
        if e.attrib.get("Id") in ("X", "Y"):
            v = e.find("Value")
            if v is not None:
                scaling[e.attrib["Id"]] = float(v.text)

    return Acquisition(
        bands=bands,
        components=comps,
        wavelengths_nm=tuple(int(BAND_RE.match(b).group(1)) for b in bands),
        detectors=tuple(int(BAND_RE.match(b).group(2)) for b in bands),
        pixel_size_nm=round(scaling.get("X", float("nan")) * 1e9, 4),
        bit_depth=_uniq(root, "ComponentBitCount"),
        laser_nm=_uniq(root, "Wavelength"),
        attenuation=tuple(round(x, 4) for x in _uniq(root, "Attenuation", float)),
        detector_gain=tuple(round(x, 1) for x in _uniq(root, "DetectorGain", float)),
        digital_gain=tuple(round(x, 2) for x in _uniq(root, "DigitalGain", float)),
        pinhole_um=tuple(round(x, 2) for x in _uniq(root, "PinholeSize", float)),
        pinhole_airy=tuple(round(x, 3) for x in _uniq(root, "PinholeSizeAiry", float)),
        dwell_us=tuple(round(x, 3) for x in _uniq(root, "PixelDwellTime", float)),
        average_frames=_uniq(root, "AverageFrame"),
        magnification=_uniq(root, "NominalMagnification"),
        numerical_aperture=_uniq(root, "LensNA"),
        date=(_uniq(root, "CreationDate") or ("",))[0][:10],
        # czifile exposes the array shape under different names across versions
        shape=tuple(getattr(cz, "shape", None) or getattr(cz, "_shape", None) or ()),
        band_ranges=band_ranges,
        n_z=sizes.get("Z", 1),
        n_t=sizes.get("T", 1),
    )


def read_planes(path: str, acq: "Acquisition | None" = None) -> np.ndarray:
    """Return the raw lambda data as (n_t, n_z, n_bands, H, W) float32.

    Single-plane images come back with n_t = n_z = 1.  ZEN *_Unmixing.czi files
    prepend unmixed component planes before the raw bands; those are skipped.
    """
    acq = acq or read_metadata(path)
    cz = czifile.CziFile(path)
    arr = np.asarray(cz.asarray()).astype(np.float32)
    dims = None
    try:                                     # czifile 2025+: named dimensions
        img = next(iter(cz.scenes.values()))
        dims = tuple(img.dims)
    except Exception:
        ax = getattr(cz, "axes", None)
        if ax:
            dims = tuple(ax)
    if dims is None or len(dims) != arr.ndim:
        sq = np.squeeze(arr)
        if sq.ndim == 3:
            arr, dims = sq, ("C", "Y", "X")
        else:
            raise ValueError(f"{path}: cannot tell the image dimensions (shape {arr.shape})")
    arr = to_tzcyx(arr, dims, path)
    n_band, n_comp = len(acq.bands), len(acq.components)
    nc = arr.shape[2]
    if nc == n_band:
        return arr
    if nc == n_band + n_comp:
        return arr[:, :, n_comp:]
    if n_comp and nc == n_comp:
        raise ValueError(
            f"{path}: this file stores only the {n_comp} unmixed component planes "
            f"({', '.join(acq.components)}), not the raw lambda stack. "
            f"Point the analysis at the matching raw CZI instead.")
    raise ValueError(
        f"{path}: {nc} planes does not match {n_band} bands "
        f"(+{n_comp} components) named in metadata")


def to_tzcyx(arr: np.ndarray, dims, path: str = "") -> np.ndarray:
    """Rearrange an array with named dimensions into (T, Z, C, Y, X); dimensions that
    are missing get size 1, and any other dimension must have size 1."""
    dims = list(dims)
    for i, d in enumerate(dims):
        if d not in ("T", "Z", "C", "Y", "X") and arr.shape[i] != 1:
            raise ValueError(f"{path}: dimension {d} has {arr.shape[i]} entries; "
                             f"only z-stacks and time series are supported")
    extra = [i for i, d in enumerate(dims) if d not in ("T", "Z", "C", "Y", "X")]
    if extra:
        arr = np.squeeze(arr, axis=tuple(extra))
        dims = [d for d in dims if d in ("T", "Z", "C", "Y", "X")]
    for d in ("T", "Z", "C", "Y", "X"):
        if d not in dims:
            arr = arr[None]
            dims = [d] + dims
    return arr.transpose([dims.index(d) for d in ("T", "Z", "C", "Y", "X")])


def read_spectral_stack(path: str, acq: "Acquisition | None" = None) -> np.ndarray:
    """Return the raw lambda stack of a single-plane image as (n_bands, H, W) float32.

    ZEN *_Unmixing.czi files prepend unmixed component planes before the raw bands;
    those are skipped so the returned array always corresponds 1:1 with ``acq.bands``.
    For z-stacks and time series use ``read_planes``.
    """
    acq = acq or read_metadata(path)
    arr = np.squeeze(czifile.CziFile(path).asarray()).astype(np.float32)
    if arr.ndim != 3:
        planes = read_planes(path, acq)
        if planes.shape[0] * planes.shape[1] == 1:
            return planes[0, 0]
        raise ValueError(f"{path}: this is a z-stack or time series "
                         f"({planes.shape[0]} time points x {planes.shape[1]} slices); "
                         f"a single plane was expected here")
    n_band, n_comp = len(acq.bands), len(acq.components)
    if arr.shape[0] == n_band:
        return arr
    if arr.shape[0] == n_band + n_comp:
        return arr[n_comp:]
    if n_comp and arr.shape[0] == n_comp:
        raise ValueError(
            f"{path}: this file stores only the {n_comp} unmixed component planes "
            f"({', '.join(acq.components)}), not the raw lambda stack. "
            f"Point the analysis at the matching raw CZI instead.")
    raise ValueError(
        f"{path}: {arr.shape[0]} planes does not match {n_band} bands "
        f"(+{n_comp} components) named in metadata")


def read_components(path: str, acq: "Acquisition | None" = None) -> dict:
    """Return {component_name: image} for a ZEN-unmixed CZI (empty for raw files)."""
    acq = acq or read_metadata(path)
    if not acq.components:
        return {}
    arr = np.squeeze(czifile.CziFile(path).asarray()).astype(np.float32)
    if arr.ndim != 3 or arr.shape[0] < len(acq.components):
        raise ValueError(f"{path}: cannot read {len(acq.components)} components "
                         f"from an array of shape {arr.shape}")
    return {n: arr[i] for i, n in enumerate(acq.components)}


# --------------------------------------------------------------------------- #
# Unmixing
# --------------------------------------------------------------------------- #

def unmix(stack: np.ndarray, refs: np.ndarray, nonneg: bool = True):
    """Least-squares spectral unmixing.

    Parameters
    ----------
    stack : (n_bands, H, W)
    refs  : (n_components, n_bands) reference spectra
    nonneg: constrain abundances to >= 0 (recommended; ZEN does the same)

    Returns
    -------
    abundances : (n_components, H, W)
    residual   : (H, W) L2 norm of the unexplained part of each pixel's spectrum
    """
    if stack.shape[0] != refs.shape[1]:
        raise ValueError(f"stack has {stack.shape[0]} bands, references have {refs.shape[1]}")
    n_comp, n_band = refs.shape
    H, W = stack.shape[1:]
    X = stack.reshape(n_band, -1)

    if nonneg and n_comp == 2:
        # Exact vectorised non-negative least squares for two components.
        # Active-set logic is trivial in 2-D: solve unconstrained; wherever a
        # coefficient is negative, clamp it to zero and solve the remaining 1-D
        # problem.  This is identical to nnls() but runs on whole images at once.
        r0, r1 = refs[0].astype(np.float64), refs[1].astype(np.float64)
        a00, a01, a11 = r0 @ r0, r0 @ r1, r1 @ r1
        b0, b1 = r0 @ X, r1 @ X
        det = a00 * a11 - a01 * a01
        if abs(det) < 1e-12:
            raise ValueError("reference spectra are collinear; cannot unmix")
        x0 = (a11 * b0 - a01 * b1) / det
        x1 = (a00 * b1 - a01 * b0) / det
        neg0, neg1 = x0 < 0, x1 < 0
        if neg0.any():
            x0 = np.where(neg0, 0.0, x0)
            x1 = np.where(neg0, np.maximum(b1 / a11, 0.0), x1)
        if neg1.any():
            x1 = np.where(neg1, 0.0, x1)
            x0 = np.where(neg1, np.maximum(b0 / a00, 0.0), x0)
        A = np.stack([x0, x1]).astype(np.float32)
    elif nonneg:
        from .spectra import nnls_pixels      # exact, vectorised for up to 5 components
        A = nnls_pixels(X, refs)
    else:
        A = np.linalg.lstsq(refs.T, X, rcond=None)[0].astype(np.float32)

    resid = np.linalg.norm(X - refs.T @ A, axis=0)
    return A.reshape(n_comp, H, W), resid.reshape(H, W)


def spectral_angle(a, b) -> float:
    """Angle between two spectra, in degrees."""
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    c = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def condition_number(refs: np.ndarray) -> float:
    """Condition number of the unmixing problem, with references unit-normalised so
    the value reflects shape separability rather than relative brightness."""
    U = np.stack([r / np.linalg.norm(r) for r in np.asarray(refs, float)])
    return float(np.linalg.cond(U.T))


# --------------------------------------------------------------------------- #
# Image conditioning
# --------------------------------------------------------------------------- #

def despike(img: np.ndarray, raw_total: "np.ndarray | None" = None,
            z: float = 12.0, size: int = 5):
    """Replace isolated unmixing blow-up pixels with a local median.

    Least-squares unmixing can drive a component to a very large value at pixels where
    the measured spectrum is near zero but ill-conditioned.  Such pixels are isolated,
    extreme and unsupported by raw signal.  Returns (image, n_replaced).
    """
    med = ndi.median_filter(img, size=size)
    resid = img - med
    s = np.median(np.abs(resid - np.median(resid))) * 1.4826
    if s <= 0:
        return img, 0
    bad = resid > z * s
    if raw_total is not None:
        bad &= raw_total <= np.percentile(raw_total, 50)
    out = img.copy()
    out[bad] = med[bad]
    return out, int(bad.sum())


# --------------------------------------------------------------------------- #
# Intestine ROI
# --------------------------------------------------------------------------- #

def intestine_smooth(autofluor: np.ndarray, pixel_size_nm: float,
                     smooth_um: float = 2.0) -> np.ndarray:
    """The smoothed autofluorescence image the intestine threshold is applied to."""
    px_um = pixel_size_nm / 1000.0
    return ndi.gaussian_filter(autofluor, max(smooth_um / px_um, 0.5))


def intestine_mask_at(smoothed: np.ndarray, threshold: float, pixel_size_nm: float,
                      close_um: float = 1.0, dilate_um: float = 1.2,
                      min_area_um2: float = 40.0, keep_largest: bool = False) -> np.ndarray:
    """Intestine mask from a smoothed autofluorescence image and a given threshold."""
    px_um = pixel_size_nm / 1000.0
    m = smoothed > threshold
    m = closing(m, disk(max(int(round(close_um / px_um)), 1)))
    m = ndi.binary_fill_holes(m)
    m = remove_small(m, int(min_area_um2 / (px_um ** 2)))
    if keep_largest:
        lbl, n = ndi.label(m)
        if n > 1:
            sizes = ndi.sum(m, lbl, range(1, n + 1))
            m = lbl == (int(np.argmax(sizes)) + 1)
    m = dilation(m, disk(max(int(round(dilate_um / px_um)), 1)))
    return m.astype(bool)


def intestine_mask(autofluor: np.ndarray, pixel_size_nm: float,
                   smooth_um: float = 2.0, close_um: float = 1.0,
                   dilate_um: float = 1.2, min_area_um2: float = 40.0,
                   keep_largest: bool = False, threshold: "float | None" = None):
    """Segment the intestine from the unmixed autofluorescence component.

    Gut-granule autofluorescence is intestine-specific, so the autofluorescence
    component is itself an intestine marker.  The threshold is Otsu's on the smoothed
    image unless one is given (set by hand).  Returns (mask, smoothed, threshold).
    """
    sm = intestine_smooth(autofluor, pixel_size_nm, smooth_um)
    thr = float(threshold_otsu(sm)) if threshold is None else float(threshold)
    m = intestine_mask_at(sm, thr, pixel_size_nm, close_um, dilate_um, min_area_um2,
                          keep_largest)
    return m, sm, thr


# --------------------------------------------------------------------------- #
# Puncta
# --------------------------------------------------------------------------- #

def roi_robust_stats(gfp: np.ndarray, mask: np.ndarray):
    """Median and robust SD (1.4826 x MAD) of GFP inside the ROI."""
    vals = gfp[mask]
    if vals.size == 0:
        return float("nan"), float("nan")
    med = float(np.median(vals))
    return med, float(np.median(np.abs(vals - med)) * 1.4826)


def segment_puncta(gfp: np.ndarray, mask: np.ndarray, pixel_size_nm: float,
                   k_sigma: float = 2.5, min_area_um2: float = 0.078,
                   smooth_px: float = 1.0, threshold: "float | None" = None,
                   upper: "float | None" = None):
    """Detect puncta inside the ROI at median + k * robust sigma of ROI pixels,
    or at a given threshold (set by hand).  ``upper`` is an optional upper limit, as
    in MetaMorph's inclusive threshold: only pixels between the two limits count, and
    pixels brighter than ``upper`` are left out.  With an upper limit the objects are
    the connected patches of selected pixels, as MetaMorph counts them: removing bright
    pixels hollows bright puncta into rings, which watershed splitting would shatter."""
    px_um = pixel_size_nm / 1000.0
    vals = gfp[mask]
    if vals.size == 0:
        return np.zeros(gfp.shape, np.int32), 0.0
    med, sig = roi_robust_stats(gfp, mask)
    thr = med + k_sigma * sig if threshold is None else float(threshold)
    sm = ndi.gaussian_filter(gfp, smooth_px) if smooth_px else gfp
    fg = (sm > thr) & mask
    if upper is not None:
        fg &= sm <= float(upper)
    min_px = max(int(min_area_um2 / (px_um ** 2)), 1)
    fg = remove_small(fg, min_px)
    if upper is not None:
        lbl, _ = ndi.label(fg)
        return lbl.astype(np.int32), thr
    seeds = h_maxima(np.where(fg, sm, 0), max(sig, 1e-6))
    markers, _ = ndi.label(seeds)
    lbl = watershed(-sm, markers, mask=fg)
    # drop undersized objects, then relabel consecutively
    if lbl.max():
        counts = np.bincount(lbl.ravel())
        small = np.flatnonzero(counts < min_px)
        if small.size:
            lbl[np.isin(lbl, small)] = 0
        uniq = np.unique(lbl)
        remap = np.zeros(lbl.max() + 1, np.int32)
        remap[uniq[uniq > 0]] = np.arange(1, (uniq > 0).sum() + 1)
        lbl = remap[lbl]
    return lbl.astype(np.int32), thr


def measure_puncta(label_img: np.ndarray, intensity: np.ndarray,
                   pixel_size_nm: float) -> dict:
    """Per-object measurements; returns a dict of equal-length arrays."""
    keys = ("area_um2", "mean_intensity", "integrated_intensity", "max_intensity")
    if label_img.max() == 0:
        return {k: np.array([]) for k in keys}
    px_um2 = (pixel_size_nm / 1000.0) ** 2
    t = regionprops_table(label_img, intensity_image=intensity,
                          properties=("area", "intensity_mean", "intensity_max"))
    return dict(area_um2=t["area"] * px_um2,
                mean_intensity=t["intensity_mean"],
                integrated_intensity=t["intensity_mean"] * t["area"],
                max_intensity=t["intensity_max"])


def subtract_background(img: np.ndarray, radius_um: float, pixel_size_nm: float) -> np.ndarray:
    """Remove slowly varying background, like a rolling-ball / top-hat filter.

    The background is a grey-level opening with a square of side 2r+1 (r = radius in
    pixels), smoothed with a Gaussian of r/2 so it carries no blocky edges, and is
    subtracted; negative values are set to 0.  Structures narrower than about 2r are
    kept; broad, uneven intestinal background is removed.  ``radius_um <= 0`` returns
    the image unchanged.
    """
    if not radius_um or radius_um <= 0:
        return img
    r = max(int(round(radius_um * 1000.0 / pixel_size_nm)), 1)
    bg = ndi.grey_opening(img, size=(2 * r + 1, 2 * r + 1))
    bg = ndi.gaussian_filter(bg, r / 2.0)
    return np.clip(img - bg, 0, None).astype(img.dtype, copy=False)
