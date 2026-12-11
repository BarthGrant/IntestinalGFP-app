"""Tubule/network shape factors for the unmixed GFP signal inside the intestine ROI.

The four metrics are computed from a skeletonised binary mask of GFP-positive
structure:

    tubule_length_per_area   total skeleton length per unit ROI area (um / um^2)
    mean_branch_length       mean length of skeleton branches (um)
    junctions_per_um         skeleton branch points per um of tubule
    tubularity_index         fraction of GFP-positive area that is elongated
                             rather than blob-like, 0 (all puncta) to 1 (all tubule)

IMPORTANT INTERPRETATION NOTE
-----------------------------
These metrics assume the signal forms a connected network.  For a signal that is
genuinely punctate - isolated objects a few pixels across - a skeleton degenerates to
one point or a short spur per object, and the branch/junction statistics then describe
the segmentation rather than the biology.  ``stability_scan`` exists to make that
failure visible: if a metric swings widely as the detection threshold is varied, it is
not measuring a stable property of the sample.  Always read the stability output before
reporting these numbers.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.measure import label as cc_label, regionprops

from .core import remove_small

# 8-connected neighbour count kernel
_K = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)


def gfp_structure_mask(gfp: np.ndarray, roi: np.ndarray, pixel_size_nm: float,
                       k_sigma: float = 2.5, min_area_um2: float = 0.078,
                       smooth_px: float = 1.0) -> np.ndarray:
    """Binary mask of GFP-positive structure inside the ROI.

    Uses the same per-ROI robust-statistics threshold as puncta detection so that
    shape factors and puncta metrics describe the same objects.
    """
    px_um = pixel_size_nm / 1000.0
    vals = gfp[roi]
    if vals.size == 0:
        return np.zeros(gfp.shape, bool)
    med = float(np.median(vals))
    sig = float(np.median(np.abs(vals - med)) * 1.4826)
    sm = ndi.gaussian_filter(gfp, smooth_px) if smooth_px else gfp
    m = (sm > med + k_sigma * sig) & roi
    return remove_small(m, max(int(min_area_um2 / (px_um ** 2)), 1))


def _skeleton_stats(skel: np.ndarray, px_um: float) -> dict:
    """Length, branch and junction statistics of a binary skeleton.

    Length is estimated by weighting each skeleton pixel's step to its neighbours:
    orthogonal steps count 1 px, diagonal steps sqrt(2) px, each shared between the
    two pixels it joins.
    """
    if not skel.any():
        return dict(length_um=0.0, n_branches=0, n_junctions=0,
                    mean_branch_length_um=float("nan"))

    s = skel.astype(np.uint8)
    orth = (ndi.convolve(s, np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.uint8),
                         mode="constant") * s)
    diag = (ndi.convolve(s, np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]], np.uint8),
                         mode="constant") * s)
    length_px = 0.5 * (orth.sum() + np.sqrt(2.0) * diag.sum())
    length_um = float(length_px * px_um)

    nb = ndi.convolve(s, _K, mode="constant") * s
    junctions = int(((nb >= 3) & skel).sum())
    # collapse adjacent junction pixels into single nodes
    if junctions:
        jl = cc_label((nb >= 3) & skel, connectivity=2)
        junctions = int(jl.max())

    # branches = connected skeleton segments once junction pixels are removed
    seg = skel & ~(nb >= 3)
    sl = cc_label(seg, connectivity=2)
    n_branches = int(sl.max())
    if n_branches:
        sizes = np.bincount(sl.ravel())[1:]
        mean_branch_length_um = float(np.mean(sizes) * px_um)
    else:
        mean_branch_length_um = float("nan")

    return dict(length_um=length_um, n_branches=n_branches, n_junctions=junctions,
                mean_branch_length_um=mean_branch_length_um)


def tubularity_index(mask: np.ndarray, pixel_size_nm: float,
                     elongation_min: float = 2.5,
                     min_length_um: float = 0.5) -> float:
    """Fraction of GFP-positive area belonging to elongated objects.

    An object counts as tubular when its major:minor axis ratio exceeds
    ``elongation_min`` and its major axis exceeds ``min_length_um``.  Returns NaN if
    there is no GFP-positive area.
    """
    px_um = pixel_size_nm / 1000.0
    lbl = cc_label(mask, connectivity=2)
    if lbl.max() == 0:
        return float("nan")
    tot = 0.0
    tub = 0.0
    for r in regionprops(lbl):
        tot += r.area
        minor = r.axis_minor_length if r.axis_minor_length > 0 else 1e-9
        if (r.axis_major_length / minor) >= elongation_min and \
           (r.axis_major_length * px_um) >= min_length_um:
            tub += r.area
    return float(tub / tot) if tot else float("nan")


def shape_factors(gfp: np.ndarray, roi: np.ndarray, pixel_size_nm: float,
                  k_sigma: float = 2.5, min_area_um2: float = 0.078,
                  smooth_px: float = 1.0, mask: "np.ndarray | None" = None) -> dict:
    """Compute all four shape factors for one image.  ``mask`` (e.g. a classifier's
    puncta mask) replaces the thresholded GFP structure mask when given."""
    px_um = pixel_size_nm / 1000.0
    m = (np.asarray(mask, bool) & roi if mask is not None else
         gfp_structure_mask(gfp, roi, pixel_size_nm, k_sigma, min_area_um2, smooth_px))
    roi_area_um2 = float(roi.sum() * px_um ** 2)
    if not m.any() or roi_area_um2 == 0:
        return dict(tubule_length_per_area=float("nan"), mean_branch_length_um=float("nan"),
                    junctions_per_um=float("nan"), tubularity_index=float("nan"),
                    skeleton_length_um=0.0, n_branches=0, n_junctions=0,
                    structure_area_um2=0.0)
    skel = skeletonize(m)
    st = _skeleton_stats(skel, px_um)
    return dict(
        tubule_length_per_area=st["length_um"] / roi_area_um2,
        mean_branch_length_um=st["mean_branch_length_um"],
        junctions_per_um=(st["n_junctions"] / st["length_um"]) if st["length_um"] > 0 else float("nan"),
        tubularity_index=tubularity_index(m, pixel_size_nm),
        skeleton_length_um=st["length_um"], n_branches=st["n_branches"],
        n_junctions=st["n_junctions"],
        structure_area_um2=float(m.sum() * px_um ** 2))


def stability_scan(gfp: np.ndarray, roi: np.ndarray, pixel_size_nm: float,
                   k_values=(2.0, 2.25, 2.5, 2.75, 3.0, 3.5),
                   min_area_um2: float = 0.078, smooth_px: float = 1.0) -> dict:
    """Recompute the shape factors across detection thresholds.

    Returns ``{metric: {'values': [...], 'cv': float}}`` plus the ``k_values`` used.
    A coefficient of variation above ~0.2 means the metric is threshold-driven and
    should not be reported as a property of the sample.
    """
    metrics = ("tubule_length_per_area", "mean_branch_length_um",
               "junctions_per_um", "tubularity_index")
    rows = [shape_factors(gfp, roi, pixel_size_nm, k, min_area_um2, smooth_px)
            for k in k_values]
    out = {"k_values": list(k_values)}
    for mname in metrics:
        v = np.array([r[mname] for r in rows], float)
        finite = v[np.isfinite(v)]
        mu = float(np.mean(finite)) if finite.size else float("nan")
        cv = float(np.std(finite) / abs(mu)) if finite.size and mu not in (0.0,) else float("nan")
        out[mname] = {"values": [float(x) for x in v], "cv": cv}
    return out
