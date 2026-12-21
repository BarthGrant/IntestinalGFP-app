"""A draft Methods paragraph for a run, written from the settings and results actually
used (methods.txt and the top of report.html).  It is a draft to check and edit: the
microscope, strains and statistics chosen later in the Stats window are not known here."""

from __future__ import annotations

import os
from collections import Counter

import numpy as np

from . import __version__, APP_NAME

REPO = "https://github.com/BarthGrant/IntestinalGFP-app"


def _range(vals, fmt="{:g}") -> str:
    v = sorted({round(float(x), 4) for x in vals if x is not None and np.isfinite(float(x))})
    if not v:
        return "?"
    return fmt.format(v[0]) if len(v) == 1 else f"{fmt.format(v[0])}-{fmt.format(v[-1])}"


def methods_text(params, rows: list, psf_desc: str, excluded: "list | None" = None) -> str:
    excluded = excluded or []
    n = len(rows)
    chan = ", ".join(sorted({str(r.get("channel", "")) for r in rows if r.get("channel")})) or "signal"
    px = _range([r.get("pixel_size_nm", float("nan")) / 1000.0 for r in rows], "{:.3g}")
    nz = _range([r.get("n_z", float("nan")) for r in rows], "{:.0f}")
    dz = _range([r.get("z_step_um", float("nan")) for r in rows if (r.get("n_z") or 1) > 1], "{:.2g}")
    s = []

    # acquisition, as read from the files
    nb = _range([r.get("n_bands", float("nan")) for r in rows], "{:.0f}")
    stacks = (f"z-stacks ({nz} slices, {dz} µm apart)" if nz not in ("1", "?") else "single optical sections")
    s.append(f"Spectral (lambda) images were acquired as {stacks} with {px} µm pixels, "
             f"{nb} detection bands [microscope, objective, laser and detector settings to be added].")

    # unmixing
    chan = "GFP" if chan.lower() == "gfp" else chan
    rs_name, rs_date = os.path.splitext(os.path.basename(params.reference_set or ""))[0], ""
    try:
        from .references import ReferenceSet
        _rs = ReferenceSet.load(params.reference_set)
        rs_name, rs_date = _rs.name, _rs.date_measured
    except Exception:
        pass
    af = ("the reference autofluorescence spectrum" if params.af_source == "reference" else
          "an autofluorescence spectrum measured the same day in control animals without GFP"
          if params.af_source == "controls" else
          "each image's own autofluorescence spectrum, estimated from its granules")
    ang = _range([r.get("spectral_angle_deg", float("nan")) for r in rows], "{:.0f}")
    s.append(f"Each pixel's spectrum was unmixed into {chan} and gut autofluorescence by "
             f"non-negative least squares, using reference spectra measured in animals "
             f"expressing the GFP reporter and in animals without it (reference set "
             f"'{rs_name}'" + (f", measured {rs_date}" if rs_date else "") + f"); the "
             f"autofluorescence component used {af} (angle between the spectra {ang}°). "
             f"Isolated pixels where the unmixing blew up (more than {params.despike_z:g} "
             f"robust SD above their local median and unsupported by raw signal) were "
             f"replaced by the local median.")
    _ = psf_desc
    if nz not in ("1", "?"):
        proj = {"max": "maximum-intensity projections", "sum": "sum projections",
                "slice": "a single optical section chosen for each image (by default the "
                         "sharpest)"}.get(params.z_projection, params.z_projection)
        s.append(f"Measurements were made on {proj} of the unmixed {chan} images.")

    # outline
    how = Counter(str(r.get("outline_how") or "drawn by hand") for r in rows)
    if set(how) <= {"drawn by hand", "re-used from an earlier run"}:
        o = "The cell or tissue of interest was outlined by hand in each image."
    else:
        auto = how.get("automatic, accepted unchanged", 0) + how.get("automatic, corrected by hand", 0)
        o = (f"The cell body was outlined in each image: {auto} of {n} outlines were proposed "
             f"automatically (background-flattened image, structures thinner than "
             f"{params.auto_outline_width_um:g} µm removed by grey-scale opening, local "
             f"triangle threshold around the brightest cell body) and checked by eye "
             f"({how.get('automatic, corrected by hand', 0)} corrected by hand)"
             + ("." if auto >= n else "; the others were drawn by hand."))
    if params.exclude_granules:
        o += (f" Autofluorescent gut granules, detected in the unmixed autofluorescence image "
              f"(median + {params.granule_k_sigma:g} robust SD, dilated by "
              f"{params.granule_dilate_um:g} µm), were excluded from the outlined area.")
    if getattr(params, "blind_review", False):
        o += (" Outlines, puncta thresholds and exclusions were decided blind to condition: "
              "the images were presented in random order without their names or conditions.")
    s.append(o)

    # puncta
    clf = sum(1 for r in rows if r.get("puncta_method") == "classifier")
    manual = sum(1 for r in rows if r.get("threshold_mode") not in (None, "auto")
                 and r.get("puncta_method") != "classifier")
    p = ""
    if params.background_radius_um:
        p += (f"Local background was subtracted (radius {params.background_radius_um:g} µm). ")
    p += (f"Puncta were segmented inside the outline at the median + "
          f"{params.puncta_k_sigma:g} × robust SD (1.4826 × median absolute deviation) of "
          f"the outlined pixels, after Gaussian smoothing ({params.puncta_smooth_px:g} pixel), "
          f"split by marker-controlled watershed and kept if at least "
          f"{params.puncta_min_area_um2:g} µm²")
    if manual:
        p += f"; for {manual} of {n} images the threshold was adjusted by eye"
    if clf:
        p += (f"; for {clf} of {n} images puncta were instead classified with a random-forest "
              f"pixel classifier trained on hand-painted examples")
    s.append(p + ".")
    s.append("For each image the number of puncta per 100 µm² of outlined area, punctum "
             "area and intensity, the fraction of the signal in puncta and the mean signal "
             "in the outline were recorded.")

    # exclusions
    if excluded:
        why = Counter(e.get("reason", "") for e in excluded)
        k = len(excluded)
        s.append(f"{k} image{' was' if k == 1 else 's were'} excluded before measurement ("
                 + "; ".join(f"{k}: {v}" for k, v in why.items()) + ").")

    # n and statistics
    conds = Counter(str(r.get("condition") or "ungrouped") for r in rows)
    s.append("Images per condition: " + ", ".join(f"{c} n = {k}" for c, k in conds.items())
             + " [state whether each image is a different animal].")
    if len(conds) == 2:
        s.append("The two conditions were compared with a two-sided Mann-Whitney U test "
                 "[edit if a different test was chosen in the Stats window].")
    elif len(conds) > 2:
        s.append("Conditions were compared with a Kruskal-Wallis test followed by Dunn's "
                 "tests with Holm correction [edit if a different test was chosen in the Stats "
                 "window].")
    s.append(f"Analysis used {APP_NAME} version {__version__} ({REPO}).")
    return " ".join(s)
