"""Per-image analysis: read a spectral (lambda) CZI, unmix it into GFP and gut
autofluorescence, project z-stacks (or take one slice), and measure puncta inside a
hand-drawn tissue outline.

``prepare_unit`` does everything up to segmentation (reading, unmixing, projection);
``finish_image`` measures with the outline and thresholds chosen in the review window
(or re-used from an earlier run).
"""

from __future__ import annotations

import datetime as _dt
import os
import time
from types import SimpleNamespace

import numpy as np
import tifffile
from scipy import ndimage as ndi

from . import __version__, APP_NAME
from .core import measure_puncta, remove_small, roi_robust_stats, segment_puncta, subtract_background
from .shape import shape_factors, stability_scan
from .units import Unit


from .params import Params  # noqa: E402  (re-exported)

UNMIX_DIR = "unmixed"         # in the results folder: the unmixed stacks, for figures
DECON_DIR = UNMIX_DIR         # (name kept for the batch code)


def safe_name(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in name).strip("_")


# --------------------------------------------------------------------------- #
# the reference spectra for a run

class UnmixProvider:
    """The reference set (and, if chosen, the control-image autofluorescence) for a
    run, with a record of what was used."""

    def __init__(self, params: Params, on_warning=None):
        from .references import ReferenceSet
        self.p = params
        self.warn = on_warning or (lambda m: None)
        if not params.reference_set or not os.path.exists(params.reference_set):
            raise ValueError("no reference set chosen (step 2): the GFP and "
                             "autofluorescence spectra are needed to unmix the images")
        self.refset = ReferenceSet.load(params.reference_set)
        for w in self.refset.check_quality(params.angle_warn_deg, params.stale_days):
            self.warn(f"reference set '{self.refset.name}': {w}")
        self.controls = None
        if params.af_source == "controls":
            if not params.af_control_files:
                raise ValueError("autofluorescence from control images was chosen, but no "
                                 "control images were given (step 2)")
            from .autofluor import ControlAutofluorescence
            self.controls = ControlAutofluorescence.from_files(params.af_control_files)
        self.analysed = params.analysed_component or self.refset.signal_name
        if self.analysed not in self.refset.component_names:
            raise ValueError(f"component '{self.analysed}' is not in reference set "
                             f"'{self.refset.name}' ({', '.join(self.refset.component_names)})")

    def describe(self) -> str:
        r = self.refset
        af = {"reference": "the reference set's autofluorescence spectrum",
              "controls": "autofluorescence measured in control images ("
                          + (self.controls.describe() if self.controls else "") + ")",
              "per_image": "each image's own autofluorescence spectrum, estimated from "
                           "its granules"}.get(self.p.af_source, self.p.af_source)
        return (f"reference set '{r.name}' ({', '.join(r.component_names)}; measured "
                f"{r.date_measured or 'on a date not recorded'}; spectral angle "
                f"{r.angle_deg:.1f}°); autofluorescence spectrum: {af}; measured "
                f"component: {self.analysed}")


# backwards-compatible name used by the batch code
PSFProvider = UnmixProvider


# --------------------------------------------------------------------------- #

def unit_stem(unit: Unit, with_folder: bool = False) -> str:
    """File-name stem for a unit's outputs; ``with_folder`` prefixes the folder name,
    used when two units in a run share a name."""
    lab = os.path.splitext(unit.label)[0]
    if with_folder:
        lab = os.path.basename(os.path.dirname(os.path.abspath(unit.source))) + "_" + lab
    return safe_name(lab)


def _save_stack(folder: str, stem: str, what: str, arr: np.ndarray, px_um: float,
                dz_um, record: dict) -> str:
    """A calibrated 32-bit TIFF (opens in FIJI with its pixel size and z step) and a
    .json saying how it was made."""
    import json
    os.makedirs(folder, exist_ok=True)
    base = os.path.join(folder, f"{stem}_{what}")
    tmp = base + ".part.tif"
    _imwrite(tmp, np.asarray(arr, np.float32), px_um, dz_um)
    os.replace(tmp, base + ".tif")
    with open(base + ".json", "w") as fh:
        json.dump(record, fh, indent=1, default=float)
    return base + ".tif"


def _unmix_stack(planes: np.ndarray, refs: np.ndarray, progress=None):
    """Unmix every slice: components (Z, n_comp, Y, X), residual (Z, Y, X)."""
    from .spectral import unmix
    comps, resid = [], []
    for z in range(planes.shape[0]):
        c, r = unmix(planes[z], refs)
        comps.append(c)
        resid.append(r)
        if progress:
            try:
                progress(z + 1, planes.shape[0])
            except Exception:
                pass
    return np.stack(comps), np.stack(resid)


def prepare_unit(unit: Unit, params: Params, prov: UnmixProvider, on_warning=None,
                 progress=None, decon_dir: "str | None" = None, stem: "str | None" = None) -> list:
    """Read and unmix one spectral image, and project it (or pick its sharpest slice).
    Returns a list with one 'prep' dict."""
    from .references import ReferenceError
    from .spectral import condition_number, despike
    from .references import min_pairwise_angle
    label = unit.label
    warn = on_warning or (lambda m: None)
    st = unit.stack
    acq = st.acq
    for n in st.notes:
        warn(f"{label}: {n}")
    refset = prov.refset
    chk = refset.check_image(acq, strict=params.strict_settings_match)
    if chk["refuse"]:
        raise ValueError(chk["reason"])
    for w in chk["warnings"]:
        warn(f"{label}: {w}")
    if refset.learn_ranges(acq, os.path.basename(st.path)):
        warn(f"reference set '{refset.name}' did not record its band wavelength ranges; "
             f"taken from this image, which has the same bands")
    planes = st.load()                                    # (Z, bands, Y, X)
    n_z = planes.shape[0]
    k = int(np.argmax(planes.reshape(n_z, -1).sum(axis=1))) if n_z > 1 else 0
    try:
        plan = refset.plan(acq, stack=planes[k], min_extra_bands=params.min_extra_bands)
    except ReferenceError as exc:
        raise ValueError(str(exc))
    for w in plan["warnings"]:
        warn(f"{label}: {w}")
    idx, names = plan["band_idx"], list(plan["names"])
    refs = np.array(plan["refs"], float)

    af_note = "reference set"
    if params.af_source == "controls":
        refs[0] = prov.controls.spectrum_for(acq, plan, planes[k][idx])
        af_note = "control images"
    elif params.af_source == "per_image":
        from .autofluor import estimate_image_autofluorescence, PER_IMAGE_WARN_DEG
        spec, n_px, ang = estimate_image_autofluorescence(planes[k][idx], refs)
        if spec is None:
            warn(f"{label}: too few nearly signal-free granule pixels ({n_px}) to estimate "
                 f"this image's own autofluorescence; the reference spectrum was used")
            af_note = "reference set (own estimate failed)"
        else:
            refs[0] = spec
            af_note = f"this image ({n_px} px, {ang:.1f} deg from reference)"
            if ang > PER_IMAGE_WARN_DEG:
                warn(f"{label}: this image's own autofluorescence spectrum differs from "
                     f"the reference by {ang:.1f} deg; it may include signal - check "
                     f"against control images")
    angle = min_pairwise_angle(refs)
    cond = condition_number(refs)
    analysed = prov.analysed
    ai = names.index(analysed)

    comps, resid = _unmix_stack(planes[:, idx], refs, progress)
    totals = planes.sum(axis=1)                           # (Z, Y, X) all bands
    bits = acq.bit_depth[0] if acq.bit_depth else None
    try:
        top = 2 ** int(bits) - 1 if bits else None
    except (TypeError, ValueError):
        top = None
    rawmax = planes.max(axis=1)                           # brightest band per pixel
    sat = int((rawmax >= top).any(axis=0).sum()) if top else -1
    gfp_stack = comps[:, ai]
    af_stack = comps[:, 0]

    try:
        from .checks import stack_qc
        qc = stack_qc(gfp_stack, rawmax, top, st.pixel_size_um or 0.1, None)
    except Exception as exc:                  # a check must never stop the analysis
        qc = [(f"quality check failed ({exc})", "warn")]
    if angle < params.angle_warn_deg:
        qc.append((f"GFP and autofluorescence spectra only {angle:.0f}° apart: the "
                   f"unmixing is unreliable", "bad" if angle < params.angle_warn_deg - 10 else "warn"))
    expl = float(np.sum(resid) / max(np.sum(totals), 1e-9))
    for t, sev in qc:
        if sev == "bad":
            warn(f"{label}: {t}")

    px_um = float(st.pixel_size_um or 0.1)
    dz_um = float(st.z_step_um or 0.0)
    stem = stem or unit_stem(unit)
    unmix_info = {"mode": plan["mode"], "n_bands": len(idx), "angle_deg": angle,
                  "condition_number": cond, "ratio": plan["ratio"], "dropped": plan["dropped"],
                  "af_note": af_note, "source": f"unmixed ({plan['mode']}, {len(idx)} bands)",
                  "components": names, "residual_share": expl, "fwhm": {}, "sa_waves": float("nan")}
    one_slice = params.z_projection == "slice" and n_z > 1
    files = {}
    if decon_dir and (params.save_unmixed_stack or one_slice):
        rec = {"from": st.path, "pixel_um": px_um, "z_step_um": dz_um,
               "made": time.strftime("%Y-%m-%d %H:%M"), "app": f"{APP_NAME} {__version__}",
               "reference set": refset.name, "autofluorescence spectrum": af_note,
               "bands used": len(idx), "mode": plan["mode"]}
        try:
            files["gfp"] = _save_stack(decon_dir, stem, "unmixed", gfp_stack, px_um, dz_um,
                                       dict(rec, component=analysed))
            if one_slice:
                files["af"] = _save_stack(decon_dir, stem, "autofluorescence", af_stack, px_um,
                                          dz_um, dict(rec, component=names[0]))
                files["raw"] = _save_stack(decon_dir, stem, "bands_summed", totals, px_um,
                                           dz_um, dict(rec, component="all bands summed"))
        except OSError as exc:
            warn(f"{label}: could not save the unmixed stack ({exc})")
            files = {}

    acq_ns = SimpleNamespace(pixel_size_nm=px_um * 1000.0, z_step_um=dz_um, n_z=n_z,
                             bands=list(acq.bands), bit_depth=list(acq.bit_depth or []))
    if one_slice:
        from .checks import sharpest_slice
        z0 = sharpest_slice(gfp_stack)
        img, af, raw_img, res_img = gfp_stack[z0], af_stack[z0], totals[z0], resid[z0]
    elif params.z_projection == "sum":
        z0 = None
        img, af, raw_img, res_img = (gfp_stack.sum(0), af_stack.sum(0), totals.sum(0),
                                     resid.sum(0))
    else:
        z0 = None
        img, af, raw_img, res_img = (gfp_stack.max(0), af_stack.max(0), totals.max(0),
                                     resid.max(0))
    img, n_spikes = despike(np.asarray(img, np.float32), raw_total=raw_img,
                            z=params.despike_z, size=params.despike_size)
    seg = subtract_background(img, params.background_radius_um, acq_ns.pixel_size_nm)
    whole = np.ones(img.shape, bool)
    med, sig = roi_robust_stats(seg, whole)
    af_view = np.asarray(af, np.float32)
    dapi = ndi.gaussian_filter(af_view, 1.0) if params.exclude_granules else None
    prep = {"path": unit.source, "label": label, "acq": acq_ns,
            "check": {"warnings": chk["warnings"], "refuse": False},
            "gfp": img, "gfp_seg": seg, "autofluor": af_view, "roi_smoothed": af_view,
            "roi_auto": whole, "roi_threshold_auto": float("nan"),
            "puncta_threshold_auto": float(med + params.puncta_k_sigma * sig),
            "residual": np.asarray(res_img, np.float32), "raw_total": np.asarray(raw_img, np.float32),
            "raw_max": float(planes.max()), "saturated_px": sat,
            "n_spikes": int(n_spikes), "draw_only": True, "signal_name": analysed,
            "left_title": f"{names[0]} (unmixed)",
            "af_view": af_view, "af_name": names[0],
            "dapi": dapi, "raw_proj": np.asarray(raw_img, np.float32),
            "background": 0.0, "decon": unmix_info, "unmix": unmix_info, "z": z0, "n_z": n_z,
            "decon_stack": None, "decon_stack_file": files.get("gfp", ""),
            "stem": stem, "channel": analysed,
            "dapi_channel": f"{names[0]} (unmixed)" if dapi is not None else "", "qc": qc}
    if dapi is not None:
        prep["exclude_fn"] = (lambda roi, _d=dapi: granule_mask(_d, roi, params, acq_ns.pixel_size_nm))
    if one_slice:
        prep["sharpest_z"] = z0
        prep["slice_fn"] = _slice_reader(files, gfp_stack, af_stack, totals, resid)
    return [prep]


def _slice_reader(files: dict, gfp, af, raw, resid):
    """A function z -> (gfp, autofluorescence, bands summed, residual) slices, for
    choosing the slice in the review window.  Stacks saved to disk are read a slice at
    a time instead of being kept in memory."""
    keep = None if (files.get("gfp") and files.get("af") and files.get("raw")) else (gfp, af, raw)
    res = np.asarray(resid, np.float16)                   # small; kept for the residual

    def one(path, z):
        try:
            return np.asarray(tifffile.imread(path, key=int(z)), np.float32)
        except Exception:
            return np.asarray(tifffile.imread(path)[int(z)], np.float32)

    def read(z):
        if keep is not None:
            g, a, r = keep[0][z], keep[1][z], keep[2][z]
        else:
            g, a, r = one(files["gfp"], z), one(files["af"], z), one(files["raw"], z)
        return (np.asarray(g, np.float32), np.asarray(a, np.float32),
                np.asarray(r, np.float32), np.asarray(res[z], np.float32))
    return read


def set_slice(prep: dict, z: int, params: Params) -> None:
    """Make a prepared image (measured on one slice) use slice ``z`` instead: the image
    shown, measured and saved, and its automatic puncta threshold."""
    from .spectral import despike
    fn = prep.get("slice_fn")
    if fn is None:
        raise ValueError("this image is not measured on a single slice")
    z = int(min(max(z, 0), prep["n_z"] - 1))
    img, af, raw, res = fn(z)
    img, n_spikes = despike(img, raw_total=raw, z=params.despike_z, size=params.despike_size)
    seg = subtract_background(img, params.background_radius_um, prep["acq"].pixel_size_nm)
    med, sig = roi_robust_stats(seg, np.ones(seg.shape, bool))
    prep.update(gfp=img, gfp_seg=seg, raw_proj=raw, raw_total=raw, residual=res, z=z,
                autofluor=af, roi_smoothed=af, af_view=af, n_spikes=int(n_spikes),
                puncta_threshold_auto=float(med + params.puncta_k_sigma * sig))
    if prep.get("dapi") is not None:
        d = ndi.gaussian_filter(af, 1.0)
        prep["dapi"] = d
        pxn = prep["acq"].pixel_size_nm
        prep["exclude_fn"] = (lambda roi, _d=d: granule_mask(_d, roi, params, pxn))


def granule_mask(dapi: np.ndarray, roi: np.ndarray, params: Params, pixel_size_nm: float) -> np.ndarray:
    """Autofluorescent gut granules in the DAPI channel: Otsu's threshold of the DAPI
    signal inside the outline (granules against tissue), never below median + k·SD
    (so tissue without granules loses nothing), cleaned of specks and dilated a
    little."""
    if dapi is None or not roi.any():
        return np.zeros(roi.shape, bool)
    from skimage.filters import threshold_otsu
    med, sig = roi_robust_stats(dapi, roi)
    v = dapi[roi]
    try:
        t_otsu = float(threshold_otsu(v)) if np.ptp(v) > 0 else float("inf")
    except ValueError:
        t_otsu = float("inf")
    thr = max(t_otsu, med + params.granule_k_sigma * sig)
    m = (dapi > thr) & roi
    px_um2 = (pixel_size_nm / 1000.0) ** 2
    m = remove_small(m, max(int(params.granule_min_area_um2 / px_um2), 1))
    r = params.granule_dilate_um / (pixel_size_nm / 1000.0)
    if r >= 0.5:
        m = ndi.binary_dilation(m, structure=_disk(int(round(r))))
    return m & roi


def _disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


def finish_image(prep: dict, params: Params, roi_threshold=None,
                 puncta_threshold: "float | None" = None, mode: "str | None" = None,
                 roi_mask: "np.ndarray | None" = None,
                 puncta_upper: "float | None" = None, classifier=None,
                 prob_cut: "float | None" = None) -> dict:
    """Measure a prepared image inside its hand-drawn outline."""
    if roi_mask is None:
        raise ValueError("no outline was drawn for this image")
    acq = prep["acq"]
    img = prep["gfp"]
    seg = prep.get("gfp_seg", img)
    outline = np.asarray(roi_mask, bool)
    if outline.shape != img.shape:
        raise ValueError(f"the drawn outline is {outline.shape}, the image {img.shape}")
    gran = (granule_mask(prep["dapi"], outline, params, acq.pixel_size_nm)
            if prep.get("dapi") is not None else np.zeros(img.shape, bool))
    roi = outline & ~gran
    manual = puncta_threshold is not None or puncta_upper is not None or classifier is not None
    med, sig = roi_robust_stats(seg, roi)
    if puncta_threshold is None:
        k_eff = params.puncta_k_sigma
        p_thr = med + k_eff * sig if roi.any() else None
    else:
        p_thr = float(puncta_threshold)
        k_eff = (p_thr - med) / sig if sig and sig > 0 else float("nan")
    px_um2 = (acq.pixel_size_nm / 1000.0) ** 2
    if classifier is not None:
        cut = classifier.cutoff if prob_cut is None else float(prob_cut)
        lbl = classifier.segment(seg, roi, acq.pixel_size_nm, cut,
                                 min_area_um2=params.puncta_min_area_um2,
                                 smooth_px=params.puncta_smooth_px)
        puncta_thr, puncta_upper, k_eff = float("nan"), None, float("nan")
    else:
        cut = float("nan")
        # objects are found in the whole outline (threshold from the granule-free part);
        # any object touching a granule is part of that granule and is dropped below, so
        # a granule cannot leave rims or fragments behind
        lbl, puncta_thr = segment_puncta(seg, outline if gran.any() else roi, acq.pixel_size_nm,
                                         k_sigma=params.puncta_k_sigma,
                                         min_area_um2=params.puncta_min_area_um2,
                                         smooth_px=params.puncta_smooth_px,
                                         threshold=p_thr, upper=puncta_upper)
    n_granule_objects = 0
    if gran.any() and lbl.max():
        touching = np.unique(lbl[ndi.binary_dilation(gran) & (lbl > 0)])
        n_granule_objects = int(touching.size)
        if touching.size:
            lbl = lbl.copy()
            lbl[np.isin(lbl, touching)] = 0
            from skimage.segmentation import relabel_sequential   # keeps watershed splits
            lbl = relabel_sequential(lbl)[0].astype(np.int32)
    pm = measure_puncta(lbl, img, acq.pixel_size_nm)
    s_in = img[roi]
    outside = ~outline
    punct_sum = float(img[(lbl > 0) & roi].sum())
    dec = prep.get("decon", {})
    af_img = np.asarray(prep.get("af_view") if prep.get("af_view") is not None else np.zeros(img.shape), np.float32)
    resid = prep.get("residual")
    row = {
        "file": prep["label"], "path": prep["path"], "channel": prep.get("channel", ""),
        "signal_mean_in": float(s_in.mean()) if s_in.size else float("nan"),
        "signal_integrated_in": float(s_in.sum()),
        "signal_p95_in": float(np.percentile(s_in, 95)) if s_in.size else float("nan"),
        "signal_mean_out": float(img[outside].mean()) if outside.any() else float("nan"),
        "signal_mean_in_incl_granules": float(img[outline].mean()) if outline.any() else float("nan"),
        "roi_area_um2": float(outline.sum() * px_um2),
        "roi_area_fraction": float(outline.mean()),
        "granule_area_fraction": (float(gran.sum() / outline.sum()) if prep.get("dapi") is not None
                                  and outline.any() else float("nan")),
        "granule_objects_dropped": n_granule_objects if prep.get("dapi") is not None else float("nan"),
        "n_puncta": int(lbl.max()),
        "puncta_per_100um2": float(lbl.max() / (roi.sum() * px_um2) * 100) if roi.any() else float("nan"),
        "puncta_area_um2_median": float(np.median(pm["area_um2"])) if pm["area_um2"].size else float("nan"),
        "puncta_intensity_median": float(np.median(pm["mean_intensity"])) if pm["mean_intensity"].size else float("nan"),
        "punctate_fraction_of_signal": float(punct_sum / s_in.sum()) if s_in.sum() > 0 else float("nan"),
        "puncta_threshold": float(puncta_thr),
        "puncta_threshold_upper": float(puncta_upper) if puncta_upper is not None else float("nan"),
        "threshold_mode": (mode or "manual") if manual else "auto",
        "puncta_method": "classifier" if classifier is not None else "threshold",
        "classifier_cutoff": cut,
        "background_radius_um": float(params.background_radius_um),
        "outline_mode": "drawn",
        "roi_threshold": float("nan"), "roi_threshold_auto": float("nan"),
        "puncta_threshold_auto": float(med + params.puncta_k_sigma * sig) if roi.any() else float("nan"),
        "puncta_k_sigma_effective": float(k_eff),
        # acquisition
        "pixel_size_nm": acq.pixel_size_nm,
        "z_step_um": float(acq.z_step_um),
        "n_z": int(prep.get("n_z", 1)),
        "z_projection": params.z_projection if prep.get("z") is None else f"slice {prep['z'] + 1}",
        "raw_max": prep["raw_max"], "raw_saturated_px": prep["saturated_px"],
        # unmixing
        "unmixing": dec.get("source", ""),
        "reference_set": os.path.splitext(os.path.basename(params.reference_set))[0],
        "autofluorescence_spectrum": dec.get("af_note", ""),
        "n_bands": int(dec.get("n_bands", 0) or 0),
        "spectral_angle_deg": float(dec.get("angle_deg", float("nan"))),
        "despiked_px": int(prep.get("n_spikes", 0)),
        "af_mean_in": float(af_img[roi].mean()) if roi.any() else float("nan"),
        "autofluor_removed_fraction": (float(af_img[roi].sum() / (img[roi].sum() + af_img[roi].sum()))
                                       if roi.any() and (img[roi].sum() + af_img[roi].sum()) > 0
                                       else float("nan")),
        "residual_fraction_in_roi": (float(resid[roi].sum() / (resid[roi].sum() + img[roi].sum()
                                                                + af_img[roi].sum()))
                                     if roi.any() and resid is not None else float("nan")),
        "dapi_channel": prep.get("dapi_channel", ""),
        "qc_flags": "; ".join(t for t, _ in prep.get("qc", [])),
        "qc_bad": "; ".join(t for t, v in prep.get("qc", []) if v == "bad"),
        "qc_n_bad": sum(1 for _, v in prep.get("qc", []) if v == "bad"),
        "qc_n_warn": sum(1 for _, v in prep.get("qc", []) if v == "warn"),
    }
    if params.shape_factors:
        sf = shape_factors(seg, roi, acq.pixel_size_nm,
                           k_sigma=k_eff if np.isfinite(k_eff) else params.puncta_k_sigma,
                           min_area_um2=params.puncta_min_area_um2,
                           smooth_px=params.puncta_smooth_px,
                           mask=lbl > 0)   # the same objects as the puncta measurements
        row.update({f"shape_{k}": v for k, v in sf.items()})
        if params.shape_stability and classifier is None:
            kc = k_eff if (puncta_threshold is not None and np.isfinite(k_eff)) else 2.5
            ss = stability_scan(seg, roi, acq.pixel_size_nm,
                                k_values=tuple(max(kc + d, 0.1) for d in (-0.5, -0.25, 0.0, 0.25, 0.5, 1.0)),
                                min_area_um2=params.puncta_min_area_um2,
                                smooth_px=params.puncta_smooth_px)
            for m in ("tubule_length_per_area", "mean_branch_length_um", "junctions_per_um",
                      "tubularity_index"):
                row[f"shape_{m}_cv"] = ss[m]["cv"]
    return {"row": row, "gfp": img, "roi": outline, "granules": gran, "labels": lbl,
            "acq": acq, "per_object": pm, "prep": prep}


# --------------------------------------------------------------------------- #
# outputs

def _imwrite(path, arr, px_um, z_um=None):
    px_per_cm = 1e4 / px_um
    md = {"unit": "um", "axes": "ZYX" if arr.ndim == 3 else "YX"}
    if z_um and arr.ndim == 3:
        md["spacing"] = z_um
    tifffile.imwrite(path, arr.astype(np.float32), imagej=True,
                     resolution=(px_per_cm / 1e4, px_per_cm / 1e4), metadata=md)


def save_outputs(result: dict, outdir: str, stem: str, params: Params) -> list:
    os.makedirs(outdir, exist_ok=True)
    written = []
    prep = result["prep"]
    px_um = result["acq"].pixel_size_nm / 1000.0
    if params.save_tifs:
        p = os.path.join(outdir, f"{stem}_unmixed_{safe_name(prep.get('signal_name') or 'GFP')}.tif")
        _imwrite(p, result["gfp"], px_um)
        written.append(p)
        if prep.get("af_view") is not None:
            p = os.path.join(outdir, f"{stem}_unmixed_autofluorescence.tif")
            _imwrite(p, prep["af_view"], px_um)
            written.append(p)
    if prep.get("decon_stack_file"):
        written.append(prep["decon_stack_file"])
    if params.save_qc:
        written.append(_qc_panel(result, outdir, stem, params))
        try:
            written.append(_outline_thumb(result, outdir, stem))
        except Exception:
            pass
    return written


def _outline_thumb(result: dict, outdir: str, stem: str, margin_um: float = 3.0) -> str:
    """A close-up of the outlined cell (outline green, puncta magenta) for the report."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    img, roi, lbl = result["gfp"], result["roi"], result["labels"]
    px_um = result["acq"].pixel_size_nm / 1000.0
    ys, xs = np.nonzero(roi)
    if not ys.size:
        ys, xs = np.array([0, img.shape[0] - 1]), np.array([0, img.shape[1] - 1])
    m = int(margin_um / px_um)
    y0, y1 = max(ys.min() - m, 0), min(ys.max() + m + 1, img.shape[0])
    x0, x1 = max(xs.min() - m, 0), min(xs.max() + m + 1, img.shape[1])
    h, w = y1 - y0, x1 - x0
    side = max(h, w)                                      # square, so cards line up
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0, y1 = max(cy - side // 2, 0), min(cy - side // 2 + side, img.shape[0])
    x0, x1 = max(cx - side // 2, 0), min(cx - side // 2 + side, img.shape[1])
    crop = img[y0:y1, x0:x1]
    inside = crop[roi[y0:y1, x0:x1]]
    lo = float(np.percentile(crop, 1))
    hi = float(np.percentile(inside if inside.size else crop, 99.8))
    fig = Figure(figsize=(3.2, 3.2 * (y1 - y0) / max(x1 - x0, 1)), dpi=110)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(crop, cmap="gray", vmin=lo, vmax=hi if hi > lo else lo + 1, interpolation="nearest")
    ax.contour(roi[y0:y1, x0:x1], [0.5], colors=["#3ddc84"], linewidths=1.2)
    if lbl is not None and lbl[y0:y1, x0:x1].any():
        ax.contour(lbl[y0:y1, x0:x1] > 0, [0.5], colors=["#ff4fd8"], linewidths=0.6)
    bar = 5.0 if (x1 - x0) * px_um > 12 else 2.0
    bx = (x1 - x0) * 0.06
    ax.plot([bx, bx + bar / px_um], [(y1 - y0) * 0.93] * 2, color="white", lw=2.5)
    ax.text(bx, (y1 - y0) * 0.89, f"{bar:g} µm", color="white", fontsize=8)
    ax.set_axis_off()
    p = os.path.join(outdir, f"{stem}_outline.png")
    fig.savefig(p)
    return p


def _qc_panel(result: dict, outdir: str, stem: str, params: Params) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    prep = result["prep"]
    img, roi, lbl = result["gfp"], result["roi"], result["labels"]
    raw = prep["raw_proj"]
    af = prep.get("af_view")
    res = prep.get("residual")
    fig, axs = plt.subplots(1, 4, figsize=(18.4, 4.8))
    hi = lambda im: max(float(np.percentile(im[roi] if roi.any() else im, 99.7)), 1e-6)
    r = result["row"]
    axs[0].imshow(raw, cmap="gray", vmin=0, vmax=hi(raw))
    axs[0].contour(roi, levels=[0.5], colors="#2f8f4e", linewidths=1.0)
    axs[0].set_title("all bands summed (before unmixing)", fontsize=9, loc="left")
    axs[1].imshow(img, cmap="gray", vmin=0, vmax=hi(img))
    axs[1].contour(roi, levels=[0.5], colors="#2f8f4e", linewidths=1.0)
    if lbl.max():
        axs[1].contour(lbl > 0, levels=[0.5], colors="#d6336c", linewidths=0.6)
    axs[1].set_title(f"{prep.get('signal_name', 'GFP')} (unmixed), puncta outlined\n"
                     f"{r['n_puncta']} puncta, {r['puncta_per_100um2']:.1f} per 100 µm²",
                     fontsize=9, loc="left")
    if af is not None:
        axs[2].imshow(af, cmap="Blues_r", vmin=0, vmax=hi(af))
        axs[2].contour(roi, levels=[0.5], colors="#2f8f4e", linewidths=1.0)
        t = f"{prep.get('af_name', 'autofluorescence')} (unmixed)"
        if result["granules"].any():
            axs[2].contour(result["granules"], levels=[0.5], colors="#f59f00", linewidths=0.6)
            t += f"\ngranules left out ({r['granule_area_fraction'] * 100:.1f}% of outline)"
        axs[2].set_title(t, fontsize=9, loc="left")
    if res is not None:
        axs[3].imshow(res, cmap="magma", vmin=0, vmax=hi(res))
        rf = r.get("residual_fraction_in_roi", float("nan"))
        axs[3].set_title(f"unmixing residual\n{rf * 100:.1f}% of the signal in the outline",
                         fontsize=9, loc="left")
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
    px_um = result["acq"].pixel_size_nm / 1000.0
    h, w = img.shape
    bar = 10.0 if w * px_um > 40 else 2.0
    axs[0].plot([0.03 * w, 0.03 * w + bar / px_um], [0.95 * h, 0.95 * h], lw=3, color="w")
    axs[0].text(0.03 * w, 0.92 * h, f"{bar:g} µm", color="w", fontsize=8)
    fig.suptitle(stem, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p = os.path.join(outdir, f"{stem}_QC.png")
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p


def write_run_settings(path: str, params: Params, psf_desc: str, units: list,
                       conditions: dict, warnings_seen: list, thresholds_used: list):
    with open(path, "w") as fh:
        fh.write(f"{APP_NAME} version {__version__}\n")
        fh.write(f"run finished     {_dt.datetime.now().isoformat(timespec='seconds')}\n\n")
        fh.write("SPECTRAL UNMIXING\n")
        fh.write(f"  {psf_desc}\n")
        fh.write("  non-negative least-squares unmixing of every pixel's spectrum; isolated "
                 f"unmixing blow-up pixels replaced by the local median (despike z "
                 f"{params.despike_z:g}, {params.despike_size} px)\n")
        fh.write("\nPARAMETERS\n")
        for k, v in params.to_dict().items():
            fh.write(f"  {k:28s} {v}\n")
        fh.write("\nIMAGES\n")
        for u in units:
            fh.write(f"  {u.label}  [{conditions.get(u.source, '')}]  channels: "
                     + ", ".join(f"{n} ({os.path.basename(s.path)})" for n, s in u.channels.items())
                     + "\n")
        fh.write("\nOUTLINES AND THRESHOLDS (see thresholds.csv)\n")
        for t in thresholds_used:
            fh.write(f"  {t['file']}: outline {t.get('outline_mask', '')}; puncta "
                     f"{t.get('puncta_method')} {t.get('puncta_threshold')}\n")
        if warnings_seen:
            fh.write("\nWARNINGS\n")
            for w in warnings_seen:
                fh.write(f"  {w}\n")
