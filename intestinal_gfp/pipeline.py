"""Per-image and per-batch analysis pipeline."""

from __future__ import annotations

import os
import csv
import json
import datetime as _dt
from dataclasses import dataclass, field, asdict

import numpy as np
import tifffile

from . import __version__
from .core import (read_metadata, read_spectral_stack, read_planes, unmix, despike,
                   intestine_mask, segment_puncta, measure_puncta, roi_robust_stats,
                   subtract_background, condition_number)
from .references import (ReferenceSet, ReferenceError, ANGLE_WARN_DEG, STALE_DAYS,
                         min_pairwise_angle)
from .shape import shape_factors, stability_scan


@dataclass
class Params:
    """Every analysis parameter, recorded verbatim into run_settings.txt."""
    roi_smooth_um: float = 2.0
    roi_close_um: float = 1.0
    roi_dilate_um: float = 1.2
    roi_min_area_um2: float = 40.0
    roi_keep_largest: bool = False
    puncta_k_sigma: float = 2.5
    puncta_min_area_um2: float = 0.078
    puncta_smooth_px: float = 1.0
    despike_z: float = 12.0
    despike_size: int = 5
    shape_factors: bool = True
    shape_stability: bool = False
    strict_settings_match: bool = False
    angle_warn_deg: float = ANGLE_WARN_DEG
    stale_days: int = STALE_DAYS
    save_tifs: bool = True
    save_qc: bool = True
    manual_thresholds: bool = False   # thresholds set by hand, image by image
    thresholds_file: str = ""         # thresholds re-used from an earlier run
    background_radius_um: float = 0.0  # >0: subtract background before segmenting
    classifier_file: str = ""         # trained puncta classifier applied to every image
    analysed_component: str = ""      # component analysed for puncta ("" = main signal)
    af_source: str = "reference"      # 'reference', 'controls' or 'per_image'
    af_control_files: list = field(default_factory=list)
    z_projection: str = "max"         # z-stacks: 'max', 'sum' or 'each' (slice by slice)
    min_extra_bands: int = 1          # bands needed beyond the number of components

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------- #

def safe_name(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in name).strip("_")


def image_units(path: str, params: Params) -> list:
    """The analysis units of one file: the file itself, or one unit per time point
    (time series) and per z-slice (z-stacks analysed slice by slice)."""
    acq = read_metadata(path)
    n_t, n_z = max(int(acq.n_t or 1), 1), max(int(acq.n_z or 1), 1)
    name = os.path.basename(path)
    zs = range(n_z) if (params.z_projection == "each" and n_z > 1) else [None]
    units = []
    for t in range(n_t):
        for z in zs:
            tags = ([f"t{t + 1}"] if n_t > 1 else []) + ([f"z{z + 1}"] if z is not None else [])
            units.append({"path": path, "t": t if n_t > 1 else None, "z": z,
                          "label": f"{name} [{' '.join(tags)}]" if tags else name})
    return units


def prepare_image(path, refset: ReferenceSet, params: Params,
                  on_warning=None, autofluor_controls=None) -> dict:
    """Read, check and unmix one spectral CZI (or one unit of it, from
    ``image_units``), and work out the automatic thresholds.

    Everything up to segmentation; ``finish_image`` does the rest.  Splitting the two
    lets the user review and change the thresholds in between.
    ``on_warning(message)`` is called for each advisory message.
    ``autofluor_controls`` (a ControlAutofluorescence) supplies the autofluorescence
    spectrum when ``params.af_source`` is 'controls'.
    Raises ValueError if the image cannot be unmixed with this reference set.
    """
    unit = path if isinstance(path, dict) else {"path": path, "t": None, "z": None,
                                                "label": os.path.basename(path)}
    path, label = unit["path"], unit["label"]
    warn = (lambda m: on_warning(f"{label}: {m}")) if on_warning else (lambda m: None)
    acq = read_metadata(path)
    chk = refset.check_image(acq, strict=params.strict_settings_match)
    if chk["refuse"]:
        raise ValueError(f"{label}: {chk['reason']}")
    for w in chk["warnings"]:
        warn(w)
    if refset.learn_ranges(acq, os.path.basename(path)):
        warn(f"reference set '{refset.name}' did not record its band wavelength ranges; "
             f"taken from this image, which has the same bands")

    planes = read_planes(path, acq)                       # T, Z, C, Y, X
    n_t, n_z = planes.shape[:2]
    t = unit["t"] or 0
    if t >= n_t or (unit["z"] is not None and unit["z"] >= n_z):
        raise ValueError(f"{label}: the file has {n_t} time point(s) and {n_z} slice(s)")
    zsel = [unit["z"]] if unit["z"] is not None else list(range(n_z))
    sub = planes[t, zsel]                                 # (n_planes, C, Y, X)
    k = int(np.argmax(sub.reshape(len(zsel), -1).sum(axis=1))) if len(zsel) > 1 else 0
    try:
        plan = refset.plan(acq, stack=sub[k], min_extra_bands=params.min_extra_bands)
    except ReferenceError as exc:
        raise ValueError(f"{label}: {exc}")
    for w in plan["warnings"]:
        warn(w)
    idx, names = plan["band_idx"], plan["names"]
    refs = np.array(plan["refs"], float)

    # where the autofluorescence spectrum comes from
    af_note = "reference set"
    if params.af_source == "controls":
        if autofluor_controls is None:
            raise ValueError(f"{label}: autofluorescence from control images was chosen, "
                             f"but no control images were given")
        refs[0] = autofluor_controls.spectrum_for(acq, plan, sub[k][idx])
        af_note = "control images"
    elif params.af_source == "per_image":
        from .autofluor import estimate_image_autofluorescence, PER_IMAGE_WARN_DEG
        spec, n_px, ang = estimate_image_autofluorescence(sub[k][idx], refs)
        if spec is None:
            warn(f"too few nearly signal-free granule pixels ({n_px}) to estimate this "
                 f"image's own autofluorescence; the reference spectrum was used")
            af_note = "reference set (own estimate failed)"
        else:
            refs[0] = spec
            af_note = f"this image ({n_px} px, {ang:.1f} deg from reference)"
            if ang > PER_IMAGE_WARN_DEG:
                warn(f"this image's own autofluorescence spectrum differs from the "
                     f"reference by {ang:.1f} deg; it may include signal - check against "
                     f"control images")
    angle = min_pairwise_angle(refs)
    cond = condition_number(refs)

    # unmix each plane, then project z-stacks
    comps, resids, totals = [], [], []
    for zi in range(len(zsel)):
        c, r = unmix(sub[zi][idx], refs)
        comps.append(c)
        resids.append(r)
        totals.append(sub[zi].sum(axis=0))
    if len(zsel) == 1:
        C, resid, raw_total = comps[0], resids[0], totals[0]
    elif params.z_projection == "sum":
        C, resid, raw_total = np.sum(comps, axis=0), np.sum(resids, axis=0), np.sum(totals, axis=0)
    else:
        C, resid, raw_total = np.max(comps, axis=0), np.max(resids, axis=0), np.max(totals, axis=0)

    analysed = params.analysed_component or refset.signal_name
    if analysed not in names:
        raise ValueError(f"{label}: component '{analysed}' is not in reference set "
                         f"'{refset.name}' ({', '.join(names)})")
    af_img, gfp_img = C[0], C[names.index(analysed)]
    components = {n: C[i] for i, n in enumerate(names)}
    gfp_img, n_spikes = despike(gfp_img, raw_total=raw_total,
                                z=params.despike_z, size=params.despike_size)

    roi_auto, roi_smoothed, roi_thr_auto = intestine_mask(
        af_img, acq.pixel_size_nm, smooth_um=params.roi_smooth_um,
        close_um=params.roi_close_um, dilate_um=params.roi_dilate_um,
        min_area_um2=params.roi_min_area_um2, keep_largest=params.roi_keep_largest)
    # segmentation works on the background-subtracted signal when that is switched on;
    # intensities are always measured on the unmixed signal itself
    gfp_seg = subtract_background(gfp_img, params.background_radius_um, acq.pixel_size_nm)
    med, sig = roi_robust_stats(gfp_seg, roi_auto)
    puncta_thr_auto = med + params.puncta_k_sigma * sig if roi_auto.any() else float("nan")
    sat = (int((sub >= (2 ** int(acq.bit_depth[0]) - 1)).any(axis=(0, 1)).sum())
           if acq.bit_depth else -1)
    return {"path": path, "label": label, "acq": acq, "check": chk, "gfp": gfp_img,
            "gfp_seg": gfp_seg, "autofluor": af_img, "components": components,
            "analysed": analysed, "af_note": af_note,
            "plan": {"mode": plan["mode"], "n_bands": len(idx), "angle_deg": angle,
                     "condition_number": cond, "ratio": plan["ratio"],
                     "dropped": plan["dropped"]},
            "n_planes": len(zsel), "t": unit["t"], "z": unit["z"],
            "residual": resid, "raw_max": float(raw_total.max()), "saturated_px": sat,
            "n_spikes": int(n_spikes), "roi_smoothed": roi_smoothed,
            "roi_auto": roi_auto, "roi_threshold_auto": float(roi_thr_auto),
            "puncta_threshold_auto": float(puncta_thr_auto)}


def finish_image(prep: dict, params: Params, roi_threshold: "float | None" = None,
                 puncta_threshold: "float | None" = None, mode: "str | None" = None,
                 roi_mask: "np.ndarray | None" = None,
                 puncta_upper: "float | None" = None, classifier=None,
                 prob_cut: "float | None" = None) -> dict:
    """Segment and measure a prepared image.

    With no thresholds given this is the automatic analysis.  A threshold given here
    (set by hand, or re-used from an earlier run) replaces the automatic one; the
    automatic values are still recorded next to it.  ``mode`` labels where given
    thresholds came from ('manual' by default, 'recorded' when re-used from a file).
    ``roi_mask`` is an intestine outline drawn by hand; it replaces the thresholded
    outline (and ``roi_threshold``) entirely and is used exactly as drawn.
    ``puncta_upper`` is an upper intensity limit for puncta pixels (None = no limit).
    ``classifier`` (a trained PunctaClassifier) replaces the puncta thresholds: puncta
    are pixels whose predicted probability is at least ``prob_cut`` (default: the
    classifier's own cutoff).
    """
    path, acq, chk = prep["path"], prep["acq"], prep["check"]
    gfp_img, af_img, resid = prep["gfp"], prep["autofluor"], prep["residual"]
    gfp_seg = prep.get("gfp_seg", gfp_img)
    manual = (roi_threshold is not None or puncta_threshold is not None
              or roi_mask is not None or puncta_upper is not None
              or classifier is not None)
    if roi_mask is not None:
        roi = np.asarray(roi_mask, bool)
        if roi.shape != gfp_img.shape:
            raise ValueError(f"drawn outline is {roi.shape}, image is {gfp_img.shape}")
        roi_thr = float("nan")
    elif roi_threshold is None:
        roi, roi_thr = prep["roi_auto"], prep["roi_threshold_auto"]
    else:
        from .core import intestine_mask_at
        roi_thr = float(roi_threshold)
        roi = intestine_mask_at(prep["roi_smoothed"], roi_thr, acq.pixel_size_nm,
                                close_um=params.roi_close_um,
                                dilate_um=params.roi_dilate_um,
                                min_area_um2=params.roi_min_area_um2,
                                keep_largest=params.roi_keep_largest)
    outside = ~roi
    # the puncta threshold as a multiple of this ROI's robust SD; the shape factors use
    # the same cutoff, so a threshold set by hand applies to them too
    med, sig = roi_robust_stats(gfp_seg, roi)
    if puncta_threshold is None:
        k_eff = params.puncta_k_sigma
        p_thr = med + k_eff * sig if roi.any() else None
    else:
        p_thr = float(puncta_threshold)
        k_eff = (p_thr - med) / sig if sig and sig > 0 else float("nan")

    px_um2 = (acq.pixel_size_nm / 1000.0) ** 2
    if classifier is not None:
        cut = classifier.cutoff if prob_cut is None else float(prob_cut)
        lbl = classifier.segment(gfp_seg, roi, acq.pixel_size_nm, cut,
                                 min_area_um2=params.puncta_min_area_um2,
                                 smooth_px=params.puncta_smooth_px)
        puncta_thr, puncta_upper, k_eff = float("nan"), None, float("nan")
    else:
        cut = float("nan")
        lbl, puncta_thr = segment_puncta(
            gfp_seg, roi, acq.pixel_size_nm, k_sigma=params.puncta_k_sigma,
            min_area_um2=params.puncta_min_area_um2, smooth_px=params.puncta_smooth_px,
            threshold=p_thr, upper=puncta_upper)
    pm = measure_puncta(lbl, gfp_img, acq.pixel_size_nm)

    gfp_in = gfp_img[roi]
    af_in = af_img[roi]
    total_in = float(gfp_in.sum() + af_in.sum())
    punct_mask = lbl > 0
    punct_sum = float(gfp_img[punct_mask & roi].sum())

    row = {
        "file": prep.get("label", os.path.basename(path)),
        "path": path,
        # abundance
        "gfp_mean_in": float(gfp_in.mean()) if gfp_in.size else float("nan"),
        "gfp_integrated_in": float(gfp_in.sum()),
        "gfp_p95_in": float(np.percentile(gfp_in, 95)) if gfp_in.size else float("nan"),
        "gfp_mean_out": float(gfp_img[outside].mean()) if outside.any() else float("nan"),
        # ROI
        "roi_area_um2": float(roi.sum() * px_um2),
        "roi_area_fraction": float(roi.mean()),
        "roi_threshold": roi_thr,
        # background / autofluorescence
        "background_gfp_outside_roi": float(np.median(gfp_img[outside])) if outside.any() else float("nan"),
        "af_mean_in": float(af_in.mean()) if af_in.size else float("nan"),
        "autofluor_removed_fraction": float(af_in.sum() / total_in) if total_in > 0 else float("nan"),
        # fit quality
        "residual_fraction_in_roi": float(resid[roi].sum() /
                                          (resid[roi].sum() + total_in)) if total_in > 0 else float("nan"),
        "residual_mean_in_roi": float(resid[roi].mean()) if roi.any() else float("nan"),
        # puncta
        "n_puncta": int(lbl.max()),
        "puncta_per_100um2": float(lbl.max() / (roi.sum() * px_um2) * 100) if roi.any() else float("nan"),
        "puncta_area_um2_median": float(np.median(pm["area_um2"])) if pm["area_um2"].size else float("nan"),
        "puncta_intensity_median": float(np.median(pm["mean_intensity"])) if pm["mean_intensity"].size else float("nan"),
        "punctate_fraction_of_gfp": float(punct_sum / gfp_in.sum()) if gfp_in.sum() > 0 else float("nan"),
        "puncta_threshold": float(puncta_thr),
        "puncta_threshold_upper": (float(puncta_upper) if puncta_upper is not None
                                   else float("nan")),
        "threshold_mode": (mode or "manual") if manual else "auto",
        "puncta_method": "classifier" if classifier is not None else "threshold",
        "classifier_cutoff": cut,
        "background_radius_um": float(params.background_radius_um),
        "outline_mode": "drawn" if roi_mask is not None else "threshold",
        "roi_threshold_auto": prep["roi_threshold_auto"],
        # automatic cutoff for the outline actually used (median + k*SD inside it)
        "puncta_threshold_auto": (float(med + params.puncta_k_sigma * sig)
                                  if roi.any() else float("nan")),
        "puncta_k_sigma_effective": float(k_eff),
        # acquisition / QC
        "pixel_size_nm": acq.pixel_size_nm,
        "n_bands": len(acq.bands),
        "raw_max": prep["raw_max"],
        "raw_saturated_px": prep["saturated_px"],
        "despiked_px": prep["n_spikes"],
        "acquisition_mismatch": "; ".join(chk["warnings"]) if chk["warnings"] else "",
        # unmixing
        "analysed_component": prep.get("analysed", "gfp"),
        "unmix_mode": prep.get("plan", {}).get("mode", "exact"),
        "bands_used": prep.get("plan", {}).get("n_bands", len(acq.bands)),
        "unmix_angle_deg": prep.get("plan", {}).get("angle_deg", float("nan")),
        "unmix_condition_number": prep.get("plan", {}).get("condition_number", float("nan")),
        "detector_ratio": (prep.get("plan", {}).get("ratio") if prep.get("plan", {}).get("ratio")
                           is not None else float("nan")),
        "autofluor_source": prep.get("af_note", "reference set"),
        "planes": prep.get("n_planes", 1),
    }
    # mean of every other unmixed component inside the ROI
    for cname, cimg in (prep.get("components") or {}).items():
        if cname in ("autofluorescence", prep.get("analysed")):
            continue
        row[f"comp_{safe_name(cname).lower()}_mean_in"] = (float(cimg[roi].mean()) if roi.any()
                                                      else float("nan"))

    if params.shape_factors:
        sf = shape_factors(gfp_seg, roi, acq.pixel_size_nm,
                           k_sigma=k_eff if np.isfinite(k_eff) else params.puncta_k_sigma,
                           min_area_um2=params.puncta_min_area_um2,
                           smooth_px=params.puncta_smooth_px,
                           mask=(lbl > 0) if classifier is not None else None)
        row.update({f"shape_{k}": v for k, v in sf.items()})
        if params.shape_stability and classifier is not None:
            for m in ("tubule_length_per_area", "mean_branch_length_um",
                      "junctions_per_um", "tubularity_index"):
                row[f"shape_{m}_cv"] = float("nan")     # the scan varies a threshold
        elif params.shape_stability:
            # scan around the cutoff actually used (the default scan is centred on 2.5)
            kc = k_eff if (puncta_threshold is not None and np.isfinite(k_eff)) else 2.5
            ss = stability_scan(gfp_seg, roi, acq.pixel_size_nm,
                                k_values=tuple(max(kc + d, 0.1) for d in
                                               (-0.5, -0.25, 0.0, 0.25, 0.5, 1.0)),
                                min_area_um2=params.puncta_min_area_um2,
                                smooth_px=params.puncta_smooth_px)
            for m in ("tubule_length_per_area", "mean_branch_length_um",
                      "junctions_per_um", "tubularity_index"):
                row[f"shape_{m}_cv"] = ss[m]["cv"]

    return {"row": row, "gfp": gfp_img, "autofluor": af_img, "residual": resid,
            "roi": roi, "labels": lbl, "acq": acq,
            "per_object": pm}


def analyse_image(path: str, refset: ReferenceSet, params: Params,
                  on_warning=None, roi_threshold: "float | None" = None,
                  puncta_threshold: "float | None" = None) -> dict:
    """Analyse one spectral CZI end to end (automatic thresholds unless given)."""
    return finish_image(prepare_image(path, refset, params, on_warning), params,
                        roi_threshold, puncta_threshold)


# --------------------------------------------------------------------------- #

def save_outputs(result: dict, outdir: str, stem: str, params: Params):
    """Write unmixed TIFs and a QC panel for one image."""
    os.makedirs(outdir, exist_ok=True)
    written = []
    if params.save_tifs:
        for name, img in (("GFP", result["gfp"]), ("autofluorescence", result["autofluor"]),
                          ("residual", result["residual"])):
            p = os.path.join(outdir, f"{stem}_unmixed_{name}.tif")
            # resolution is in pixels per centimetre; resolutionunit must be stated
            # explicitly or readers default to inches and report the wrong pixel size
            px_per_cm = 1e7 / result["acq"].pixel_size_nm
            tifffile.imwrite(p, img.astype(np.float32),
                             resolution=(px_per_cm, px_per_cm),
                             resolutionunit="CENTIMETER",
                             metadata={"unit": "um", "axes": "YX",
                                       "spacing": result["acq"].pixel_size_nm / 1000.0})
            written.append(p)
    if params.save_qc:
        written.append(_qc_panel(result, outdir, stem))
    return written


def _qc_panel(result: dict, outdir: str, stem: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gfp, af, resid, roi = result["gfp"], result["autofluor"], result["residual"], result["roi"]
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.8))
    hi = lambda im: max(float(np.percentile(im, 99.5)), 1e-6)

    axs[0].imshow(gfp, cmap="gray", vmin=0, vmax=hi(gfp))
    if roi.any():
        axs[0].contour(roi, levels=[0.5], colors="#2f8f4e", linewidths=1.2)
    axs[0].set_title(f"unmixed GFP with intestine outline\n"
                     f"mean in ROI = {result['row']['gfp_mean_in']:.2f}", fontsize=9, loc="left")

    axs[1].imshow(af, cmap="inferno", vmin=0, vmax=hi(af))
    axs[1].set_title(f"unmixed autofluorescence\n"
                     f"ROI = {result['row']['roi_area_fraction']*100:.1f}% of field",
                     fontsize=9, loc="left")

    axs[2].imshow(resid, cmap="magma", vmin=0, vmax=hi(resid))
    axs[2].set_title(f"unmixing residual\n"
                     f"{result['row']['residual_fraction_in_roi']*100:.1f}% of signal in ROI",
                     fontsize=9, loc="left")

    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
    # scale bar on the first panel
    px_um = result["acq"].pixel_size_nm / 1000.0
    bar_um, h = 10.0, gfp.shape[0]
    axs[0].plot([0.03 * gfp.shape[1], 0.03 * gfp.shape[1] + bar_um / px_um],
                [0.95 * h, 0.95 * h], lw=3, color="w")
    axs[0].text(0.03 * gfp.shape[1], 0.93 * h, f"{bar_um:.0f} µm", color="w", fontsize=8)
    fig.suptitle(stem, fontsize=10)
    fig.tight_layout()
    p = os.path.join(outdir, f"{stem}_QC.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


# --------------------------------------------------------------------------- #

def write_run_settings(path: str, refset: ReferenceSet, params: Params,
                       files: list, conditions: dict, warnings_seen: list,
                       residual_summary: dict, thresholds_used: "list | None" = None):
    with open(path, "w") as fh:
        fh.write(f"intestinal_gfp version {__version__}\n")
        fh.write(f"run started      {_dt.datetime.now().isoformat(timespec='seconds')}\n\n")
        fh.write("REFERENCE SET\n")
        fh.write(f"  name           {refset.name}\n")
        fh.write(f"  file           {refset.path}\n")
        fh.write(f"  date measured  {refset.date_measured}  (age {refset.age_days()} days)\n")
        fh.write(f"  spectral angle {refset.angle_deg:.2f} deg "
                 f"(warn below {params.angle_warn_deg:.0f})\n")
        fh.write(f"  condition no.  {refset.condition_number:.2f} (references unit-normalised)\n")
        fh.write(f"  channels       {', '.join(refset.bands)}\n")
        fh.write(f"  sources (GFP)  {refset.sources.get('gfp', [])}\n")
        fh.write(f"  sources (AF)   {refset.sources.get('autofluor', [])}\n")
        fh.write(f"  acquisition    {json.dumps(refset.acquisition, default=str)}\n")
        if refset.notes:
            fh.write(f"  notes          {refset.notes}\n")
        fh.write("\nCONDITIONS\n")
        for k, v in conditions.items():
            fh.write(f"  {k} -> {v}\n")
        fh.write("\nPARAMETERS\n")
        for k, v in params.to_dict().items():
            fh.write(f"  {k:26s} {v}\n")
        fh.write("\nRESIDUAL SUMMARY (median fraction inside ROI, per condition)\n")
        for k, v in residual_summary.items():
            fh.write(f"  {k:26s} {v:.4f}\n")
        fh.write(f"\nFILES ANALYSED ({len(files)})\n")
        for f in files:
            fh.write(f"  {f}\n")
        if thresholds_used:
            n_hand = sum(1 for t in thresholds_used if t["set"] != "auto")
            n_drawn = sum(1 for t in thresholds_used if t["outline"] == "drawn")
            fh.write(f"\nTHRESHOLDS ({n_hand} of {len(thresholds_used)} images not automatic, "
                     f"{n_drawn} with outlines drawn by hand (saved in rois/); "
                     f"also in thresholds.csv)\n")
            fh.write(f"  {'file':28s}{'set':>13s}{'outline':>10s}{'method':>11s}"
                     f"{'intestine':>12s}{'(auto)':>10s}"
                     f"{'puncta':>10s}{'upper':>10s}{'(auto)':>10s}{'k':>7s}\n")
            for t in thresholds_used:
                fh.write(f"  {t['file'][:27]:28s}{t['set']:>13s}{t['outline']:>10s}"
                         f"{t.get('puncta_method', 'threshold'):>11s}"
                         f"{t['roi_threshold']:>12.4g}"
                         f"{t['roi_threshold_auto']:>10.4g}{t['puncta_threshold']:>10.4g}"
                         f"{t.get('puncta_threshold_upper', float('nan')):>10.4g}"
                         f"{t['puncta_threshold_auto']:>10.4g}"
                         f"{t['puncta_k_sigma_effective']:>7.2f}\n")
        fh.write(f"\nACCEPTED ACQUISITION MISMATCHES ({len(warnings_seen)})\n")
        for w in warnings_seen or ["  none"]:
            fh.write(f"  {w}\n")
