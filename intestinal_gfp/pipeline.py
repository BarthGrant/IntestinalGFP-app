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
from .core import (read_metadata, read_spectral_stack, unmix, despike,
                   intestine_mask, segment_puncta, measure_puncta)
from .references import ReferenceSet, ANGLE_WARN_DEG, STALE_DAYS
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

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------- #

def analyse_image(path: str, refset: ReferenceSet, params: Params,
                  on_warning=None) -> dict:
    """Analyse one spectral CZI.  Returns a flat dict of per-animal measurements.

    ``on_warning(message)`` is called for each advisory settings mismatch.
    Raises ValueError if the image cannot be unmixed with this reference set.
    """
    acq = read_metadata(path)
    chk = refset.check_image(acq, strict=params.strict_settings_match)
    if chk["refuse"]:
        raise ValueError(f"{os.path.basename(path)}: {chk['reason']}")
    for w in chk["warnings"]:
        if on_warning:
            on_warning(f"{os.path.basename(path)}: {w}")

    stack = read_spectral_stack(path, acq)
    raw_total = stack.sum(axis=0)
    comps, resid = unmix(stack, refset.matrix)
    af_img, gfp_img = comps[0], comps[1]
    gfp_img, n_spikes = despike(gfp_img, raw_total=raw_total,
                                z=params.despike_z, size=params.despike_size)

    roi, roi_smoothed, roi_thr = intestine_mask(
        af_img, acq.pixel_size_nm, smooth_um=params.roi_smooth_um,
        close_um=params.roi_close_um, dilate_um=params.roi_dilate_um,
        min_area_um2=params.roi_min_area_um2, keep_largest=params.roi_keep_largest)
    outside = ~roi

    px_um2 = (acq.pixel_size_nm / 1000.0) ** 2
    lbl, puncta_thr = segment_puncta(
        gfp_img, roi, acq.pixel_size_nm, k_sigma=params.puncta_k_sigma,
        min_area_um2=params.puncta_min_area_um2, smooth_px=params.puncta_smooth_px)
    pm = measure_puncta(lbl, gfp_img, acq.pixel_size_nm)

    gfp_in = gfp_img[roi]
    af_in = af_img[roi]
    total_in = float(gfp_in.sum() + af_in.sum())
    punct_mask = lbl > 0
    punct_sum = float(gfp_img[punct_mask & roi].sum())

    row = {
        "file": os.path.basename(path),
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
        # acquisition / QC
        "pixel_size_nm": acq.pixel_size_nm,
        "n_bands": len(acq.bands),
        "raw_max": float(raw_total.max()),
        "raw_saturated_px": int((stack >= (2 ** int(acq.bit_depth[0]) - 1)).any(axis=0).sum())
                            if acq.bit_depth else -1,
        "despiked_px": int(n_spikes),
        "acquisition_mismatch": "; ".join(chk["warnings"]) if chk["warnings"] else "",
    }

    if params.shape_factors:
        sf = shape_factors(gfp_img, roi, acq.pixel_size_nm,
                           k_sigma=params.puncta_k_sigma,
                           min_area_um2=params.puncta_min_area_um2,
                           smooth_px=params.puncta_smooth_px)
        row.update({f"shape_{k}": v for k, v in sf.items()})
        if params.shape_stability:
            ss = stability_scan(gfp_img, roi, acq.pixel_size_nm,
                                min_area_um2=params.puncta_min_area_um2,
                                smooth_px=params.puncta_smooth_px)
            for m in ("tubule_length_per_area", "mean_branch_length_um",
                      "junctions_per_um", "tubularity_index"):
                row[f"shape_{m}_cv"] = ss[m]["cv"]

    return {"row": row, "gfp": gfp_img, "autofluor": af_img, "residual": resid,
            "roi": roi, "labels": lbl, "acq": acq,
            "per_object": pm}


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
                       residual_summary: dict):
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
        fh.write(f"\nACCEPTED ACQUISITION MISMATCHES ({len(warnings_seen)})\n")
        for w in warnings_seen or ["  none"]:
            fh.write(f"  {w}\n")
