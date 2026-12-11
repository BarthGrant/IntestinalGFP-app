"""Batch runner shared by the GUI and the CLI."""

from __future__ import annotations

import os
import re
import csv

import numpy as np

from .references import ReferenceSet
from .pipeline import Params, prepare_image, finish_image, save_outputs, write_run_settings


def group_by_prefix(files: list) -> dict:
    """Condition from the part of the filename before the last '-' or '_'."""
    out = {}
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        m = re.match(r"^(.*?)[-_]\d+$", stem)
        out[f] = m.group(1) if m else stem
    return out


def group_by_folder(files: list) -> dict:
    """Condition from the name of the containing folder.

    Falls back to the grandparent when files sit in a sub-folder such as
    'not best' or 'raw' that is clearly not a condition name.
    """
    GENERIC = {"raw", "unmixed", "not best", "best", "images", "czi", "data"}
    out = {}
    for f in files:
        parent = os.path.basename(os.path.dirname(os.path.abspath(f)))
        if parent.lower() in GENERIC:
            parent = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(f))))
        out[f] = parent
    return out


class RunStopped(Exception):
    """The user stopped a run from the threshold review."""


def read_thresholds(path: str) -> dict:
    """``{file name: {'roi', 'puncta', 'mask'}}`` from a thresholds.csv.

    'roi' and 'puncta' are thresholds (None = automatic for that step); 'mask' is the
    path of a hand-drawn outline saved by that run (None if the outline was thresholded).
    """
    def num(v):
        try:
            x = float(v)
            return x if np.isfinite(x) else None
        except (TypeError, ValueError):
            return None
    base = os.path.dirname(os.path.abspath(path))
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if not row.get("file"):
                continue
            m = (row.get("outline_mask") or "").strip()
            out[os.path.basename(row["file"])] = {
                "roi": num(row.get("roi_threshold")),
                "puncta": num(row.get("puncta_threshold")),
                "upper": num(row.get("puncta_threshold_upper")),
                "mask": (m if os.path.isabs(m) else os.path.join(base, m)) if m else None}
    return out


def save_outline(mask: np.ndarray, outdir: str, stem: str, pixel_size_nm: float) -> str:
    """Write a drawn outline as an 8-bit TIFF (255 inside), with its pixel size."""
    import tifffile
    d = os.path.join(outdir, "rois")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{stem}_outline.tif")
    px_per_cm = 1e7 / pixel_size_nm
    tifffile.imwrite(p, (np.asarray(mask, bool) * 255).astype(np.uint8),
                     resolution=(px_per_cm, px_per_cm), resolutionunit="CENTIMETER",
                     metadata={"unit": "um", "axes": "YX"})
    return p


def load_outline(path: str) -> np.ndarray:
    import tifffile
    return tifffile.imread(path) > 0


def run_batch(files: list, refset: ReferenceSet, params: Params, outdir: str,
              conditions: "dict | None" = None, progress=None, on_warning=None,
              per_object_csv: bool = True, review=None,
              thresholds: "dict | None" = None) -> dict:
    """Analyse a list of CZI files and write all outputs into ``outdir``.

    ``review(prep, index, total)``, if given, is called for each image after unmixing
    and returns ``{'action': 'accept', 'roi': float, 'puncta': float}``,
    ``{'action': 'skip'}``, ``{'action': 'auto_rest'}`` (accept the automatic
    thresholds for this and every later image) or ``{'action': 'stop'}``.
    The accept dict may also carry ``'mask'``: an outline drawn by hand, which replaces
    the thresholded outline and is saved under ``rois/``.
    ``thresholds`` maps file names to ``{'roi', 'puncta', 'mask'}`` (from
    ``read_thresholds``) re-used from an earlier run; an image not listed there is
    reviewed, or analysed automatically.
    The thresholds used for every image are written to ``thresholds.csv``.

    Returns ``{'rows', 'skipped', 'warnings', 'outputs', 'residual_summary', 'stopped'}``.
    """
    os.makedirs(outdir, exist_ok=True)
    conditions = conditions or {}
    thresholds = thresholds or {}
    rows, skipped, warns, outputs, per_obj, used = [], [], [], [], [], []
    stopped = False
    reviewing_off = False

    def _warn(msg):
        warns.append(msg)
        if on_warning:
            on_warning(msg)

    for w in refset.check_quality(angle_warn=params.angle_warn_deg,
                                  stale_days=params.stale_days):
        _warn(f"reference set '{refset.name}': {w}")

    for i, f in enumerate(files):
        if progress:
            progress(i, len(files), os.path.basename(f))
        name = os.path.basename(f)
        try:
            prep = prepare_image(f, refset, params, on_warning=_warn)
        except Exception as exc:          # refusal or unreadable file
            skipped.append((f, str(exc)))
            _warn(f"SKIPPED {name}: {exc}")
            continue
        roi_t = punc_t = upper = mask = None
        source = "auto"
        if name in thresholds:
            rec = thresholds[name]
            if not isinstance(rec, dict):            # (roi, puncta) tuples
                rec = {"roi": rec[0], "puncta": rec[1], "mask": None}
            roi_t, punc_t, upper = rec.get("roi"), rec.get("puncta"), rec.get("upper")
            if rec.get("mask"):
                try:
                    mask = load_outline(rec["mask"])
                except Exception as exc:
                    skipped.append((f, f"could not read its drawn outline: {exc}"))
                    _warn(f"SKIPPED {name}: could not read its drawn outline "
                          f"{rec['mask']}: {exc}")
                    continue
            source = ("earlier run" if (roi_t is not None or punc_t is not None
                                        or upper is not None or mask is not None)
                      else "auto")
        elif review is not None and not reviewing_off:
            decision = review(prep, i, len(files))
            act = decision.get("action")
            if act == "stop":
                stopped = True
                break
            if act == "skip":
                skipped.append((f, "skipped during threshold review"))
                _warn(f"SKIPPED {name}: skipped during threshold review")
                continue
            if act == "auto_rest":
                reviewing_off = True
            else:
                roi_t, punc_t = decision.get("roi"), decision.get("puncta")
                mask, upper = decision.get("mask"), decision.get("upper")
                source = ("by hand" if (roi_t is not None or punc_t is not None
                                        or upper is not None or mask is not None)
                          else "auto")
        try:
            res = finish_image(prep, params, roi_t, punc_t,
                               mode="recorded" if source == "earlier run" else "manual",
                               roi_mask=mask, puncta_upper=upper)
        except Exception as exc:
            skipped.append((f, str(exc)))
            _warn(f"SKIPPED {name}: {exc}")
            continue
        r = res["row"]
        stem0 = os.path.splitext(name)[0]
        mask_rel = ""
        if mask is not None:
            mp = save_outline(mask, outdir, stem0, prep["acq"].pixel_size_nm)
            mask_rel = os.path.relpath(mp, outdir)
        used.append(dict(file=name, set=source, outline=r["outline_mode"],
                         outline_mask=mask_rel, roi_threshold=r["roi_threshold"],
                         puncta_threshold=r["puncta_threshold"],
                         puncta_threshold_upper=r["puncta_threshold_upper"],
                         roi_threshold_auto=r["roi_threshold_auto"],
                         puncta_threshold_auto=r["puncta_threshold_auto"],
                         puncta_k_sigma_effective=r["puncta_k_sigma_effective"]))
        stem = os.path.splitext(os.path.basename(f))[0]
        res["row"]["condition"] = conditions.get(f, "")
        rows.append(res["row"])
        outputs += save_outputs(res, os.path.join(outdir, "images"), stem, params)
        if per_object_csv:
            po = res["per_object"]
            for j in range(len(po["area_um2"])):
                per_obj.append(dict(file=stem, condition=res["row"]["condition"],
                                    object_id=j + 1,
                                    **{k: float(po[k][j]) for k in po}))
    if progress:
        progress(len(files), len(files), "stopped" if stopped else "done")
    if stopped:
        _warn(f"run stopped from the threshold review after {len(rows)} image(s); "
              f"outputs cover only those")

    if not rows:
        if stopped:
            raise RunStopped("run stopped before any image was analysed")
        raise RuntimeError("no images could be analysed; see warnings for why")

    with open(os.path.join(outdir, "thresholds.csv"), "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(used[0].keys()))
        wtr.writeheader()
        for u in used:
            wtr.writerow(u)

    # per-condition median residual, so granule spectra can be compared across groups
    resid_summary = {}
    conds = sorted({r["condition"] for r in rows})
    for c in conds:
        v = [r["residual_fraction_in_roi"] for r in rows
             if r["condition"] == c and np.isfinite(r["residual_fraction_in_roi"])]
        if v:
            resid_summary[c or "(ungrouped)"] = float(np.median(v))
    allv = [r["residual_fraction_in_roi"] for r in rows
            if np.isfinite(r["residual_fraction_in_roi"])]
    batch_median = float(np.median(allv)) if allv else float("nan")
    resid_summary["ALL"] = batch_median
    for r in rows:
        rr = r["residual_fraction_in_roi"]
        r["residual_flag"] = ("HIGH" if np.isfinite(rr) and rr > 1.5 * batch_median else "")

    keys = list(rows[0].keys())
    with open(os.path.join(outdir, "per_animal.csv"), "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=keys)
        wtr.writeheader()
        for r in rows:
            wtr.writerow(r)
    if per_obj:
        with open(os.path.join(outdir, "per_object.csv"), "w", newline="") as fh:
            wtr = csv.DictWriter(fh, fieldnames=list(per_obj[0].keys()))
            wtr.writeheader()
            for r in per_obj:
                wtr.writerow(r)

    write_run_settings(os.path.join(outdir, "run_settings.txt"), refset, params,
                       [os.path.basename(f) for f in files],
                       {os.path.basename(k): v for k, v in conditions.items()},
                       warns, resid_summary, used)

    return {"rows": rows, "skipped": skipped, "warnings": warns,
            "outputs": outputs, "residual_summary": resid_summary, "stopped": stopped,
            "thresholds": used}
