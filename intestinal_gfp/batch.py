"""Batch runner shared by the GUI and the CLI."""

from __future__ import annotations

import os
import re
import csv

import numpy as np

from .references import ReferenceSet
from .pipeline import Params, analyse_image, save_outputs, write_run_settings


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


def run_batch(files: list, refset: ReferenceSet, params: Params, outdir: str,
              conditions: "dict | None" = None, progress=None, on_warning=None,
              per_object_csv: bool = True) -> dict:
    """Analyse a list of CZI files and write all outputs into ``outdir``.

    Returns ``{'rows', 'skipped', 'warnings', 'outputs', 'residual_summary'}``.
    """
    os.makedirs(outdir, exist_ok=True)
    conditions = conditions or {}
    rows, skipped, warns, outputs, per_obj = [], [], [], [], []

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
        try:
            res = analyse_image(f, refset, params, on_warning=_warn)
        except Exception as exc:          # refusal or unreadable file
            skipped.append((f, str(exc)))
            _warn(f"SKIPPED {os.path.basename(f)}: {exc}")
            continue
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
        progress(len(files), len(files), "done")

    if not rows:
        raise RuntimeError("no images could be analysed; see warnings for why")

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
                       warns, resid_summary)

    return {"rows": rows, "skipped": skipped, "warnings": warns,
            "outputs": outputs, "residual_summary": resid_summary}
