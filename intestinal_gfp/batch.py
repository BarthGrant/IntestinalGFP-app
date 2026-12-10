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
    """``{file name: (roi_threshold, puncta_threshold)}`` from a thresholds.csv.

    Either column may be blank, meaning automatic for that step.
    """
    def num(v):
        try:
            x = float(v)
            return x if np.isfinite(x) else None
        except (TypeError, ValueError):
            return None
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row.get("file"):
                out[os.path.basename(row["file"])] = (num(row.get("roi_threshold")),
                                                      num(row.get("puncta_threshold")))
    return out


def run_batch(files: list, refset: ReferenceSet, params: Params, outdir: str,
              conditions: "dict | None" = None, progress=None, on_warning=None,
              per_object_csv: bool = True, review=None,
              thresholds: "dict | None" = None) -> dict:
    """Analyse a list of CZI files and write all outputs into ``outdir``.

    ``review(prep, index, total)``, if given, is called for each image after unmixing
    and returns ``{'action': 'accept', 'roi': float, 'puncta': float}``,
    ``{'action': 'skip'}``, ``{'action': 'auto_rest'}`` (accept the automatic
    thresholds for this and every later image) or ``{'action': 'stop'}``.
    ``thresholds`` maps file names to ``(roi, puncta)`` thresholds re-used from an
    earlier run; an image not listed there is reviewed, or analysed automatically.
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
        roi_t = punc_t = None
        source = "auto"
        if name in thresholds:
            roi_t, punc_t = thresholds[name]
            source = "earlier run" if (roi_t is not None or punc_t is not None) else "auto"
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
                source = "by hand" if (roi_t is not None or punc_t is not None) else "auto"
        try:
            res = finish_image(prep, params, roi_t, punc_t,
                               mode="recorded" if source == "earlier run" else "manual")
        except Exception as exc:
            skipped.append((f, str(exc)))
            _warn(f"SKIPPED {name}: {exc}")
            continue
        r = res["row"]
        used.append(dict(file=name, set=source, roi_threshold=r["roi_threshold"],
                         puncta_threshold=r["puncta_threshold"],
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
