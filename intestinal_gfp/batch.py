"""Batch runner shared by the GUI and the CLI."""

from __future__ import annotations

import os
import re
import csv

import numpy as np

from .references import ReferenceSet
from .pipeline import (Params, prepare_image, finish_image, save_outputs,
                       write_run_settings, image_units, safe_name)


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
                "method": (row.get("puncta_method") or "threshold").strip(),
                "prob_cut": num(row.get("classifier_cutoff")),
                "classifier": ((lambda c: c if os.path.isabs(c) else os.path.join(base, c))(
                    row["classifier_file"].strip()) if (row.get("classifier_file") or "").strip()
                    else None),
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
              thresholds: "dict | None" = None, classifier=None) -> dict:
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
    ``classifier`` (a trained PunctaClassifier) finds the puncta in every image that is
    not reviewed or listed in ``thresholds``.  A review decision may instead carry
    ``'method': 'classifier'`` with ``'classifier'`` and ``'prob_cut'``, or the action
    ``'classifier_rest'`` (this and every later image: automatic region, that
    classifier and cutoff).  Each classifier version used is saved under
    ``classifiers/`` and named for each image in thresholds.csv.

    Returns ``{'rows', 'skipped', 'warnings', 'outputs', 'residual_summary', 'stopped'}``.
    """
    os.makedirs(outdir, exist_ok=True)
    conditions = conditions or {}
    thresholds = thresholds or {}
    rows, skipped, warns, outputs, per_obj, used = [], [], [], [], [], []
    qc_paths = []
    stopped = False
    reviewing_off = False
    rest_clf = None                    # (classifier, cutoff) for 'classifier_rest'
    clf_saved = {}                     # (id, revision) -> relative path
    clf_loaded = {}                    # path -> PunctaClassifier
    clf_used = []                      # (relative path, summary)

    def _clf_file(c):
        key = (id(c), c.revision)
        if key not in clf_saved:
            d = os.path.join(outdir, "classifiers")
            os.makedirs(d, exist_ok=True)
            rel = os.path.join("classifiers", f"classifier_{len(clf_saved) + 1}.joblib")
            c.save(os.path.join(outdir, rel))
            clf_saved[key] = rel
            clf_used.append((rel, c.summary()))
        return clf_saved[key]

    seen_msgs = {}

    def _warn(msg):
        warns.append(msg)
        if on_warning:
            on_warning(msg)

    def _image_warn(msg):
        """Per-image advisories: the same message for many images is reported in full
        once, then only counted (all are kept in run_settings.txt)."""
        name_part, _, text = msg.partition(": ")
        key = text or msg
        seen_msgs[key] = seen_msgs.get(key, 0) + 1
        warns.append(msg)
        if on_warning and seen_msgs[key] == 1:
            on_warning(msg + ("  (reported once; applies to further images too)"
                              if text else ""))

    for w in refset.check_quality(angle_warn=params.angle_warn_deg,
                                  stale_days=params.stale_days):
        _warn(f"reference set '{refset.name}': {w}")

    controls = None
    if params.af_source == "controls":
        from .autofluor import ControlAutofluorescence
        if not params.af_control_files:
            raise ValueError("autofluorescence from control images was chosen, but no "
                             "control images were given")
        controls = ControlAutofluorescence.from_files(params.af_control_files)
        _warn(f"autofluorescence spectrum from {controls.describe()}")
    elif params.af_source == "per_image":
        _warn("autofluorescence spectrum estimated from each image's own granule pixels")

    # z-stacks analysed slice by slice and time series become several units per file
    units = []
    for f in files:
        try:
            units += image_units(f, params)
        except Exception as exc:
            skipped.append((f, str(exc)))
            _warn(f"SKIPPED {os.path.basename(f)}: {exc}")
    n_units = len(units)

    for i, unit in enumerate(units):
        f, name = unit["path"], unit["label"]
        if progress:
            progress(i, n_units, name)
        try:
            prep = prepare_image(unit, refset, params, on_warning=_image_warn,
                                 autofluor_controls=controls)
        except Exception as exc:          # refusal or unreadable file
            skipped.append((name, str(exc)))
            _warn(f"SKIPPED {name}: {exc}")
            continue
        roi_t = punc_t = upper = mask = None
        use_clf, cut = None, None
        source = "auto"
        if name in thresholds:
            rec = thresholds[name]
            if not isinstance(rec, dict):            # (roi, puncta) tuples
                rec = {"roi": rec[0], "puncta": rec[1], "mask": None}
            roi_t, punc_t, upper = rec.get("roi"), rec.get("puncta"), rec.get("upper")
            if rec.get("method") == "classifier":
                cp = rec.get("classifier")
                try:
                    if cp not in clf_loaded:
                        from .classifier import PunctaClassifier
                        clf_loaded[cp] = PunctaClassifier.load(cp)
                        if clf_loaded[cp].retrained_on_load:
                            _warn(f"classifier {cp} was retrained from its saved pixels when "
                                  f"loaded ({clf_loaded[cp].retrained_on_load}); results can "
                                  f"differ slightly from the original run")
                    use_clf, cut = clf_loaded[cp], rec.get("prob_cut")
                except Exception as exc:
                    skipped.append((f, f"could not load its classifier: {exc}"))
                    _warn(f"SKIPPED {name}: could not load its classifier {cp}: {exc}")
                    continue
            if rec.get("mask"):
                try:
                    mask = load_outline(rec["mask"])
                except Exception as exc:
                    skipped.append((f, f"could not read its drawn outline: {exc}"))
                    _warn(f"SKIPPED {name}: could not read its drawn outline "
                          f"{rec['mask']}: {exc}")
                    continue
            source = ("earlier run" if (roi_t is not None or punc_t is not None
                                        or upper is not None or mask is not None
                                        or use_clf is not None)
                      else "auto")
        elif review is not None and not reviewing_off:
            decision = review(prep, i, n_units)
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
            elif act == "classifier_rest":
                reviewing_off = True
                rest_clf = (decision["classifier"], decision.get("prob_cut"))
                use_clf, cut = rest_clf
                roi_t, mask = decision.get("roi"), decision.get("mask")   # this image
                source = "by hand"
            else:
                roi_t, punc_t = decision.get("roi"), decision.get("puncta")
                mask, upper = decision.get("mask"), decision.get("upper")
                if decision.get("method") == "classifier":
                    use_clf, cut = decision["classifier"], decision.get("prob_cut")
                source = ("by hand" if (roi_t is not None or punc_t is not None
                                        or upper is not None or mask is not None
                                        or use_clf is not None)
                          else "auto")
        elif rest_clf is not None:
            use_clf, cut = rest_clf
            source = "classifier"
        elif classifier is not None:
            use_clf, cut = classifier, None
            source = "classifier"
        try:
            res = finish_image(prep, params, roi_t, punc_t,
                               mode="recorded" if source == "earlier run" else "manual",
                               roi_mask=mask, puncta_upper=upper,
                               classifier=use_clf, prob_cut=cut)
        except Exception as exc:
            skipped.append((f, str(exc)))
            _warn(f"SKIPPED {name}: {exc}")
            continue
        r = res["row"]
        stem0 = safe_name(os.path.splitext(os.path.basename(f))[0] +
                          name[len(os.path.basename(f)):])
        mask_rel = ""
        if mask is not None:
            mp = save_outline(mask, outdir, stem0, prep["acq"].pixel_size_nm)
            mask_rel = os.path.relpath(mp, outdir)
        used.append(dict(file=name, set=source, outline=r["outline_mode"],
                         outline_mask=mask_rel, roi_threshold=r["roi_threshold"],
                         puncta_threshold=r["puncta_threshold"],
                         puncta_threshold_upper=r["puncta_threshold_upper"],
                         puncta_method=r["puncta_method"],
                         classifier_cutoff=r["classifier_cutoff"],
                         classifier_file=(_clf_file(use_clf) if use_clf is not None else ""),
                         roi_threshold_auto=r["roi_threshold_auto"],
                         puncta_threshold_auto=r["puncta_threshold_auto"],
                         puncta_k_sigma_effective=r["puncta_k_sigma_effective"]))
        stem = stem0
        res["row"]["condition"] = conditions.get(f, "")
        rows.append(res["row"])
        written = save_outputs(res, os.path.join(outdir, "images"), stem, params)
        outputs += written
        qc_paths.append(next((w for w in written if w.endswith("_QC.png")), ""))
        if per_object_csv:
            po = res["per_object"]
            for j in range(len(po["area_um2"])):
                per_obj.append(dict(file=stem, condition=res["row"]["condition"],
                                    object_id=j + 1,
                                    **{k: float(po[k][j]) for k in po}))
    if progress:
        progress(n_units, n_units, "stopped" if stopped else "done")
    if stopped:
        _warn(f"run stopped from the threshold review after {len(rows)} image(s); "
              f"outputs cover only those")

    acqs = {}
    for r in rows:
        acqs.setdefault((r.get("n_bands"), r.get("unmix_mode"), r.get("bands_used")), []).append(r["file"])
    if len({(k[0], k[2]) for k in acqs}) > 1:
        _warn("images in this run were taken (or unmixed) with different bands: "
              + "; ".join(f"{len(v)} with {k[0]} bands ({k[1]}, {k[2]} used)"
                          for k, v in acqs.items())
              + ". Puncta counts, areas and fractions can be compared across them, but "
                "intensities (signal means, puncta intensities) are on different scales - "
                "compare intensities only between images taken with the same settings")

    if not rows:
        if stopped:
            raise RunStopped("run stopped before any image was analysed")
        if units and len(skipped) >= n_units:
            raise RuntimeError("no images could be analysed: " + skipped[0][1])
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
    repeated = {k: v for k, v in seen_msgs.items() if v > 1}
    with open(os.path.join(outdir, "run_settings.txt"), "a") as fh:
        fh.write("\nUNMIXING\n")
        fh.write(f"  components     {', '.join(refset.component_names)}; analysed: "
                 f"{params.analysed_component or refset.signal_name}\n")
        fh.write(f"  autofluorescence from {params.af_source}"
                 + (f" ({controls.describe()})" if controls is not None else "") + "\n")
        modes = {}
        for r in rows:
            modes[r.get("unmix_mode", "exact")] = modes.get(r.get("unmix_mode", "exact"), 0) + 1
        fh.write("  band handling  " + ", ".join(f"{k}: {v} image(s)" for k, v in modes.items())
                 + "\n")
        if refset.ranges_source:
            fh.write(f"  band ranges of the reference set taken from {refset.ranges_source}\n")
        if repeated:
            fh.write("  messages repeated for several images:\n")
            for k, v in repeated.items():
                fh.write(f"    x{v}: {k}\n")
    if clf_used:
        with open(os.path.join(outdir, "run_settings.txt"), "a") as fh:
            fh.write(f"\nPUNCTA CLASSIFIERS ({len(clf_used)}; only load classifier files you trust)\n")
            for rel, summ in clf_used:
                fh.write(f"  {rel}: {summ}\n")

    report = ""
    try:
        from .report import write_report
        report = write_report(outdir, rows, qc_paths, refset, params, skipped, warns)
    except Exception as exc:                 # the report must never sink a finished run
        warns.append(f"could not write report.html: {exc}")

    return {"rows": rows, "skipped": skipped, "warnings": warns,
            "outputs": outputs, "residual_summary": resid_summary, "stopped": stopped,
            "thresholds": used, "report": report}
