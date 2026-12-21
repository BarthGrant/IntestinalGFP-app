"""Batch runner shared by the window and the command line."""

from __future__ import annotations

import os
import re
import csv
import time

import numpy as np

from .units import collect_inputs, find_units
from .pipeline import (Params, PSFProvider, prepare_unit, finish_image, save_outputs, set_slice,
                       write_run_settings, safe_name, DECON_DIR, unit_stem)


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
    GENERIC = {"raw", "unmixed", "not best", "best", "images", "czi", "data", "stacks", "stk"}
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
            out[row["file"]] = {
                "roi": num(row.get("roi_threshold")),
                "puncta": num(row.get("puncta_threshold")),
                "upper": num(row.get("puncta_threshold_upper")),
                "method": (row.get("puncta_method") or "threshold").strip(),
                "prob_cut": num(row.get("classifier_cutoff")),
                "classifier": ((lambda c: c if os.path.isabs(c) else os.path.join(base, c))(
                    row["classifier_file"].strip()) if (row.get("classifier_file") or "").strip()
                    else None),
                "mask": (m if os.path.isabs(m) else os.path.join(base, m)) if m else None,
                "outline_how": (row.get("outline_how") or "").strip(),
                "slice": (lambda v: int(v) if v and v >= 1 else None)(num(row.get("slice")))}
    return out


def save_outline(mask: np.ndarray, outdir: str, stem: str, pixel_size_nm: float) -> str:
    """Write a drawn outline as an 8-bit TIFF (255 inside), with its pixel size."""
    import tifffile
    d = os.path.join(outdir, "rois")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{stem}_outline.tif")
    px_per_um = 1000.0 / pixel_size_nm
    tifffile.imwrite(p, (np.asarray(mask, bool) * 255).astype(np.uint8), imagej=True,
                     resolution=(px_per_um, px_per_um), metadata={"unit": "um", "axes": "YX"})
    return p


def write_thresholds(outdir: str, used: list):
    """Write thresholds.csv: this run's outlines, plus any earlier ones in the file for
    images this run has not reached (so stopping part-way loses nothing)."""
    path = os.path.join(outdir, "thresholds.csv")
    mine = {u["file"] for u in used}
    keep = []
    if os.path.exists(path):
        try:
            with open(path, newline="", encoding="utf-8-sig") as fh:
                keep = [r for r in csv.DictReader(fh) if r.get("file") and r["file"] not in mine]
        except Exception:
            keep = []
    rows = used + keep
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path + ".part"
    with open(tmp, "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=keys)
        wtr.writeheader()
        wtr.writerows(rows)
    os.replace(tmp, path)


def _write_excluded(outdir: str, excluded: list):
    """excluded.csv: images left out during the review, and why."""
    with open(os.path.join(outdir, "excluded.csv"), "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=["file", "condition", "reason", "quality_flags"])
        wtr.writeheader()
        wtr.writerows(excluded)


def load_outline(path: str) -> np.ndarray:
    import tifffile
    return tifffile.imread(path) > 0


def run_batch(files: list, params: Params, outdir: str,
              conditions: "dict | None" = None, progress=None, on_warning=None,
              per_object_csv: bool = True, review=None,
              thresholds: "dict | None" = None, classifier=None,
              decon_progress=None, search_dirs=(), conditions_by_label: "dict | None" = None,
              on_phase=None) -> dict:
    """Analyse spectral (lambda) .czi images (files or folders) and write all outputs
    into ``outdir``.

    Every image needs a hand-drawn outline: from ``thresholds`` (an earlier run's
    thresholds.csv, see ``read_thresholds``) or drawn in ``review(prep, index,
    total)``, which returns ``{'action': 'accept', 'mask', 'puncta', 'upper', ...}``,
    ``{'action': 'skip'}`` or ``{'action': 'stop'}``.  Images with neither are
    skipped.  ``conditions`` maps a unit's source (its .czi file) to a condition name; ``conditions_by_label`` (unit
    label -> condition) overrides it.  ``thresholds.csv`` is rewritten after every
    image, so a run that is stopped or quits can be continued later.  ``on_phase(name,
    seconds)`` is called when the unmixing phase ends ('deconvolved') and at the
    end ('done').
    """
    os.makedirs(outdir, exist_ok=True)
    conditions = conditions or {}
    thresholds = thresholds or {}
    rows, skipped, warns, outputs, per_obj, used, qc_paths = [], [], [], [], [], [], []
    excluded = []
    stopped = False
    clf_saved, clf_loaded, clf_used = {}, {}, []
    seen = {}

    def _warn(msg):
        warns.append(msg)
        if on_warning:
            on_warning(msg)

    def _image_warn(msg):
        name_part, _, text = msg.partition(": ")
        key = text or msg
        seen[key] = seen.get(key, 0) + 1
        warns.append(msg)
        if on_warning and seen[key] == 1:
            on_warning(msg + ("  (reported once; applies to further images too)" if text else ""))

    def _clf_file(c):
        key = (id(c), c.revision)
        if key not in clf_saved:
            os.makedirs(os.path.join(outdir, "classifiers"), exist_ok=True)
            rel = os.path.join("classifiers", f"classifier_{len(clf_saved) + 1}.joblib")
            c.save(os.path.join(outdir, rel))
            clf_saved[key] = rel
            clf_used.append((rel, c.summary()))
        return clf_saved[key]

    psfs = PSFProvider(params, on_warning=_warn)
    try:
        units = find_units(collect_inputs(files), search_dirs)
    except Exception as exc:
        raise RuntimeError(f"could not read the chosen files: {exc}")
    if not units:
        raise RuntimeError("no spectral (lambda) .czi images among the chosen files")
    n_units = len(units)
    done_units = []
    k_img = 0

    # Phase 1: read and unmix every image before any outline is drawn, so the outlines
    # can then be drawn one after another.
    prepared = []
    n_reused = 0
    mvox_new = 0.0
    decon_dir = os.path.join(outdir, DECON_DIR)
    names = [u.label for u in units]
    dup = {n for n in names if names.count(n) > 1}     # same name in different folders
    t0 = time.time()
    for i, unit in enumerate(units):
        if progress:
            eta = ""
            if i:
                left = (time.time() - t0) / i * (n_units - i)
                eta = (f" (about {left / 60:.0f} min left)" if left >= 90
                       else f" (about {left:.0f} s left)")
            progress(i, n_units, unit.label + eta)
        try:
            preps = prepare_unit(unit, params, psfs, on_warning=_image_warn,
                                 progress=decon_progress, decon_dir=decon_dir,
                                 stem=unit_stem(unit, unit.label in dup))
        except Exception as exc:
            skipped.append((unit.label, str(exc)))
            _warn(f"SKIPPED {unit.label}: {exc}")
            continue
        if preps:
            mvox_new += preps[0]["n_z"] * preps[0]["gfp"].size / 1e6
        done_units.append(unit)
        prepared.append((unit, preps))
    n_imgs = sum(len(p) for _, p in prepared)
    el = time.time() - t0
    took = f"{el / 60:.1f} min" if el >= 90 else f"{el:.0f} s"
    if progress:
        what = f"unmixed {len(prepared)}"
        progress(n_units, n_units, f"{what} of {n_units} image(s) in {took}; "
                                   f"{n_imgs} image(s) to outline")
    if on_phase:
        try:
            on_phase("deconvolved", el, {"mvox": mvox_new, "reused": n_reused})
        except TypeError:
            on_phase("deconvolved", el)

    # Phase 2: outlines (drawn, or re-used from an earlier run) and puncta.  A blind
    # review shows the images in a random order (and the review window hides their
    # names and conditions); the outputs are put back in the usual order afterwards.
    review_order = [(unit, [prep]) for unit, preps in prepared for prep in preps]
    orig_index = {id(prep): k for k, (_, (prep,)) in enumerate(review_order)}
    if getattr(params, "blind_review", False):
        import random
        random.SystemRandom().shuffle(review_order)
    row_index = []
    pos = -1
    for unit, preps in review_order:
        for prep in preps:
            pos += 1
            name = prep["label"]
            punc_t = upper = mask = None
            use_clf, cut = None, None
            source = "auto"
            outline_how = ""
            rec = thresholds.get(name) or thresholds.get(os.path.basename(name))
            if rec:
                punc_t, upper = rec.get("puncta"), rec.get("upper")
                if rec.get("method") == "classifier" and rec.get("classifier"):
                    cp = rec["classifier"]
                    try:
                        if cp not in clf_loaded:
                            from .classifier import PunctaClassifier
                            clf_loaded[cp] = PunctaClassifier.load(cp)
                        use_clf, cut = clf_loaded[cp], rec.get("prob_cut")
                    except Exception as exc:
                        skipped.append((name, f"could not load its classifier: {exc}"))
                        _warn(f"SKIPPED {name}: could not load its classifier {cp}: {exc}")
                        continue
                if rec.get("mask"):
                    try:
                        mask = load_outline(rec["mask"])
                    except Exception as exc:
                        _warn(f"{name}: could not read its drawn outline {rec['mask']}: {exc}")
                        mask = None
                source = "earlier run"
                outline_how = rec.get("outline_how") or "re-used from an earlier run"
                if rec.get("slice") and prep.get("slice_fn") is not None:
                    try:
                        set_slice(prep, rec["slice"] - 1, params)   # the slice used then
                    except Exception as exc:
                        _warn(f"{name}: could not use slice {rec['slice']} from the earlier run ({exc})")
            if mask is None and review is not None:
                decision = review(prep, pos, n_imgs)
                act = decision.get("action")
                if act == "stop":
                    stopped = True
                    break
                if act == "skip":
                    why = decision.get("reason") or "skipped during review"
                    skipped.append((name, f"excluded: {why}" if decision.get("reason") else why))
                    excluded.append(dict(file=name, condition=(conditions_by_label or {}).get(
                        unit.label, conditions.get(unit.source, "")), reason=why,
                        quality_flags="; ".join(t for t, _ in prep.get("qc", []))))
                    _write_excluded(outdir, excluded)
                    _warn(f"EXCLUDED {name}: {why}")
                    continue
                outline_how = decision.get("outline_how", "drawn by hand")
                mask = decision.get("mask")
                punc_t, upper = decision.get("puncta"), decision.get("upper")
                use_clf, cut = None, None
                if decision.get("method") == "classifier":
                    use_clf, cut = decision["classifier"], decision.get("prob_cut")
                source = "by hand"
            elif mask is None and classifier is not None:
                pass
            if mask is None:
                skipped.append((name, "no outline drawn"))
                _warn(f"SKIPPED {name}: no outline drawn (outlines are drawn by hand in "
                      f"the review window, or re-used from an earlier run)")
                continue
            if use_clf is None and classifier is not None and punc_t is None and upper is None:
                use_clf, cut = classifier, None
            k_img += 1
            try:
                res = finish_image(prep, params, None, punc_t,
                                   mode="recorded" if source == "earlier run" else "manual",
                                   roi_mask=mask, puncta_upper=upper,
                                   classifier=use_clf, prob_cut=cut)
            except Exception as exc:
                skipped.append((name, str(exc)))
                _warn(f"SKIPPED {name}: {exc}")
                continue
            r = res["row"]
            stem = prep.get("stem") or safe_name(name.replace(".nd", ""))
            mp = save_outline(mask, outdir, stem, prep["acq"].pixel_size_nm)
            used.append(dict(file=name, set=source, outline="drawn", outline_how=outline_how,
                             outline_mask=os.path.relpath(mp, outdir),
                             roi_threshold="", puncta_threshold=r["puncta_threshold"],
                             puncta_threshold_upper=r["puncta_threshold_upper"],
                             puncta_method=r["puncta_method"],
                             classifier_cutoff=r["classifier_cutoff"],
                             classifier_file=_clf_file(use_clf) if use_clf is not None else "",
                             puncta_threshold_auto=r["puncta_threshold_auto"],
                             puncta_k_sigma_effective=r["puncta_k_sigma_effective"],
                             slice=(prep["z"] + 1) if prep.get("slice_fn") is not None else ""))
            r["condition"] = (conditions_by_label or {}).get(unit.label,
                                                             conditions.get(unit.source, ""))
            r["image_stem"] = stem
            r["outline_how"] = outline_how
            rows.append(r)
            row_index.append(orig_index[id(prep)])
            write_thresholds(outdir, used)        # after every image: a stopped run resumes
            written = save_outputs(res, os.path.join(outdir, "images"), stem, params)
            outputs += written
            qc_paths.append((next((w for w in written if w.endswith("_QC.png")), ""),
                             next((w for w in written if w.endswith("_outline.png")), "")))
            if per_object_csv:
                po = res["per_object"]
                for j in range(len(po["area_um2"])):
                    per_obj.append(dict(_k=orig_index[id(prep)], file=name, condition=r["condition"], object_id=j + 1,
                                        **{k: float(po[k][j]) for k in po}))
            for k in ("gfp", "gfp_seg", "autofluor", "roi_smoothed", "raw_proj", "dapi",
                      "decon_stack", "exclude_fn", "slice_fn"):
                prep[k] = None          # free memory once an image is finished
        if stopped:
            break
    if progress:
        progress(n_units, n_units, "stopped" if stopped else "done")
    if stopped:
        _warn(f"run stopped from the review after {len(rows)} image(s); outputs cover only those")
    if not rows:
        if stopped:
            raise RunStopped("run stopped before any image was analysed")
        raise RuntimeError("no images could be analysed: " + (skipped[0][1] if skipped else
                                                               "see the messages"))
    calib = {(r["pixel_size_nm"], r["z_step_um"], r.get("n_bands")) for r in rows}
    if len({c[:2] for c in calib}) > 1:
        _warn("the images in this run have different pixel sizes or z steps; puncta counts "
              "and areas can be compared, but intensities only between images taken alike")

    # back into the usual order (it differs only after a blind review)
    srt = sorted(range(len(rows)), key=lambda i: row_index[i])
    rows = [rows[i] for i in srt]
    qc_paths = [qc_paths[i] for i in srt] if len(qc_paths) == len(srt) else qc_paths
    per_obj.sort(key=lambda d: d["_k"])
    for d in per_obj:
        d.pop("_k", None)
    write_thresholds(outdir, used)
    with open(os.path.join(outdir, "per_animal.csv"), "w", newline="") as fh:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        wtr = csv.DictWriter(fh, fieldnames=keys)
        wtr.writeheader()
        wtr.writerows(rows)
    if per_obj:
        with open(os.path.join(outdir, "per_object.csv"), "w", newline="") as fh:
            wtr = csv.DictWriter(fh, fieldnames=list(per_obj[0].keys()))
            wtr.writeheader()
            wtr.writerows(per_obj)
    write_run_settings(os.path.join(outdir, "run_settings.txt"), params, psfs.describe(),
                       done_units, conditions, warns, used)
    if decon_dir and os.path.isdir(decon_dir):
        with open(os.path.join(outdir, "run_settings.txt"), "a") as fh:
            fh.write(f"\nUNMIXED STACKS\n  {DECON_DIR}/<name>_unmixed.tif (the measured "
                     f"component, 32-bit, calibrated; a .json beside each says how it was "
                     f"made), for figure panels\n")
    if clf_used:
        with open(os.path.join(outdir, "run_settings.txt"), "a") as fh:
            fh.write(f"\nPUNCTA CLASSIFIERS ({len(clf_used)}; only load classifier files you trust)\n")
            for rel, summ in clf_used:
                fh.write(f"  {rel}: {summ}\n")
    if on_phase:
        on_phase("done", 0.0)
    methods = ""
    try:
        from .methods import methods_text
        methods = methods_text(params, rows, psfs.describe(), excluded)
        with open(os.path.join(outdir, "methods.txt"), "w", encoding="utf-8") as fh:
            fh.write(methods + "\n")
    except Exception as exc:
        warns.append(f"could not write methods.txt: {exc}")
    report = ""
    try:
        from .report import write_report
        report = write_report(outdir, rows, qc_paths, psfs.describe(), params, skipped, warns,
                              excluded=excluded, methods=methods)
    except Exception as exc:
        warns.append(f"could not write report.html: {exc}")
    return {"rows": rows, "skipped": skipped, "warnings": warns, "outputs": outputs,
            "stopped": stopped, "thresholds": used, "report": report}
