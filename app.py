#!/usr/bin/env python3
"""Intestinal endosomal GFP analyser - GUI and command line.

GUI:  python app.py
CLI:  python app.py --cli --input <folder-or-files> --output <folder> [options]
"""

from __future__ import annotations

import os
import sys
import argparse
import threading
import traceback
import datetime as _dt

APP_NAME = "Intestinal endosomal GFP analyser"

# Make the bundled package importable when frozen by PyInstaller.
if getattr(sys, "frozen", False):
    sys.path.insert(0, os.path.dirname(os.path.abspath(sys.executable)))
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from intestinal_gfp import __version__
from intestinal_gfp import references as refmod
from intestinal_gfp.pipeline import Params
from intestinal_gfp.batch import run_batch, group_by_prefix, group_by_folder, RunStopped

TITLE = f"{APP_NAME} v{__version__}"
SETTINGS_FILE = os.path.join(os.path.expanduser("~"), ".intestinal_gfp_settings.json")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def collect_czis(inputs: list, recursive: bool = True) -> list:
    """Expand folders and globs into a sorted list of CZI paths."""
    out = []
    for item in inputs:
        if os.path.isdir(item):
            if recursive:
                for r, _d, fs in os.walk(item):
                    out += [os.path.join(r, f) for f in fs if f.lower().endswith(".czi")]
            else:
                out += [os.path.join(item, f) for f in os.listdir(item)
                        if f.lower().endswith(".czi")]
        elif item.lower().endswith(".czi"):
            out.append(item)
    # ZEN writes unmixed companions that hold only component planes, not raw bands
    kept = [p for p in out if "_Unmixing" not in os.path.basename(p)]
    collect_czis.last_filtered = sorted(set(out) - set(kept))
    return sorted(set(kept))


collect_czis.last_filtered = []


def load_settings() -> dict:
    import json
    try:
        with open(SETTINGS_FILE) as fh:
            return json.load(fh)
    except Exception:
        return {}


def save_settings(d: dict):
    import json
    try:
        with open(SETTINGS_FILE, "w") as fh:
            json.dump(d, fh, indent=2)
    except Exception:
        pass


def saved_ref_folder(settings: dict) -> "str | None":
    """The references folder the user chose, if it still exists and is not inside
    the program (older versions saved a path inside the build, which is read-only
    in a Mac .app and is replaced whenever the app is rebuilt)."""
    f = settings.get("ref_folder")
    if f and os.path.isdir(f) and not refmod.is_inside_program(f):
        return f
    return None


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #

def run_selftest() -> int:
    """Import everything the analysis needs and verify the maths on synthetic data.

    A frozen build can start up and still be missing a module that is only reached
    deep inside an analysis.  This exercises each one for real.
    """
    failures = []
    print(f"{TITLE} — self-test")

    mods = ["numpy", "scipy", "scipy.optimize", "scipy.ndimage", "skimage",
            "skimage.filters", "skimage.morphology", "skimage.measure",
            "skimage.segmentation", "skimage.draw", "czifile", "tifffile",
            "matplotlib", "matplotlib.backends.backend_agg",
            "intestinal_gfp.core", "intestinal_gfp.references",
            "intestinal_gfp.pipeline", "intestinal_gfp.batch", "intestinal_gfp.shape",
            "intestinal_gfp.review", "intestinal_gfp.classifier",
            "intestinal_gfp.spectra", "intestinal_gfp.autofluor", "intestinal_gfp.report",
            "intestinal_gfp.presets", "gfpstats", "gfpstats.data", "gfpstats.stats",
            "gfpstats.plot", "gfpstats.statsapp", "scipy.stats",
            "sklearn", "sklearn.ensemble", "joblib"]
    for m in mods:
        try:
            __import__(m)
        except Exception as exc:
            failures.append(f"import {m}: {exc}")
    try:
        __import__("tkinter")
        __import__("matplotlib.backends.backend_tkagg")
        print("  tkinter               available (with the Tk drawing canvas)")
    except Exception as exc:
        print(f"  tkinter               NOT available ({exc}) — GUI will not start, "
              f"--cli still works")
    try:
        __import__("intestinal_gfp.refbuilder")
    except Exception as exc:
        print(f"  reference builder     unavailable ({exc})")
    print(f"  modules               {len(mods) - len([f for f in failures])}/{len(mods)} imported")
    try:
        bf = refmod.bundled_folder()
        nb = len(refmod.list_sets(bf))
        print(f"  bundled references    {nb} set(s) in {bf}")
        if nb == 0:
            failures.append(f"no bundled reference sets found (looked in {bf})")
    except Exception as exc:
        failures.append(f"bundled references: {exc}")

    if not failures:
        import numpy as np
        from intestinal_gfp.core import (unmix, spectral_angle, condition_number,
                                         intestine_mask, segment_puncta, despike)
        from intestinal_gfp.shape import shape_factors

        rng = np.random.default_rng(0)
        refs = np.stack([np.linspace(1.0, 0.2, 14), np.linspace(0.2, 1.0, 14)])
        refs /= refs.sum(axis=1, keepdims=True)
        truth = rng.uniform(0, 50, (2, 64, 64)).astype(np.float32)
        stack = np.einsum("cb,cij->bij", refs, truth).astype(np.float32)
        got, resid = unmix(stack, refs)
        err = float(np.abs(got - truth).max())
        print(f"  unmixing recovery     max abs error {err:.2e}")
        if err > 1e-3:
            failures.append(f"unmixing recovered abundances to only {err:.2e}")
        if resid.max() > 1e-3:
            failures.append(f"residual of an exact mixture should be ~0, got {resid.max():.2e}")

        ang = spectral_angle(refs[0], refs[1])
        print(f"  spectral angle        {ang:.2f} deg   condition number "
              f"{condition_number(refs):.2f}")
        if not (10 < ang < 90):
            failures.append(f"implausible spectral angle {ang}")

        # the synthetic region must exceed the default 40 um^2 minimum ROI area,
        # which at ~99 nm/px is about 4080 pixels
        af = np.zeros((160, 160), np.float32); af[20:120, 20:120] = 30
        af += rng.normal(0, 1, af.shape).astype(np.float32)
        gfp = np.zeros((160, 160), np.float32)
        for cy, cx in [(50, 50), (60, 70), (75, 55)]:
            gfp[cy - 1:cy + 2, cx - 1:cx + 2] = 80
        roi, _, _ = intestine_mask(af, 99.0)
        lbl, _ = segment_puncta(gfp, roi, 99.0, min_area_um2=0.02)
        sf = shape_factors(gfp, roi, 99.0, min_area_um2=0.02)
        print(f"  ROI segmentation      {roi.mean()*100:.1f}% of field")
        print(f"  puncta detection      {lbl.max()} object(s) found (3 planted)")
        print(f"  shape factors         {len([k for k, v in sf.items() if v == v])} of "
              f"{len(sf)} finite")
        # thresholds set by hand: the automatic value given explicitly must reproduce
        # the automatic result, and a higher puncta cutoff must find no more objects
        roi_auto, _, thr_auto = intestine_mask(af, 99.0)
        roi_hand, _, _ = intestine_mask(af, 99.0, threshold=thr_auto)
        lbl_hi, _ = segment_puncta(gfp, roi, 99.0, min_area_um2=0.02, threshold=90.0)
        same = bool((roi_auto == roi_hand).all())
        print(f"  manual thresholds     explicit = automatic: {same}; "
              f"cutoff above the puncta finds {lbl_hi.max()}")
        if not same:
            failures.append("an explicit intestine threshold did not reproduce the automatic one")
        # a region drawn by hand: a 40 x 60 px rectangle traced as a path
        from intestinal_gfp.review import mask_from_path
        drawn = mask_from_path([(20, 30), (79.9, 30), (79.9, 69.9), (20, 69.9)], (160, 160))
        lbl_d, _ = segment_puncta(gfp, drawn, 99.0, min_area_um2=0.02)
        print(f"  drawn region          {int(drawn.sum())} px (2400 expected), "
              f"{lbl_d.max()} puncta inside (2 planted)")
        if abs(int(drawn.sum()) - 2400) > 130:
            failures.append(f"a drawn rectangle gave {int(drawn.sum())} px, expected ~2400")
        if lbl_d.max() != 2:
            failures.append("puncta detection inside a drawn region found the wrong count")
        if lbl_hi.max() != 0:
            failures.append("a puncta threshold above every punctum still found objects")
        if not roi.any():
            failures.append("intestine_mask found no region in a synthetic image")
        if lbl.max() == 0:
            failures.append("segment_puncta found no objects in a synthetic image")
        _, n = despike(gfp)
        print(f"  despike               ran ({n} px replaced)")
        # background subtraction keeps the puncta and removes a smooth ramp
        from intestinal_gfp.core import subtract_background
        ramp = (gfp + np.linspace(0, 120, 160, dtype=np.float32)[None, :]
                + np.random.default_rng(1).normal(0, 2, gfp.shape).astype(np.float32))
        flat = subtract_background(ramp, 1.0, 99.0)
        lbl_b, _ = segment_puncta(flat, roi, 99.0, min_area_um2=0.02)
        print(f"  background subtract   {lbl_b.max()} puncta on a steep ramp (3 planted)")
        if lbl_b.max() != 3:
            failures.append("background subtraction lost or added puncta on a ramp")
        # the trainable classifier: paint two puncta and some background, train, find all 3
        try:
            from intestinal_gfp.classifier import PunctaClassifier
            noisy = gfp + rng.normal(0, 2, gfp.shape).astype(np.float32)
            strokes = np.zeros(gfp.shape, np.uint8)
            strokes[49:52, 49:52] = 2
            strokes[59:62, 69:72] = 2
            strokes[90:95, 30:100] = 1
            strokes[30:35, 80:110] = 1
            clf = PunctaClassifier(PunctaClassifier.scale_for(noisy, roi))
            clf.add_strokes(noisy, strokes, "selftest")
            clf.train()
            lbl_c = clf.segment(noisy, roi, 99.0, min_area_um2=0.02)
            print(f"  puncta classifier     trained; {lbl_c.max()} puncta found (3 planted, "
                  f"2 painted)")
            if lbl_c.max() != 3:
                failures.append(f"the trained classifier found {lbl_c.max()} puncta, expected 3")
        except Exception as exc:
            failures.append(f"puncta classifier: {exc}")

        # v1.5: spectra on other bands, three components, z-stacks, per-image AF, report
        try:
            from intestinal_gfp.spectra import SpectralModel, nnls_pixels
            from intestinal_gfp.core import to_tzcyx
            from intestinal_gfp.autofluor import estimate_image_autofluorescence
            wl = np.arange(480, 701, 1.0)
            dens = np.stack([np.exp(-0.5 * ((wl - c) / w) ** 2) for c, w in
                             ((560, 60), (510, 12), (585, 15))])        # AF, GFP, RFP
            def bands(splits, end):
                rr = [(400.0, s) for s in splits] + [(s, end) for s in splits]
                return rr, [0] * len(splits) + [1] * len(splits)
            def measure(rr, det, ratio):
                g = np.array([1.0 if d == 0 else ratio for d in det])
                return np.stack([[np.trapezoid(dd[(wl >= a) & (wl <= b)],
                                               wl[(wl >= a) & (wl <= b)]) if b - a >= 1 else 0
                                  for a, b in rr] for dd in dens]) * g
            rA, dA = bands([500, 520, 540, 560, 580, 600], 700)
            rB, dB = bands([505, 530, 555, 580, 605, 630, 655], 700)
            model = SpectralModel.fit(["af", "gfp", "rfp"], measure(rA, dA, 0.8), rA, dA)
            truth, pred = measure(rB, dB, 0.8), model.predict(rB, dB, model.ratio)
            ok = np.array([b - a >= 1 for a, b in rB]) & model.covered(rB)
            corr = min(np.corrcoef(truth[i, ok], pred[i, ok])[0, 1] for i in range(3))
            print(f"  other bands           spectra converted to new bands, r = {corr:.4f} "
                  f"(ratio {model.ratio:.2f}, true 0.80)")
            if corr < 0.98 or abs(model.ratio - 0.8) > 0.15:
                failures.append(f"spectral conversion to other bands poor (r {corr:.3f}, "
                                f"ratio {model.ratio:.2f})")
            refs = truth[:, ok]
            A_true = rng.uniform(0, 5, (3, 500))
            A = nnls_pixels(refs.T @ A_true, refs)
            if np.abs(A - A_true).max() > 1e-3:
                failures.append("three-component unmixing did not recover abundances")
            else:
                print("  three components      exact mixtures unmixed (AF + GFP + RFP)")
            arr = rng.random((2, 3, 4, 5)).astype(np.float32)        # Z C Y X
            t = to_tzcyx(arr.transpose(1, 0, 2, 3), "CZYX")
            if t.shape != (1, 2, 3, 4, 5) or not np.allclose(t[0], arr):
                failures.append(f"z-stack axes read wrong: {t.shape}")
            else:
                print("  z-stacks              axes ordered correctly")
            # per-image autofluorescence: a skewed reference corrected from GFP-free pixels
            n = 4000
            ab = np.zeros((2, n)); ab[0] = rng.uniform(0, 1, n) ** 3 * 50
            ab[1, :400] = rng.uniform(5, 20, 400)
            X = (ab.T @ truth[:2, ok]).T.reshape(ok.sum(), 40, 100)
            skew = truth[:2, ok].copy(); skew[0] = skew[0] * np.linspace(0.6, 1.4, ok.sum())
            af, nused, _ = estimate_image_autofluorescence(X, skew)[:3]
            ang = np.degrees(np.arccos(np.clip(np.dot(af, truth[0, ok]) / np.linalg.norm(af)
                                               / np.linalg.norm(truth[0, ok]), -1, 1)))
            print(f"  per-image autofluor.  estimated from {nused} px, {ang:.1f}° from truth")
            if ang > 3:
                failures.append(f"per-image autofluorescence {ang:.1f}° from the truth")
            import tempfile
            from intestinal_gfp.report import write_report
            from intestinal_gfp.presets import save_preset, load_preset
            from intestinal_gfp.pipeline import Params
            td = tempfile.mkdtemp()
            sets = refmod.list_sets(refmod.bundled_folder())
            rp = write_report(td, [{"file": "a.czi", "condition": "wt", "n_puncta": 3}], [""],
                              sets[0], Params(), [], [])
            save_preset(os.path.join(td, "p.json"), Params(puncta_k_sigma=3.3), "x")
            if load_preset(os.path.join(td, "p.json"))[0]["puncta_k_sigma"] != 3.3:
                failures.append("settings file did not round-trip")
            print(f"  report & settings     written ({os.path.getsize(rp)} byte report)")
        except Exception as exc:
            failures.append(f"v1.5 checks: {exc}")

    if failures:
        print("\nFAILED:")
        for f in failures:
            print("  - " + f)
        return 1
    print("\nself-test passed")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main_cli(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="app.py --cli", description=TITLE)
    ap.add_argument("--cli", action="store_true", help="run without the GUI")
    # not marked required so that --list-references works on its own; checked below
    ap.add_argument("--input", nargs="+", help="CZI files and/or folders to analyse")
    ap.add_argument("--output", help="output folder")
    ap.add_argument("--references", default=None, help="references folder")
    ap.add_argument("--reference-set", default=None,
                    help="reference set name or JSON path (default: most recent)")
    ap.add_argument("--conditions", choices=["prefix", "folder", "none"], default="folder",
                    help="how to group files into conditions")
    ap.add_argument("--no-recursive", action="store_true")
    ap.add_argument("--list-references", action="store_true")
    ap.add_argument("--selftest", action="store_true",
                    help="import every analysis module and run a synthetic unmixing; "
                         "exits non-zero if anything is missing or wrong")
    # analysis parameters
    ap.add_argument("--roi-smooth-um", type=float, default=Params.roi_smooth_um)
    ap.add_argument("--roi-dilate-um", type=float, default=Params.roi_dilate_um)
    ap.add_argument("--roi-min-area-um2", type=float, default=Params.roi_min_area_um2)
    ap.add_argument("--roi-keep-largest", action="store_true")
    ap.add_argument("--puncta-k-sigma", type=float, default=Params.puncta_k_sigma)
    ap.add_argument("--puncta-min-area-um2", type=float, default=Params.puncta_min_area_um2)
    ap.add_argument("--angle-warn-deg", type=float, default=Params.angle_warn_deg)
    ap.add_argument("--stale-days", type=int, default=Params.stale_days)
    ap.add_argument("--strict-settings-match", action="store_true")
    ap.add_argument("--no-shape-factors", action="store_true")
    ap.add_argument("--shape-stability", action="store_true")
    ap.add_argument("--no-tifs", action="store_true")
    ap.add_argument("--no-qc", action="store_true")
    ap.add_argument("--thresholds", default=None, metavar="CSV",
                    help="re-use the intestine and puncta thresholds recorded in an earlier "
                         "run's thresholds.csv (e.g. ones set by hand); images not listed "
                         "there are thresholded automatically")
    ap.add_argument("--background-radius-um", type=float, default=0.0,
                    help="subtract background (rolling/top-hat, this radius) before "
                         "segmenting; 0 = off")
    ap.add_argument("--classifier", default=None, metavar="JOBLIB",
                    help="find puncta in every image with a classifier saved by an earlier "
                         "run (classifiers/*.joblib); only use files you trust")
    ap.add_argument("--component", default="",
                    help="component analysed for puncta (default: the reference set's main "
                         "signal, e.g. gfp)")
    ap.add_argument("--af-source", choices=["reference", "controls", "per_image"],
                    default="reference",
                    help="autofluorescence spectrum: the reference set's, from control "
                         "images (--af-controls), or estimated from each image")
    ap.add_argument("--af-controls", nargs="+", default=[], metavar="CZI",
                    help="control images (e.g. N2, no fluorescent protein) for --af-source "
                         "controls; files or folders")
    ap.add_argument("--z-projection", choices=["max", "sum", "each"], default="max",
                    help="z-stacks: maximum or sum projection of the unmixed images, or "
                         "each slice separately")
    ap.add_argument("--preset", default=None, metavar="JSON",
                    help="settings saved from the window (Save settings...); options given "
                         "on the command line override it")
    a = ap.parse_args(argv)

    if a.selftest:
        return run_selftest()

    folder = a.references or saved_ref_folder(load_settings()) or refmod.bundled_folder()
    sets = refmod.list_sets(folder)
    if a.list_references:
        if not sets:
            print(f"no reference sets in {folder}")
        for s in sets:
            print(f"{s.label()}   cond={s.condition_number:.2f}   {s.path}")
        return 0
    missing = [n for n, v in (("--input", a.input), ("--output", a.output)) if not v]
    if missing:
        print(f"ERROR: {' and '.join(missing)} required for an analysis run.", file=sys.stderr)
        return 2
    if not sets:
        print(f"ERROR: no reference sets found in {folder}. Build one first "
              f"(GUI: 'Build reference set').", file=sys.stderr)
        return 2

    preset_params, preset_ref = {}, ""
    if a.preset:
        from intestinal_gfp.presets import load_preset
        preset_params, preset_ref = load_preset(a.preset)
        if not a.reference_set and preset_ref:
            a.reference_set = preset_ref
    if a.reference_set:
        if os.path.isfile(a.reference_set):
            refset = refmod.ReferenceSet.load(a.reference_set)
        else:
            match = [s for s in sets if s.name == a.reference_set]
            if not match:
                print(f"ERROR: reference set '{a.reference_set}' not found. Available: "
                      f"{[s.name for s in sets]}", file=sys.stderr)
                return 2
            refset = match[0]
    else:
        refset = sets[0]

    files = collect_czis(a.input, recursive=not a.no_recursive)
    if collect_czis.last_filtered:
        print(f"note: ignored {len(collect_czis.last_filtered)} *_Unmixing.czi file(s) - "
              f"these hold only ZEN's component planes, not the raw lambda stack, and "
              f"ZEN auto-scales them per image. Point the analysis at the matching raw CZIs.")
    if not files:
        if collect_czis.last_filtered:
            print("ERROR: every CZI given was a ZEN *_Unmixing.czi companion; none hold "
                  "raw spectral data. Use the raw Snap-NNNN.czi files instead.",
                  file=sys.stderr)
        else:
            print("ERROR: no CZI files found in the given input.", file=sys.stderr)
        return 2

    if a.conditions == "prefix":
        conds = group_by_prefix(files)
    elif a.conditions == "folder":
        conds = group_by_folder(files)
    else:
        conds = {}

    cli = dict(
        roi_smooth_um=a.roi_smooth_um, roi_dilate_um=a.roi_dilate_um,
        roi_min_area_um2=a.roi_min_area_um2, roi_keep_largest=a.roi_keep_largest,
        puncta_k_sigma=a.puncta_k_sigma, puncta_min_area_um2=a.puncta_min_area_um2,
        angle_warn_deg=a.angle_warn_deg, stale_days=a.stale_days,
        strict_settings_match=a.strict_settings_match,
        shape_factors=not a.no_shape_factors, shape_stability=a.shape_stability,
        save_tifs=not a.no_tifs, save_qc=not a.no_qc,
        thresholds_file=os.path.abspath(a.thresholds) if a.thresholds else "",
        background_radius_um=max(a.background_radius_um, 0.0),
        classifier_file=os.path.abspath(a.classifier) if a.classifier else "",
        analysed_component=a.component, af_source=a.af_source,
        af_control_files=[os.path.abspath(f) for f in collect_czis(a.af_controls)]
        if a.af_controls else [],
        z_projection=a.z_projection)
    defaults = Params().to_dict()
    # a preset supplies every value the command line leaves at its default
    merged = {**defaults, **preset_params}
    merged.update({k: v for k, v in cli.items() if v != defaults.get(k)})
    params = Params(**merged)
    if params.af_source == "controls" and not params.af_control_files:
        print("ERROR: --af-source controls needs --af-controls", file=sys.stderr)
        return 2
    if params.classifier_file and not a.classifier:
        a.classifier = params.classifier_file
    classifier = None
    if a.classifier:
        from intestinal_gfp.classifier import PunctaClassifier
        classifier = PunctaClassifier.load(a.classifier)
        print(f"classifier    : {classifier.summary()}")
    recorded = {}
    if a.thresholds:
        from intestinal_gfp.batch import read_thresholds
        recorded = read_thresholds(a.thresholds)
        missing = [os.path.basename(f) for f in files if os.path.basename(f) not in recorded]
        print(f"thresholds    : {len(recorded)} image(s) from {a.thresholds}"
              + (f"; {len(missing)} not listed, thresholded automatically" if missing else ""))

    print(f"{TITLE}")
    print(f"reference set : {refset.label()}  (condition number {refset.condition_number:.2f})")
    print(f"files         : {len(files)}")
    print(f"output        : {a.output}\n")

    def prog(i, n, name):
        if i < n:
            print(f"  [{i+1}/{n}] {name}", flush=True)

    try:
        res = run_batch(files, refset, params, a.output, conditions=conds,
                        progress=prog,
                        on_warning=lambda m: print(f"  WARNING: {m}", flush=True),
                        thresholds=recorded, classifier=classifier)
    except RuntimeError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    print(f"\nanalysed {len(res['rows'])} images, skipped {len(res['skipped'])}")
    print("median residual fraction inside ROI:")
    for k, v in res["residual_summary"].items():
        print(f"  {k:24s} {v:.4f}")
    flagged = [r["file"] for r in res["rows"] if r.get("residual_flag") == "HIGH"]
    if flagged:
        print(f"high-residual images (>1.5x batch median): {', '.join(flagged)}")
    print(f"\nwrote {a.output}/per_animal.csv, run_settings.txt and report.html")
    return 0


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #

class App:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.root = root
        root.title(TITLE)
        self.settings = load_settings()
        self.files = []
        chosen = saved_ref_folder(self.settings)
        self.ref_folder_chosen = chosen is not None
        self.ref_folder = chosen or refmod.bundled_folder()
        self.sets = refmod.list_sets(self.ref_folder)

        pad = dict(padx=8, pady=4)
        frm = ttk.Frame(root)
        frm.grid(row=0, column=0, sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        frm.columnconfigure(1, weight=1)

        r = 0
        ttk.Label(frm, text="1. Choose images", font=("", 11, "bold")).grid(
            row=r, column=0, columnspan=3, sticky="w", **pad)
        r += 1
        bar = ttk.Frame(frm); bar.grid(row=r, column=0, columnspan=3, sticky="w", **pad)
        ttk.Button(bar, text="Add files...", command=self.add_files).pack(side="left")
        ttk.Button(bar, text="Add folder...", command=self.add_folder).pack(side="left", padx=4)
        ttk.Button(bar, text="Remove selected", command=self.remove_selected).pack(side="left")
        ttk.Button(bar, text="Clear", command=self.clear_files).pack(side="left", padx=4)
        r += 1
        self.listbox = tk.Listbox(frm, height=7, selectmode="extended", width=96)
        self.listbox.grid(row=r, column=0, columnspan=3, sticky="nsew", **pad)
        frm.rowconfigure(r, weight=1)
        r += 1
        self.count_lbl = ttk.Label(frm, text="no files chosen")
        self.count_lbl.grid(row=r, column=0, columnspan=3, sticky="w", **pad)

        r += 1
        ttk.Separator(frm).grid(row=r, column=0, columnspan=3, sticky="ew", pady=6)
        r += 1
        ttk.Label(frm, text="2. Reference set", font=("", 11, "bold")).grid(
            row=r, column=0, columnspan=3, sticky="w", **pad)
        r += 1
        self.ref_var = tk.StringVar()
        self.ref_combo = ttk.Combobox(frm, textvariable=self.ref_var, state="readonly",
                                      values=[s.label() for s in self.sets], width=62)
        self.ref_combo.grid(row=r, column=0, columnspan=2, sticky="ew", **pad)
        self.ref_combo.bind("<<ComboboxSelected>>", lambda e: self.update_ref_info())
        ttk.Button(frm, text="Build reference set...", command=self.build_reference).grid(
            row=r, column=2, sticky="e", **pad)
        last = self.settings.get("last_reference")
        if self.sets:
            names = [s.name for s in self.sets]
            self.ref_combo.current(names.index(last) if last in names else 0)
        r += 1
        self.ref_info = ttk.Label(frm, text="", foreground="#333", wraplength=900, justify="left")
        self.ref_info.grid(row=r, column=0, columnspan=3, sticky="w", **pad)
        r += 1
        self.ref_folder_lbl = ttk.Label(frm, text="", foreground="#555")
        self.ref_folder_lbl.grid(row=r, column=0, columnspan=2, sticky="w", **pad)
        ttk.Button(frm, text="Change folder...", command=self.choose_ref_folder).grid(
            row=r, column=2, sticky="e", **pad)

        r += 1
        ttk.Separator(frm).grid(row=r, column=0, columnspan=3, sticky="ew", pady=6)
        r += 1
        ttk.Label(frm, text="3. Settings", font=("", 11, "bold")).grid(
            row=r, column=0, columnspan=3, sticky="w", **pad)
        r += 1
        grid = ttk.Frame(frm); grid.grid(row=r, column=0, columnspan=3, sticky="w", **pad)
        self.vars = {}
        fields = [("puncta_k_sigma", "puncta threshold (k·σ)", 2.5),
                  ("puncta_min_area_um2", "min object area (µm²)", 0.078),
                  ("roi_smooth_um", "ROI smoothing (µm)", 2.0),
                  ("roi_dilate_um", "ROI dilation (µm)", 1.2),
                  ("roi_min_area_um2", "ROI min area (µm²)", 40.0),
                  ("angle_warn_deg", "warn if angle below (°)", 38.0),
                  ("stale_days", "warn if reference older than (days)", 90),
                  ("background_radius_um", "subtract background, radius (µm; 0 = off)", 0.0)]
        for i, (key, lab, default) in enumerate(fields):
            ttk.Label(grid, text=lab).grid(row=i // 2, column=(i % 2) * 2, sticky="w", padx=4, pady=2)
            v = tk.StringVar(value=str(self.settings.get(key, default)))
            ttk.Entry(grid, textvariable=v, width=10).grid(
                row=i // 2, column=(i % 2) * 2 + 1, sticky="w", padx=4, pady=2)
            self.vars[key] = v
        r += 1
        opts = ttk.Frame(frm); opts.grid(row=r, column=0, columnspan=3, sticky="w", **pad)
        self.shape_var = tk.BooleanVar(value=True)
        self.stability_var = tk.BooleanVar(value=False)
        self.strict_var = tk.BooleanVar(value=False)
        self.largest_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="shape factors", variable=self.shape_var).pack(side="left")
        ttk.Checkbutton(opts, text="shape stability scan (slow)",
                        variable=self.stability_var).pack(side="left", padx=8)
        ttk.Checkbutton(opts, text="refuse any settings mismatch",
                        variable=self.strict_var).pack(side="left")
        ttk.Checkbutton(opts, text="ROI: largest region only",
                        variable=self.largest_var).pack(side="left", padx=8)

        r += 1
        thr_row = ttk.Frame(frm)
        thr_row.grid(row=r, column=0, columnspan=3, sticky="w", **pad)
        self.manual_var = tk.BooleanVar(value=bool(self.settings.get("manual_thresholds", False)))
        ttk.Checkbutton(thr_row, text="Review each image by hand (draw or threshold the "
                        "region; find puncta with thresholds or a trained classifier)",
                        variable=self.manual_var).pack(side="left")
        self.recorded_path = ""
        ttk.Button(thr_row, text="Re-use thresholds...",
                   command=self.choose_recorded).pack(side="left", padx=(12, 4))
        self.recorded_lbl = ttk.Label(thr_row, text="", foreground="#555")
        self.recorded_lbl.pack(side="left")
        r += 1
        clf_row = ttk.Frame(frm)
        clf_row.grid(row=r, column=0, columnspan=3, sticky="w", **pad)
        self.classifier_path = ""
        self.classifier = None
        ttk.Button(clf_row, text="Load classifier...",
                   command=self.choose_classifier).pack(side="left")
        self.classifier_lbl = ttk.Label(clf_row, text="no saved puncta classifier loaded "
                                        "(train one in the review window)", foreground="#555")
        self.classifier_lbl.pack(side="left", padx=6)
        r += 1
        mix_row = ttk.Frame(frm)
        mix_row.grid(row=r, column=0, columnspan=3, sticky="w", **pad)
        ttk.Label(mix_row, text="analyse").pack(side="left")
        self.comp_var = tk.StringVar(value=self.settings.get("analysed_component", ""))
        self.comp_combo = ttk.Combobox(mix_row, textvariable=self.comp_var, state="readonly",
                                       width=12)
        self.comp_combo.pack(side="left", padx=(4, 12))
        ttk.Label(mix_row, text="autofluorescence from").pack(side="left")
        self.AF_CHOICES = [("reference", "the reference set"),
                           ("controls", "control images"),
                           ("per_image", "each image's own pixels")]
        self.af_var = tk.StringVar()
        self.af_combo = ttk.Combobox(mix_row, textvariable=self.af_var, state="readonly",
                                     width=21, values=[l for _, l in self.AF_CHOICES])
        self.af_combo.pack(side="left", padx=4)
        self.af_combo.current([k for k, _ in self.AF_CHOICES].index(
            self.settings.get("af_source", "reference")
            if self.settings.get("af_source") in ("reference", "controls", "per_image")
            else "reference"))
        self.af_combo.bind("<<ComboboxSelected>>", lambda e: self._af_changed())
        self.controls = list(self.settings.get("af_control_files", []))
        self.ctl_btn = ttk.Button(mix_row, text="Control images...",
                                  command=self.choose_controls)
        self.ctl_btn.pack(side="left", padx=4)
        self.ctl_lbl = ttk.Label(mix_row, text="", foreground="#555")
        self.ctl_lbl.pack(side="left", padx=(2, 12))
        ttk.Label(mix_row, text="z-stacks").pack(side="left")
        self.Z_CHOICES = [("max", "maximum projection"), ("sum", "sum projection"),
                          ("each", "each slice")]
        self.z_var = tk.StringVar()
        self.z_combo = ttk.Combobox(mix_row, textvariable=self.z_var, state="readonly",
                                    width=17, values=[l for _, l in self.Z_CHOICES])
        self.z_combo.pack(side="left", padx=4)
        self.z_combo.current([k for k, _ in self.Z_CHOICES].index(
            self.settings.get("z_projection", "max")
            if self.settings.get("z_projection") in ("max", "sum", "each") else "max"))

        r += 1
        ttk.Separator(frm).grid(row=r, column=0, columnspan=3, sticky="ew", pady=6)
        r += 1
        ttk.Label(frm, text="4. Output folder", font=("", 11, "bold")).grid(
            row=r, column=0, columnspan=3, sticky="w", **pad)
        r += 1
        self.out_var = tk.StringVar(value=self.settings.get("outdir", ""))
        ttk.Entry(frm, textvariable=self.out_var).grid(row=r, column=0, columnspan=2,
                                                       sticky="ew", **pad)
        ttk.Button(frm, text="Choose...", command=self.choose_out).grid(
            row=r, column=2, sticky="e", **pad)

        r += 1
        runbar = ttk.Frame(frm)
        runbar.grid(row=r, column=0, sticky="w", **pad)
        self.run_btn = ttk.Button(runbar, text="Run analysis", command=self.run)
        self.run_btn.pack(side="left")
        ttk.Button(runbar, text="Save settings...", command=self.save_preset).pack(side="left", padx=(10, 2))
        ttk.Button(runbar, text="Load settings...", command=self.load_preset).pack(side="left", padx=2)
        self.prog = ttk.Progressbar(frm, mode="determinate")
        self.prog.grid(row=r, column=1, columnspan=2, sticky="ew", **pad)
        r += 1
        resbar = ttk.Frame(frm)
        resbar.grid(row=r, column=0, columnspan=3, sticky="w", **pad)
        self.report_btn = ttk.Button(resbar, text="Open report", command=self.open_report,
                                     state="disabled")
        self.report_btn.pack(side="left")
        self.stats_btn = ttk.Button(resbar, text="Open in Stats", command=self.open_stats)
        self.stats_btn.pack(side="left", padx=6)
        self.res_lbl = ttk.Label(resbar, text="(Stats opens the last results, or any you add)",
                                 foreground="#555")
        self.res_lbl.pack(side="left", padx=6)
        self.last_out = ""
        self.last_report = ""
        r += 1
        self.log = tk.Text(frm, height=9, width=96, wrap="word")
        self.log.grid(row=r, column=0, columnspan=3, sticky="nsew", **pad)
        frm.rowconfigure(r, weight=1)

        self.update_ref_info()
        self._af_changed()
        self._show_ref_folder()
        if not self.ref_folder_chosen:
            root.after(300, lambda: self.choose_ref_folder(first_run=True))
        elif not self.sets:
            self.say(f"No reference sets found in {self.ref_folder}.\n"
                     f"Use 'Build reference set...' before running an analysis.")

    # ---------------- reference folder ---------------- #
    def _show_ref_folder(self):
        if self.ref_folder_chosen:
            self.ref_folder_lbl.config(text=f"Reference folder: {self.ref_folder}")
        else:
            self.ref_folder_lbl.config(
                text="Reference folder: not chosen (using the built-in sets, read-only)")

    def choose_ref_folder(self, first_run: bool = False) -> bool:
        """Ask where reference sets should live; copy the built-in sets there."""
        from tkinter import filedialog, messagebox
        if first_run:
            messagebox.showinfo(
                TITLE,
                "Choose a folder to keep reference sets in.\n\n"
                "The built-in MIG-14::GFP set will be copied there, and any sets you "
                "build will be saved there. A folder in Documents or a shared lab "
                "folder works well. You can change it later with 'Change folder...'.",
                parent=self.root)
        start = self.ref_folder if self.ref_folder_chosen else os.path.expanduser("~/Documents")
        d = filedialog.askdirectory(title="Choose a folder for reference sets",
                                    initialdir=start if os.path.isdir(start) else os.path.expanduser("~"),
                                    mustexist=False, parent=self.root)
        if not d:
            if first_run:
                self.say("No reference folder chosen: the built-in reference sets can be "
                         "used for analysis, but choose a folder ('Change folder...') "
                         "before building new ones.")
            return False
        if refmod.is_inside_program(d):
            messagebox.showerror(TITLE, "That folder is inside the program itself. "
                                 "Choose a folder elsewhere, e.g. in Documents.",
                                 parent=self.root)
            return False
        try:
            copied = refmod.seed_folder(d)
        except Exception as exc:
            messagebox.showerror(TITLE, f"Could not use {d}: {exc}", parent=self.root)
            return False
        self.ref_folder, self.ref_folder_chosen = d, True
        self.settings["ref_folder"] = d
        save_settings(self.settings)
        self._show_ref_folder()
        self._reloaded(None)
        msg = f"reference folder set to {d}"
        if copied:
            msg += f" (copied built-in set(s): {', '.join(copied)})"
        self.say(msg)
        return True

    # ---------------- file selection ---------------- #
    def add_files(self):
        from tkinter import filedialog
        fs = filedialog.askopenfilenames(title="Choose CZI images",
                                         filetypes=[("Carl Zeiss Image", "*.czi")])
        self._add(list(fs))

    def add_folder(self):
        from tkinter import filedialog
        d = filedialog.askdirectory(title="Choose a folder of CZI images")
        if d:
            self._add(collect_czis([d]))

    def _add(self, paths):
        new = [p for p in paths if p not in self.files]
        skipped = [p for p in paths if "_Unmixing" in os.path.basename(p)]
        self.files += [p for p in new if "_Unmixing" not in os.path.basename(p)]
        self.refresh_list()
        if skipped:
            self.say(f"ignored {len(skipped)} *_Unmixing.czi file(s): these hold only "
                     f"ZEN's component planes, not the raw lambda stack.")

    def remove_selected(self):
        for i in sorted(self.listbox.curselection(), reverse=True):
            del self.files[i]
        self.refresh_list()

    def clear_files(self):
        self.files = []
        self.refresh_list()

    def refresh_list(self):
        self.listbox.delete(0, "end")
        for f in self.files:
            self.listbox.insert("end", f)
        self.count_lbl.config(
            text=(f"{len(self.files)} file(s) chosen" if self.files else "no files chosen"))

    def choose_out(self):
        from tkinter import filedialog
        d = filedialog.askdirectory(title="Choose an output folder")
        if d:
            self.out_var.set(d)

    # ---------------- reference set ---------------- #
    def current_set(self):
        if not self.sets:
            return None
        i = self.ref_combo.current()
        return self.sets[max(i, 0)]

    def update_ref_info(self):
        s = self.current_set()
        if s is None:
            self.ref_info.config(text="no reference set selected", foreground="#a00")
            return
        age = s.age_days()
        msg = (f"{' + '.join(s.component_names)}   angle {s.angle_deg:.1f}°   condition "
               f"number {s.condition_number:.2f}   {len(s.bands)} channels"
               f"{'' if s.band_ranges else ' (band ranges not recorded yet)'}   measured "
               f"{s.date_measured}{f' ({age} days ago)' if age is not None else ''}")
        if hasattr(self, "comp_combo"):
            sig = list(s.signal_names)
            self.comp_combo.config(values=sig)
            if self.comp_var.get() not in sig:
                self.comp_var.set(sig[0])
        warn = s.check_quality(angle_warn=self._f("angle_warn_deg", 38.0),
                               stale_days=int(self._f("stale_days", 90)))
        self.ref_info.config(text=msg + ("    ⚠ " + " ".join(warn) if warn else ""),
                             foreground="#a00" if warn else "#333")

    def build_reference(self):
        from tkinter import messagebox
        try:
            from intestinal_gfp.refbuilder import open_builder
        except Exception as exc:
            messagebox.showerror(TITLE, f"reference builder unavailable: {exc}")
            return
        if not self.ref_folder_chosen and not self.choose_ref_folder():
            messagebox.showinfo(TITLE, "Choose a reference folder first; new reference "
                                "sets are saved there.", parent=self.root)
            return
        open_builder(self.root, self.ref_folder,
                     on_saved=lambda n: (self._reloaded(n), self.say(f"saved reference set '{n}'")))

    def _reloaded(self, name):
        self.sets = refmod.list_sets(self.ref_folder)
        self.ref_combo.config(values=[s.label() for s in self.sets])
        names = [s.name for s in self.sets]
        if name in names:
            self.ref_combo.current(names.index(name))
        elif names:
            last = self.settings.get("last_reference")
            self.ref_combo.current(names.index(last) if last in names else 0)
        else:
            self.ref_var.set("")
        self.update_ref_info()

    # ---------------- run ---------------- #
    def _f(self, key, default):
        try:
            return float(self.vars[key].get())
        except Exception:
            return default

    def say(self, msg):
        self.log.insert("end", msg.rstrip() + "\n")
        self.log.see("end")
        self.root.update_idletasks()

    def choose_recorded(self):
        """Pick a thresholds.csv from an earlier run to apply its thresholds again."""
        from tkinter import filedialog, messagebox
        from intestinal_gfp.batch import read_thresholds
        if self.recorded_path:
            if messagebox.askyesno(TITLE, "Stop re-using the thresholds from\n"
                                   f"{self.recorded_path}?", parent=self.root):
                self.recorded_path = ""
                self.recorded_lbl.config(text="")
            return
        p = filedialog.askopenfilename(title="Choose thresholds.csv from an earlier run",
                                       filetypes=[("thresholds.csv", "*.csv")],
                                       parent=self.root)
        if not p:
            return
        try:
            n = len(read_thresholds(p))
        except Exception as exc:
            messagebox.showerror(TITLE, f"Could not read {p}: {exc}", parent=self.root)
            return
        self.recorded_path = p
        self.recorded_lbl.config(text=f"{n} image(s) from {os.path.basename(os.path.dirname(p))}/"
                                      f"{os.path.basename(p)} (click again to stop)")

    def choose_classifier(self):
        """Load a puncta classifier saved by an earlier run (classifiers/*.joblib)."""
        from tkinter import filedialog, messagebox
        from intestinal_gfp.classifier import PunctaClassifier
        if self.classifier_path:
            if messagebox.askyesno(TITLE, "Stop using the classifier\n"
                                   f"{self.classifier_path}?", parent=self.root):
                self.classifier_path, self.classifier = "", None
                self.classifier_lbl.config(text="no saved puncta classifier loaded "
                                                "(train one in the review window)")
            return
        p = filedialog.askopenfilename(
            title="Choose a puncta classifier (only files you or a colleague made)",
            filetypes=[("puncta classifier", "*.joblib")], parent=self.root)
        if not p:
            return
        try:
            c = PunctaClassifier.load(p)
        except Exception as exc:
            messagebox.showerror(TITLE, f"Could not load {p}: {exc}", parent=self.root)
            return
        self.classifier_path, self.classifier = p, c
        if c.retrained_on_load:
            messagebox.showinfo(TITLE, "This classifier was saved by a different version of "
                                "scikit-learn, so it was retrained from its saved training "
                                f"pixels ({c.retrained_on_load}). Results can differ slightly "
                                "from the run that made it.", parent=self.root)
        self.classifier_lbl.config(text=f"{os.path.basename(p)}: version {c.revision}, cutoff "
                                        f"{c.cutoff:.2f}, trained on {len(c.trained_on)} image(s)"
                                        f" (click again to stop using it)")

    # ---------------- unmixing options ---------------- #
    def _af_key(self):
        i = self.af_combo.current()
        return self.AF_CHOICES[max(i, 0)][0]

    def _z_key(self):
        i = self.z_combo.current()
        return self.Z_CHOICES[max(i, 0)][0]

    def _af_changed(self):
        on = self._af_key() == "controls"
        self.ctl_btn.state(["!disabled"] if on else ["disabled"])
        if not on:
            self.ctl_lbl.config(text="")
        else:
            self.ctl_lbl.config(text=(f"{len(self.controls)} chosen" if self.controls
                                      else "choose some (e.g. N2)"))

    def choose_controls(self):
        """Pick control images (e.g. N2 worms without a fluorescent protein)."""
        from tkinter import filedialog
        fs = filedialog.askopenfilenames(
            title="Choose control images (no fluorescent protein, e.g. N2)",
            filetypes=[("Carl Zeiss Image", "*.czi")], parent=self.root)
        if fs:
            self.controls = collect_czis(list(fs))
            self._af_changed()
            self.say(f"autofluorescence control images: "
                     f"{', '.join(os.path.basename(f) for f in self.controls)}")

    # ---------------- presets ---------------- #
    def _params(self, outdir_needed=False):
        return Params(
            roi_smooth_um=self._f("roi_smooth_um", 2.0),
            roi_dilate_um=self._f("roi_dilate_um", 1.2),
            roi_min_area_um2=self._f("roi_min_area_um2", 40.0),
            roi_keep_largest=self.largest_var.get(),
            puncta_k_sigma=self._f("puncta_k_sigma", 2.5),
            puncta_min_area_um2=self._f("puncta_min_area_um2", 0.078),
            angle_warn_deg=self._f("angle_warn_deg", 38.0),
            stale_days=int(self._f("stale_days", 90)),
            strict_settings_match=self.strict_var.get(),
            shape_factors=self.shape_var.get(),
            shape_stability=self.stability_var.get(),
            manual_thresholds=self.manual_var.get(),
            thresholds_file=self.recorded_path,
            background_radius_um=max(self._f("background_radius_um", 0.0), 0.0),
            classifier_file=self.classifier_path,
            analysed_component=self.comp_var.get(),
            af_source=self._af_key(),
            af_control_files=list(self.controls) if self._af_key() == "controls" else [],
            z_projection=self._z_key())

    def save_preset(self):
        from tkinter import filedialog, messagebox
        from intestinal_gfp.presets import save_preset
        p = filedialog.asksaveasfilename(title="Save analysis settings",
                                         defaultextension=".json",
                                         filetypes=[("IntestinalGFP settings", "*.json")],
                                         initialfile="IntestinalGFP_settings.json",
                                         parent=self.root)
        if not p:
            return
        s = self.current_set()
        try:
            save_preset(p, self._params(), s.name if s else "")
        except Exception as exc:
            messagebox.showerror(TITLE, str(exc), parent=self.root)
            return
        self.say(f"settings saved to {p} (load them with 'Load settings...', or on the "
                 f"command line with --preset)")

    def load_preset(self):
        from tkinter import filedialog, messagebox
        from intestinal_gfp.presets import load_preset
        p = filedialog.askopenfilename(title="Load analysis settings",
                                       filetypes=[("IntestinalGFP settings", "*.json")],
                                       parent=self.root)
        if not p:
            return
        try:
            d, ref = load_preset(p)
        except Exception as exc:
            messagebox.showerror(TITLE, str(exc), parent=self.root)
            return
        for k, v in self.vars.items():
            if k in d:
                v.set(str(d[k]))
        for var, k in ((self.largest_var, "roi_keep_largest"), (self.strict_var,
                       "strict_settings_match"), (self.shape_var, "shape_factors"),
                       (self.stability_var, "shape_stability"),
                       (self.manual_var, "manual_thresholds")):
            if k in d:
                var.set(bool(d[k]))
        notes = []
        if ref:
            names = [x.name for x in self.sets]
            if ref in names:
                self.ref_combo.current(names.index(ref))
                self.update_ref_info()
            else:
                notes.append(f"reference set '{ref}' is not in {self.ref_folder}")
        if d.get("analysed_component"):
            self.comp_var.set(d["analysed_component"])
        if d.get("af_source") in ("reference", "controls", "per_image"):
            self.af_combo.current([k for k, _ in self.AF_CHOICES].index(d["af_source"]))
        self.controls = [f for f in d.get("af_control_files", []) if os.path.exists(f)]
        if len(self.controls) < len(d.get("af_control_files", [])):
            notes.append("some control images in the settings file were not found")
        self._af_changed()
        if d.get("z_projection") in ("max", "sum", "each"):
            self.z_combo.current([k for k, _ in self.Z_CHOICES].index(d["z_projection"]))
        cp = d.get("classifier_file", "")
        if cp and os.path.exists(cp):
            from intestinal_gfp.classifier import PunctaClassifier
            try:
                self.classifier_path, self.classifier = cp, PunctaClassifier.load(cp)
                self.classifier_lbl.config(text=f"{os.path.basename(cp)} (from settings)")
            except Exception as exc:
                notes.append(f"classifier could not be loaded: {exc}")
        elif cp:
            notes.append(f"classifier {cp} not found")
        self.say(f"settings loaded from {p}" + ("; " + "; ".join(notes) if notes else ""))

    # ---------------- results ---------------- #
    def open_report(self):
        import webbrowser
        if self.last_report and os.path.exists(self.last_report):
            webbrowser.open("file://" + os.path.abspath(self.last_report))

    def open_stats(self):
        from tkinter import messagebox
        try:
            from gfpstats.statsapp import open_window
        except Exception as exc:
            messagebox.showerror(TITLE, f"Stats window unavailable: {exc}", parent=self.root)
            return
        folders = [self.last_out] if self.last_out and os.path.exists(
            os.path.join(self.last_out, "per_animal.csv")) else []
        open_window(self.root, folders)

    def _review_from_worker(self, prep, index, total):
        """Called on the analysis thread: show the review window on the main thread and
        wait for the user's decision."""
        from intestinal_gfp.review import ThresholdReview
        ev = threading.Event()
        box = {}

        def finished(d):
            if d.get("mode"):                 # next image opens the same way
                self._review_mode = d["mode"]
                self.settings["review_mode"] = d["mode"]
            if d.get("puncta_method"):
                self._review_method = d["puncta_method"]
            box.update(d)
            ev.set()

        def show():
            try:
                ThresholdReview(self.root, prep, self._run_params, index, total,
                                done=finished,
                                start_mode=getattr(self, "_review_mode", None)
                                or self.settings.get("review_mode", "threshold"),
                                session=self._clf_session,
                                start_method=getattr(self, "_review_method", None)
                                or ("classifier" if self._clf_session.get("clf")
                                    else "threshold"))
            except Exception:
                self.say("ERROR opening the threshold review:\n" + traceback.format_exc())
                box.update(action="stop")
                ev.set()
        self.root.after(0, show)
        ev.wait()
        return box

    def run(self):
        from tkinter import messagebox
        s = self.current_set()
        if s is None:
            messagebox.showerror(TITLE, "Build or choose a reference set first.")
            return
        if not self.files:
            messagebox.showerror(TITLE, "Choose at least one CZI image.")
            return
        outdir = self.out_var.get().strip()
        if not outdir:
            messagebox.showerror(TITLE, "Choose an output folder.")
            return

        mode = self._ask_conditions()
        if mode is None:
            return
        conds = (group_by_prefix(self.files) if mode == "prefix"
                 else group_by_folder(self.files) if mode == "folder" else {})
        if conds:
            groups = {}
            for f, c in conds.items():
                groups.setdefault(c, []).append(f)
            self.say("conditions: " + ", ".join(f"{k} (n={len(v)})" for k, v in sorted(groups.items())))

        params = self._params()
        if params.af_source == "controls" and not params.af_control_files:
            messagebox.showerror(TITLE, "Choose control images for the autofluorescence "
                                 "spectrum, or pick another source.", parent=self.root)
            return
        self._run_params = params
        self._review_method = None
        # the classifier carried from image to image in the review windows; a loaded one
        # is copied so that retraining it here does not change the file's version
        if self.classifier is not None:
            from intestinal_gfp.classifier import PunctaClassifier
            self._clf_session = {"clf": PunctaClassifier.load(self.classifier_path)}
            self.say(f"puncta classifier: {self.classifier.summary()}"
                     + ("" if params.manual_thresholds else " - applied to every image"))
        else:
            self._clf_session = {}
        if params.background_radius_um > 0:
            self.say(f"background subtracted before segmentation (radius "
                     f"{params.background_radius_um:g} µm); intensities measured on the "
                     f"unsubtracted GFP")
        recorded = {}
        if self.recorded_path:
            from intestinal_gfp.batch import read_thresholds
            recorded = read_thresholds(self.recorded_path)
            self.say(f"re-using thresholds for {len(recorded)} image(s) from {self.recorded_path}")
        if params.manual_thresholds:
            self.say("region and thresholds by hand: a review window opens for each image "
                     "after it is unmixed" + (" (images with re-used thresholds are not reviewed)"
                                  if recorded else ""))

        save_settings({**self.settings, "last_reference": s.name, "outdir": outdir,
                       **({"ref_folder": self.ref_folder} if self.ref_folder_chosen else {}),
                       "manual_thresholds": self.manual_var.get(),
                       "analysed_component": params.analysed_component,
                       "af_source": params.af_source,
                       "af_control_files": list(self.controls),
                       "z_projection": params.z_projection,
                       **{k: v.get() for k, v in self.vars.items()}})

        self.run_btn.config(state="disabled")
        self.prog.config(maximum=len(self.files), value=0)

        def work():
            try:
                res = run_batch(self.files, s, params, outdir, conditions=conds,
                                progress=lambda i, n, nm: self._progress(i, n, nm),
                                on_warning=lambda m: self.say("WARNING: " + m),
                                review=(self._review_from_worker
                                        if params.manual_thresholds else None),
                                thresholds=recorded,
                                classifier=(self.classifier
                                            if not params.manual_thresholds else None))
                self.say(f"\nanalysed {len(res['rows'])}, skipped {len(res['skipped'])}")
                for k, v in res["residual_summary"].items():
                    self.say(f"  median residual, {k}: {v:.4f}")
                flagged = [r["file"] for r in res["rows"] if r.get("residual_flag") == "HIGH"]
                if flagged:
                    self.say("high residual (>1.5x batch median): " + ", ".join(flagged))
                n_hand = sum(1 for t in res["thresholds"] if t["set"] != "auto")
                if n_hand:
                    self.say(f"thresholds set by hand or re-used for {n_hand} image(s); "
                             f"all thresholds recorded in thresholds.csv")
                n_clf = sum(1 for t in res["thresholds"]
                            if t.get("puncta_method") == "classifier")
                if n_clf:
                    self.say(f"puncta found with a classifier in {n_clf} image(s); the "
                             f"classifier(s) are saved in {os.path.join(outdir, 'classifiers')}")
                self.say(f"wrote {os.path.join(outdir, 'per_animal.csv')}")
                self.last_out = outdir
                self.last_report = res.get("report", "")
                if self.last_report:
                    self.say(f"report: {self.last_report}")
                self.root.after(0, lambda: (self.report_btn.state(
                    ["!disabled"] if self.last_report else ["disabled"]),
                    self.res_lbl.config(text=f"results: {outdir}")))
            except RunStopped:
                self.say("run stopped before any image was analysed; nothing written")
            except RuntimeError as exc:          # an explained refusal, not a crash
                self.say(f"\nNOTHING ANALYSED: {exc}")
                self.root.after(0, lambda m=str(exc): messagebox.showerror(
                    TITLE, f"No image could be analysed.\n\n{m}", parent=self.root))
            except Exception:
                self.say("ERROR:\n" + traceback.format_exc())
            finally:
                self.run_btn.config(state="normal")

        threading.Thread(target=work, daemon=True).start()

    def _progress(self, i, n, name):
        self.prog.config(maximum=max(n, 1), value=i)
        if i < n:
            self.say(f"[{i+1}/{n}] {name}")

    def _ask_conditions(self):
        tk, ttk = self.tk, self.ttk
        win = tk.Toplevel(self.root)
        win.title("Group files into conditions")
        win.transient(self.root)
        win.grab_set()
        choice = {"mode": None}
        ttk.Label(win, text="How should these files be grouped into conditions?",
                  font=("", 11, "bold")).pack(anchor="w", padx=12, pady=(12, 4))
        var = tk.StringVar(value="folder")
        pre = group_by_prefix(self.files)
        fol = group_by_folder(self.files)
        for mode, label, mapping in (("folder", "By containing folder", fol),
                                     ("prefix", "By filename prefix", pre),
                                     ("none", "Do not group", None)):
            txt = label
            if mapping:
                uniq = sorted(set(mapping.values()))
                txt += "   →  " + ", ".join(uniq[:4]) + (" ..." if len(uniq) > 4 else "")
            ttk.Radiobutton(win, text=txt, variable=var, value=mode).pack(
                anchor="w", padx=18, pady=2)
        bar = ttk.Frame(win); bar.pack(anchor="e", padx=12, pady=12)

        def ok():
            choice["mode"] = var.get(); win.destroy()
        ttk.Button(bar, text="Cancel", command=win.destroy).pack(side="left", padx=4)
        ttk.Button(bar, text="Continue", command=ok).pack(side="left")
        self.root.wait_window(win)
        return choice["mode"]


def main_gui() -> int:
    import tkinter as tk
    root = tk.Tk()
    App(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    # A frozen app that starts worker processes (scikit-learn / joblib can) must
    # call this first, or a worker re-runs the whole app.
    import multiprocessing
    multiprocessing.freeze_support()
    if any(f in sys.argv for f in ("--cli", "--list-references", "--selftest")):
        rc = main_cli()
        # Command-line runs end here.  Every output file is already written and
        # closed; exiting directly keeps idle worker threads left by scikit-learn
        # from holding the process open at shutdown.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(int(rc or 0))
    sys.exit(main_gui())
