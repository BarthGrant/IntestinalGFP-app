"""IntestinalGFP 2 - GFP-tagged endosomal proteins in the C. elegans intestine, from
spectral (lambda) confocal images: linear unmixing of the GFP from the gut's
autofluorescence, hand-drawn outlines, puncta, Stats.

    python app.py                 the window
    python app.py --cli ...       command line (outlines re-used from an earlier run)
    python app.py --selftest      check the installation
"""

from __future__ import annotations

import json
import os
import sys

if getattr(sys, "frozen", False):
    sys.path.insert(0, os.path.dirname(os.path.abspath(sys.executable)))
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from intestinal_gfp import __version__, APP_NAME
from intestinal_gfp.params import Params

TITLE = f"{APP_NAME} {__version__}"
SETTINGS_FILE = os.path.join(os.path.expanduser("~"), ".intestinalgfp2_settings.json")

TIPS = {
    "despike_z": "Pixels where the unmixing blew up (a component far above its local median "
                 "with little raw signal) are replaced by the local median. Robust SDs above "
                 "the local median; higher replaces fewer pixels.",
    "angle_warn_deg": "Warn when the GFP and autofluorescence spectra are closer than this "
                      "(degrees): the closer they are, the noisier the unmixing.",
    "puncta_k_sigma": "Automatic puncta threshold: the outline's median + k × robust SD of "
                      "the unmixed GFP. Can be changed image by image in the review window.",
    "puncta_min_area_um2": "Smaller objects are not counted as puncta.",
    "background_radius_um": "Subtract a rolling background of this radius before finding "
                            "puncta (0 = off). Intensities are always measured on the "
                            "unmixed image itself.",
    "granule_k_sigma": "Gut granules: unmixed autofluorescence above the outline's median + "
                       "k × robust SD (and Otsu's threshold).",
    "granule_dilate_um": "Each granule is widened by this much before it is cut out.",
    "granule_min_area_um2": "Smaller autofluorescent specks are not treated as granules.",
    "auto_outline_width_um": "The review window's Auto outline leaves out structures thinner "
                             "than this.",
}


def load_settings() -> dict:
    try:
        with open(SETTINGS_FILE) as fh:
            return json.load(fh)
    except Exception:
        return {}


def save_settings(d: dict):
    try:
        with open(SETTINGS_FILE, "w") as fh:
            json.dump(d, fh, indent=2)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# self-test

def _synthetic_unit(refset, seed: int = 1):
    """A spectral image made from the reference spectra: GFP puncta in a gut-shaped band
    of autofluorescence with granules, with noise - and the truth to compare with."""
    import numpy as np
    from intestinal_gfp.spectral import Acquisition
    from intestinal_gfp.units import Stack, Unit
    rng = np.random.default_rng(seed)
    H = W = 192
    yy, xx = np.mgrid[:H, :W]
    gut = (np.abs(yy - 96) < 50).astype(float)
    af = 20.0 * gut
    for _ in range(25):                                   # granules
        cy, cx = rng.integers(55, 137), rng.integers(10, 182)
        af += 120.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 8.0)
    gfp = np.zeros((H, W))
    for _ in range(30):                                   # puncta
        cy, cx = rng.integers(55, 137), rng.integers(10, 182)
        gfp += 90.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 4.0)
    gfp += 4.0 * gut
    A = np.asarray(refset.autofluor, float) / np.linalg.norm(refset.autofluor)
    G = np.asarray(refset.gfp, float) / np.linalg.norm(refset.gfp)
    bands = (af[None] * A[:, None, None] + gfp[None] * G[:, None, None]
             + rng.normal(0, 1.0, (len(A), H, W)) + 5.0)
    bands = np.clip(bands, 0, None).astype(np.float32)
    acq = Acquisition(bands=tuple(refset.bands), wavelengths_nm=tuple(refset.wavelengths_nm),
                      detectors=tuple(int(b.split("-Ch")[1]) for b in refset.bands),
                      pixel_size_nm=99.0, bit_depth=("8",),
                      band_ranges=tuple(refset.band_ranges), n_z=1, n_t=1)
    st = Stack(path="synthetic.czi", channel=f"{len(A)} bands", acq=acq, pixel_size_um=0.099,
               n_z=1, data=bands[None])
    unit = Unit(label="synthetic.czi", channels={st.channel: st}, source="synthetic.czi")
    return unit, gfp, af, gut > 0


def run_selftest() -> int:
    import importlib
    import tempfile
    import numpy as np
    failures = []
    log_path = os.environ.get("INTESTINALGFP_LOG")
    if log_path:            # a windowed build has no console: copy the report to a file
        class _Tee:
            def __init__(self, path, other):
                self.f, self.o = open(path, "w", encoding="utf-8"), other

            def write(self, t):
                self.f.write(t)
                self.f.flush()
                if self.o:
                    self.o.write(t)

            def flush(self):
                self.f.flush()
        sys.stdout = _Tee(log_path, sys.stdout)
        sys.stderr = sys.stdout

    def line(k, v):
        print(f"  {k:20s}  {v}")

    print(f"{TITLE} - self-test")
    mods = ["intestinal_gfp.core", "intestinal_gfp.shape", "intestinal_gfp.spectral",
            "intestinal_gfp.spectra", "intestinal_gfp.references", "intestinal_gfp.autofluor",
            "intestinal_gfp.units", "intestinal_gfp.pipeline", "intestinal_gfp.batch",
            "intestinal_gfp.classifier", "intestinal_gfp.report", "intestinal_gfp.presets",
            "intestinal_gfp.figures", "intestinal_gfp.checks", "intestinal_gfp.autooutline",
            "intestinal_gfp.methods", "intestinal_gfp.update", "intestinal_gfp.colours",
            "intestinal_gfp.fiji_rois", "gfpstats", "gfpstats.data", "gfpstats.stats", "gfpstats.plot", "czifile",
            "tifffile", "scipy.optimize", "skimage.segmentation", "sklearn.ensemble"]
    bad = []
    for m in mods:
        try:
            importlib.import_module(m)
        except Exception as exc:
            bad.append(f"{m} ({exc})")
    line("modules", f"{len(mods) - len(bad)}/{len(mods)} imported"
         + (": " + "; ".join(bad) if bad else ""))
    if bad:
        failures.append("modules")

    from intestinal_gfp import references as R
    sets = R.list_sets(R.bundled_folder())
    line("reference sets", f"{len(sets)} built in: " + ", ".join(s.name for s in sets))
    if not sets:
        print("\nself-test FAILED: reference sets")
        return 1
    rs = sets[0]

    # unmixing recovers known abundances
    from intestinal_gfp.spectral import unmix
    unit, g_true, a_true, gut = _synthetic_unit(rs)
    comps, _ = unmix(unit.stack.data[0], rs.matrix)
    nA, nG = np.linalg.norm(rs.autofluor), np.linalg.norm(rs.gfp)
    r_g = float(np.corrcoef((comps[1] * nG)[gut], g_true[gut])[0, 1])
    r_a = float(np.corrcoef((comps[0] * nA)[gut], a_true[gut])[0, 1])
    line("unmixing", f"GFP r={r_g:.3f}, autofluorescence r={r_a:.3f} against the truth")
    if r_g < 0.95 or r_a < 0.95:
        failures.append("unmixing")

    # building a reference set: GFP regions in intestine are GFP + autofluorescence; the
    # autofluorescence is removed by the non-negativity bound
    from intestinal_gfp.references import remove_autofluorescence
    g_n, a_n = rs.gfp / rs.gfp.sum(), rs.autofluor / rs.autofluor.sum()
    mix = 0.55 * g_n + 0.45 * a_n
    got = remove_autofluorescence(mix / mix.sum(), a_n)
    r_b = float(np.corrcoef(got, g_n)[0, 1])
    line("reference builder", f"GFP spectrum recovered from a GFP + autofluorescence region, "
                              f"r={r_b:.4f}")
    if r_b < 0.999:
        failures.append("reference builder")

    # the whole analysis on the synthetic image
    td = tempfile.mkdtemp(prefix="igfp_selftest_")
    prep = None
    try:
        from intestinal_gfp.pipeline import UnmixProvider, prepare_unit, finish_image
        from intestinal_gfp.report import write_report
        from intestinal_gfp.methods import methods_text
        p = Params(reference_set=rs.path)
        prov = UnmixProvider(p)
        prep = prepare_unit(unit, p, prov, decon_dir=os.path.join(td, "unmixed"))[0]
        r = finish_image(prep, p, None, None, mode="manual", roi_mask=gut)["row"]
        pg = Params(reference_set=rs.path, exclude_granules=True)
        prep_g = prepare_unit(_synthetic_unit(rs)[0], pg, UnmixProvider(pg))[0]
        rg = finish_image(prep_g, pg, None, None, mode="manual", roi_mask=gut)["row"]
        line("measurement", f"{r['n_puncta']} puncta (30 planted); residual "
                            f"{r['residual_fraction_in_roi'] * 100:.1f}%; with granules left "
                            f"out: {rg['granule_area_fraction'] * 100:.1f}% of the outline, "
                            f"{rg['granule_objects_dropped']} puncta touching them dropped")
        if not (25 <= r["n_puncta"] <= 33) or not rg["granule_area_fraction"] > 0.02:
            failures.append("measurement")
        r["condition"], r["image_stem"] = "test", "synthetic"
        txt = methods_text(p, [r], prov.describe(), [])
        rep = write_report(td, [r], [("", "")], prov.describe(), p, [], [], methods=txt)
        line("report & methods", f"written ({os.path.getsize(rep)} byte report)")
        import csv
        with open(os.path.join(td, "per_animal.csv"), "w", newline="") as fh:
            wtr = csv.DictWriter(fh, fieldnames=list(r))
            wtr.writeheader()
            wtr.writerow(r)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        line("analysis", f"FAILED: {exc}")
        failures.append("analysis")

    try:
        line("Qt windows", _qt_selftest(td, prep))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        line("Qt windows", f"FAILED: {exc}")
        failures.append("Qt windows")

    print("\nself-test " + ("passed" if not failures else "FAILED: " + ", ".join(failures)))
    return 0 if not failures else 1


def _qt_selftest(td: str, prep) -> str:
    """Build the main, review and Stats windows offscreen and draw them once."""
    import types
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["INTESTINALGFP_NO_PROMPT"] = "1"
    from PySide6.QtWidgets import QApplication
    import matplotlib
    matplotlib.use("QtAgg")
    app = QApplication.instance() or QApplication([])
    from intestinal_gfp.qtui.main_window import MainWindow
    from intestinal_gfp.qtui.review import ReviewDialog
    from gfpstats.qt_stats import StatsWindow
    ctx = types.SimpleNamespace(**{**vars(_qt_context()), "load_settings": lambda: {},
                                   "save_settings": lambda d: None})
    w = MainWindow(ctx)
    w.resize(1100, 900)
    w.show()
    app.processEvents()
    if w.grab().width() < 100:
        raise RuntimeError("main window did not draw")
    if not w._ref_sets:
        raise RuntimeError("main window lists no reference sets")
    msg = "main"
    if prep is not None:
        got = {}
        d = ReviewDialog(w, prep, w.params(), 0, 1, done=lambda dec: got.update(dec), session={})
        d.show()
        app.processEvents()
        d.drawn[:] = False
        d.drawn[60:130, 20:170] = True
        d._redraw()
        d._accept()
        app.processEvents()
        if got.get("action") != "accept" or not got["mask"].any():
            raise RuntimeError("review window did not return an outline")
        msg += ", review"
    from intestinal_gfp.qtui.refbuilder import RefBuilderDialog
    rb = RefBuilderDialog(w, td)
    rb.show()
    app.processEvents()
    if rb.grab().width() < 100:
        raise RuntimeError("reference-set window did not draw")
    rb.close()
    msg += ", reference-set"
    sw = StatsWindow([os.path.join(td, "per_animal.csv")] if os.path.exists(
        os.path.join(td, "per_animal.csv")) else [])
    sw.show()
    app.processEvents()
    for x in (sw, w):
        x.close()
    return msg + " and Stats windows draw"


# --------------------------------------------------------------------------- #

def main_cli(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="IntestinalGFP", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("inputs", nargs="*", help="spectral .czi files or folders")
    ap.add_argument("--out", help="results folder")
    ap.add_argument("--reference", help="reference set (.json)")
    ap.add_argument("--thresholds", help="thresholds.csv of an earlier run (outlines re-used)")
    ap.add_argument("--projection", choices=["max", "sum", "slice"], default="max")
    a = ap.parse_args(argv)
    if a.selftest:
        return run_selftest()
    if not (a.inputs and a.out and a.thresholds):
        ap.error("--cli needs input files or folders, --out and --thresholds (outlines are "
                 "drawn in the window; the command line re-uses them)")
    from intestinal_gfp import references as R
    from intestinal_gfp.batch import read_thresholds, run_batch
    ref = a.reference or next((s.path for s in R.list_sets(R.bundled_folder())), "")
    p = Params(reference_set=ref, z_projection=a.projection)
    res = run_batch(a.inputs, p, a.out, thresholds=read_thresholds(a.thresholds),
                    on_warning=lambda m: print("WARNING:", m))
    print(f"analysed {len(res['rows'])}, skipped {len(res['skipped'])}; results in {a.out}")
    return 0


def _qt_context():
    import types
    return types.SimpleNamespace(TITLE=TITLE, APP_NAME=APP_NAME, load_settings=load_settings,
                                 save_settings=save_settings, make_session_psf=None, TIPS=TIPS)


def main_gui() -> int:
    from intestinal_gfp.qtui.main_window import run_qt
    return run_qt(_qt_context())


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    if any(f in sys.argv for f in ("--cli", "--selftest")):
        rc = main_cli()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(int(rc or 0))
    sys.exit(main_gui())
