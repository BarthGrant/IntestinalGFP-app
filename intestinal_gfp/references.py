"""Stored reference-spectrum library, with match, angle and staleness checks.

A reference set is a JSON file in a ``references/`` folder holding the GFP and
autofluorescence spectra, the channel wavelengths they were measured on, the
acquisition settings taken from the source CZI metadata, the source image paths,
the measurement date and a user-given name.
"""

from __future__ import annotations

import json
import os
import datetime as _dt
from dataclasses import dataclass, field

import numpy as np

from .spectral import (Acquisition, BAND_RE, read_metadata, read_spectral_stack,
                   spectral_angle, condition_number)

SCHEMA_VERSION = 2

# Defaults; all are user-configurable from the GUI/CLI.
ANGLE_WARN_DEG = 38.0        # warn if GFP/autofluorescence separation falls below this
GENOTYPE_ANGLE_WARN_DEG = 5.0  # warn if two genotypes' autofluorescence differs by more
STALE_DAYS = 90              # warn if the reference set is older than this


class ReferenceError(Exception):
    """Raised when a reference set cannot be used for an image at all."""


@dataclass
class ReferenceSet:
    name: str
    gfp: np.ndarray                 # (n_bands,) the main signal (GFP unless renamed)
    autofluor: np.ndarray           # (n_bands,)
    bands: tuple                    # channel names, in order
    wavelengths_nm: tuple
    acquisition: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)   # {'gfp': [...], 'autofluor': [...], ...}
    date_measured: str = ""
    notes: str = ""
    path: str = ""
    schema_version: int = SCHEMA_VERSION
    signal_name: str = "gfp"        # name of the main signal component
    extra: dict = field(default_factory=dict)     # further signals {name: (n_bands,)}
    band_ranges: tuple = ()         # (start_nm, end_nm) per band, when known
    ranges_source: str = ""         # where band_ranges came from, if not the source CZIs

    # ---------------------------------------------------------------- #
    @property
    def matrix(self) -> np.ndarray:
        """(n_components, n_bands) reference matrix, rows ordered
        [autofluorescence, main signal, further signals...]."""
        rows = [np.asarray(self.autofluor, float), np.asarray(self.gfp, float)]
        rows += [np.asarray(v, float) for v in self.extra.values()]
        return np.stack(rows)

    @property
    def component_names(self) -> tuple:
        return ("autofluorescence", self.signal_name, *self.extra.keys())

    @property
    def signal_names(self) -> tuple:
        return (self.signal_name, *self.extra.keys())

    @property
    def angle_deg(self) -> float:
        """Smallest angle between autofluorescence and any signal (and between signals)."""
        return min_pairwise_angle(self.matrix)

    @property
    def condition_number(self) -> float:
        return condition_number(self.matrix)

    def age_days(self) -> "float | None":
        if not self.date_measured:
            return None
        try:
            d = _dt.date.fromisoformat(self.date_measured[:10])
        except ValueError:
            return None
        return (_dt.date.today() - d).days

    def label(self) -> str:
        comps = " + ".join(self.signal_names)
        return (f"{self.name}  ({self.date_measured or 'undated'}, {comps}, "
                f"{self.angle_deg:.1f}\u00b0)")

    # ---------------------------------------------------------------- #
    def to_json(self) -> dict:
        d = dict(schema_version=SCHEMA_VERSION, name=self.name,
                 date_measured=self.date_measured, notes=self.notes,
                 bands=list(self.bands), wavelengths_nm=list(self.wavelengths_nm),
                 signal_name=self.signal_name,
                 spectra=dict(gfp=[float(x) for x in self.gfp],
                              autofluor=[float(x) for x in self.autofluor]),
                 extra_components={k: [float(x) for x in v] for k, v in self.extra.items()},
                 band_ranges=[list(r) for r in self.band_ranges],
                 ranges_source=self.ranges_source,
                 angle_deg=round(self.angle_deg, 3),
                 condition_number=round(self.condition_number, 3),
                 acquisition=self.acquisition, sources=self.sources)
        return d

    def save(self, folder: str, filename: "str | None" = None) -> str:
        os.makedirs(folder, exist_ok=True)
        safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in self.name)
        p = os.path.join(folder, filename or f"{safe}.json")
        with open(p, "w") as fh:
            json.dump(self.to_json(), fh, indent=2)
        self.path = p
        return p

    @classmethod
    def load(cls, path: str) -> "ReferenceSet":
        with open(path) as fh:
            d = json.load(fh)
        if d.get("schema_version", 1) > SCHEMA_VERSION:
            raise ReferenceError(
                f"{path}: reference schema v{d['schema_version']} is newer than this "
                f"app understands (v{SCHEMA_VERSION}). Update the app.")
        return cls(name=d["name"],
                   gfp=np.asarray(d["spectra"]["gfp"], float),
                   autofluor=np.asarray(d["spectra"]["autofluor"], float),
                   bands=tuple(d["bands"]),
                   wavelengths_nm=tuple(d["wavelengths_nm"]),
                   acquisition=d.get("acquisition", {}),
                   sources=d.get("sources", {}),
                   date_measured=d.get("date_measured", ""),
                   notes=d.get("notes", ""), path=path,
                   schema_version=d.get("schema_version", 1),
                   signal_name=d.get("signal_name", "gfp"),
                   extra={k: np.asarray(v, float)
                          for k, v in d.get("extra_components", {}).items()},
                   band_ranges=tuple(tuple(float(x) for x in r)
                                     for r in d.get("band_ranges", [])),
                   ranges_source=d.get("ranges_source", ""))

    # ---------------------------------------------------------------- #
    def learn_ranges(self, acq: Acquisition, source: str = "") -> bool:
        """Take the band ranges from an image with exactly these band names, for a
        reference set saved before ranges were recorded.  Returns True if learned."""
        if self.band_ranges or not acq.band_ranges or tuple(acq.bands) != tuple(self.bands):
            return False
        self.band_ranges = tuple(acq.band_ranges)
        self.ranges_source = source or "an image with the same bands"
        self._model = None
        return True

    def spectral_model(self):
        """Smooth emission densities fitted to this set's band values (needs ranges)."""
        if not self.band_ranges:
            return None
        if getattr(self, "_model", None) is None:
            from .spectra import SpectralModel
            self._model = SpectralModel.fit(self.component_names, self.matrix,
                                            self.band_ranges, band_detectors(self.bands))
        return self._model

    def plan(self, acq: Acquisition, stack: "np.ndarray | None" = None,
             min_extra_bands: int = 1) -> dict:
        """Work out how to unmix an image with this set.

        Returns ``{'mode', 'band_idx', 'refs', 'names', 'ratio', 'angle_deg',
        'condition_number', 'warnings', 'dropped'}`` where ``band_idx`` picks the
        image bands used and ``refs`` (n_components, len(band_idx)) the spectra for
        them.  Modes: 'exact' (same bands; the measured spectra as they are),
        'shared' (the bands both have, with identical ranges) and 'resampled'
        (spectra computed for the image's own bands from the fitted densities).
        Raises ReferenceError when the image cannot be unmixed with this set.
        """
        names = self.component_names
        n_comp = len(names)
        need = n_comp + max(int(min_extra_bands), 0)
        warnings, dropped = [], []
        img_bands = tuple(acq.bands)
        img_ranges = tuple(acq.band_ranges)
        same_names = img_bands == tuple(self.bands)
        same_ranges = (not self.band_ranges or not img_ranges
                       or _ranges_equal(self.band_ranges, img_ranges))
        if same_names and same_ranges:
            refs, idx, mode, ratio = self.matrix, list(range(len(img_bands))), "exact", None
        else:
            if not self.band_ranges:
                raise ReferenceError(
                    f"band mismatch: image has {len(img_bands)} bands "
                    f"{list(img_bands)[:4]}... but reference set '{self.name}' was measured "
                    f"on {len(self.bands)} bands {list(self.bands)[:4]}... and does not "
                    f"record its bands' wavelength ranges, so its spectra cannot be "
                    f"converted. Analyse one image taken with the reference's own settings "
                    f"first in the same run (its ranges are then learned), or add the "
                    f"ranges in 'Build reference set'.")
            if not img_ranges:
                raise ReferenceError(
                    "the image's metadata does not record its bands' wavelength ranges, "
                    "so the reference spectra cannot be converted to its bands")
            # bands with identical name and range: measured values can be used directly
            ref_lookup = {(b, round(r[0], 1), round(r[1], 1)): i
                          for i, (b, r) in enumerate(zip(self.bands, self.band_ranges))}
            shared = [(j, ref_lookup.get((b, round(r[0], 1), round(r[1], 1))))
                      for j, (b, r) in enumerate(zip(img_bands, img_ranges))]
            shared = [(j, i) for j, i in shared if i is not None and r_width(img_ranges[j]) >= 1]
            if len(shared) == len(img_bands) and len(shared) >= need:
                idx = [j for j, _ in shared]
                refs = self.matrix[:, [i for _, i in shared]]
                mode, ratio = "shared", None
            else:
                model = self.spectral_model()
                dets = band_detectors(img_bands)
                covered = model.covered(img_ranges)
                idx = [j for j in range(len(img_bands))
                       if covered[j] and r_width(img_ranges[j]) >= 1]
                dropped = [img_bands[j] for j in range(len(img_bands)) if j not in idx]
                if len(idx) < need:
                    raise ReferenceError(
                        f"only {len(idx)} of the image's {len(img_bands)} bands lie inside "
                        f"the {model.coverage[0]:.0f}-{model.coverage[1]:.0f} nm range the "
                        f"reference set '{self.name}' was measured over; at least {need} "
                        f"are needed for {n_comp} components")
                rr = [img_ranges[j] for j in idx]
                dd = [dets[j] for j in idx]
                ref_gain = tuple(self.acquisition.get("detector_gain", ()) or ())
                if len(set(dd)) < 2:
                    ratio = None                    # one detector only: no ratio needed
                elif tuple(acq.detector_gain) == ref_gain and ref_gain:
                    ratio = model.ratio
                elif stack is not None:
                    ratio, _ = model.fit_ratio_to_image(stack[idx], rr, dd)
                    warnings.append(f"detector gains differ from the reference set "
                                    f"({acq.detector_gain} vs {ref_gain}); detector gain "
                                    f"ratio fitted to this image: {ratio:.2f} (reference "
                                    f"{model.ratio:.2f})")
                else:
                    ratio = model.ratio
                refs = model.predict(rr, dd, ratio=model.ratio if ratio is None else ratio)
                mode = "resampled"
                warnings.append(
                    f"bands differ from reference set '{self.name}': its spectra were "
                    f"converted to this image's {len(idx)} bands (fit error of the "
                    f"reference spectra {max(model.fit_error.values()) * 100:.1f}%)")
                if dropped:
                    warnings.append(f"bands outside the reference's "
                                    f"{model.coverage[0]:.0f}-{model.coverage[1]:.0f} nm "
                                    f"range (or of zero width) left out: "
                                    f"{', '.join(dropped)}")
        ang = min_pairwise_angle(refs)
        cond = condition_number(refs)
        return {"mode": mode, "band_idx": idx, "refs": np.asarray(refs, float),
                "names": names, "ratio": ratio, "angle_deg": ang,
                "condition_number": cond, "warnings": warnings, "dropped": dropped}

    def check_image(self, acq: Acquisition, strict: bool = False) -> dict:
        """Compare an image's acquisition settings against this reference set.

        Returns ``{'ok', 'refuse', 'reason', 'warnings', 'differences'}``.  Band
        compatibility is decided by ``plan``; the settings here are advisory and left
        to the user (refused only with strict matching).
        """
        res = {"ok": True, "refuse": False, "reason": "", "warnings": [], "differences": {}}
        ref_acq = self.acquisition or {}
        for key in Acquisition.ADVISORY:
            if key not in ref_acq:
                continue
            mine, theirs = getattr(acq, key), ref_acq[key]
            if isinstance(theirs, list):
                theirs = tuple(theirs)
            if isinstance(mine, float) and isinstance(theirs, (int, float)):
                same = np.isclose(mine, float(theirs), rtol=1e-6)
            else:
                same = tuple(mine) == tuple(theirs) if isinstance(mine, tuple) else mine == theirs
            if not same:
                res["differences"][key] = (mine, theirs)
                res["warnings"].append(f"{key}: image={mine} vs reference={theirs}")

        if res["differences"]:
            res["ok"] = False
            if strict:
                res["refuse"] = True
                res["reason"] = ("acquisition settings differ from the reference set and "
                                 "strict matching is on: " + "; ".join(res["warnings"]))
        return res

    def check_quality(self, angle_warn: float = ANGLE_WARN_DEG,
                      stale_days: int = STALE_DAYS) -> list:
        """Warnings about the reference set itself (separability, age)."""
        w = []
        if self.angle_deg < angle_warn:
            w.append(f"spectral angle {self.angle_deg:.1f}\u00b0 is below the {angle_warn:.0f}\u00b0 "
                     f"warning threshold - the components may not be separable; "
                     f"unmixed values will be noise-amplified.")
        age = self.age_days()
        if age is not None and age > stale_days:
            w.append(f"reference set is {age} days old (threshold {stale_days}); "
                     f"check it against this session's control slide.")
        return w


def band_detectors(bands) -> list:
    """Detector number of each band, from names like '537-Ch2'."""
    out = []
    for b in bands:
        m = BAND_RE.match(b)
        out.append(int(m.group(2)) if m else 1)
    return out


def r_width(r) -> float:
    return float(r[1]) - float(r[0])


def _ranges_equal(a, b, tol: float = 0.5) -> bool:
    return len(a) == len(b) and all(abs(x[0] - y[0]) <= tol and abs(x[1] - y[1]) <= tol
                                    for x, y in zip(a, b))


def min_pairwise_angle(refs) -> float:
    """Smallest angle (degrees) between any two rows of a reference matrix."""
    R = np.asarray(refs, float)
    best = 180.0
    for i in range(len(R)):
        for j in range(i + 1, len(R)):
            best = min(best, spectral_angle(R[i], R[j]))
    return best


# --------------------------------------------------------------------------- #
# Library
# --------------------------------------------------------------------------- #

def bundled_folder() -> str:
    """The read-only reference library shipped with the program.

    Running from source this is ``references/`` beside ``app.py``.  In a frozen build
    it is inside the program (``_internal/references`` in a Windows folder build,
    ``Contents/Resources/references`` in a Mac .app).  Never save into it: writing
    inside a Mac .app invalidates its code signature.
    """
    import sys
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = [os.path.join(here, "references")]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cands.append(os.path.join(meipass, "references"))
    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(os.path.abspath(sys.executable))
        cands.append(os.path.join(exe_dir, "..", "Resources", "references"))
        cands.append(os.path.join(exe_dir, "_internal", "references"))
    for c in cands:
        if os.path.isdir(c):
            return os.path.normpath(c)
    return os.path.normpath(cands[0])


def is_inside_program(folder: str) -> bool:
    """True if ``folder`` is part of the program itself rather than a user folder."""
    f = os.path.realpath(folder)
    b = os.path.realpath(bundled_folder())
    return (f == b or f.startswith(b + os.sep) or ".app" + os.sep + "Contents" in f
            or os.sep + "_internal" + os.sep in f + os.sep)


def default_folder() -> str:
    """Folder to read reference sets from when none has been chosen: the bundled one."""
    return bundled_folder()


def seed_folder(folder: str) -> list:
    """Copy the bundled reference sets into ``folder`` without overwriting any.

    Returns the file names copied.
    """
    import shutil
    os.makedirs(folder, exist_ok=True)
    src = bundled_folder()
    copied = []
    if os.path.realpath(src) == os.path.realpath(folder) or not os.path.isdir(src):
        return copied
    for fn in sorted(os.listdir(src)):
        if fn.lower().endswith(".json") and not os.path.exists(os.path.join(folder, fn)):
            shutil.copy2(os.path.join(src, fn), os.path.join(folder, fn))
            copied.append(fn)
    return copied


def _same_spectra(a: "ReferenceSet", b: "ReferenceSet") -> bool:
    try:
        return (tuple(a.bands) == tuple(b.bands)
                and tuple(a.component_names) == tuple(b.component_names)
                and np.allclose(a.matrix, b.matrix, rtol=1e-6, atol=1e-9))
    except Exception:
        return False


def fill_ranges_from_bundled(sets: list) -> list:
    """A copy of a built-in set saved before v1.5.1 lacks its band ranges. If a built-in
    set has the same bands and the same spectra, take its ranges (in memory only; the
    user's file is not changed)."""
    if all(s.band_ranges for s in sets):
        return sets
    try:
        bundled = [ReferenceSet.load(os.path.join(bundled_folder(), fn))
                   for fn in sorted(os.listdir(bundled_folder())) if fn.lower().endswith(".json")]
    except Exception:
        return sets
    for s in sets:
        if s.band_ranges:
            continue
        for b in bundled:
            if b.band_ranges and _same_spectra(s, b):
                s.band_ranges = tuple(b.band_ranges)
                s.ranges_source = f"built-in copy of this set ({b.ranges_source})"
                s._model = None
                break
    return sets


def list_sets(folder: "str | None" = None) -> list:
    folder = folder or default_folder()
    if not os.path.isdir(folder):
        return []
    out = []
    for fn in sorted(os.listdir(folder)):
        if fn.lower().endswith(".json"):
            try:
                out.append(ReferenceSet.load(os.path.join(folder, fn)))
            except Exception:
                continue
    fill_ranges_from_bundled(out)
    return sorted(out, key=lambda r: r.date_measured, reverse=True)


# --------------------------------------------------------------------------- #
# Building new reference sets
# --------------------------------------------------------------------------- #

_STACK_CACHE: "dict" = {}


def load_projected_stack(path: str) -> np.ndarray:
    """(n_bands, H, W) for drawing regions: a single plane, or the maximum over the
    slices and time points of a z-stack or time series.  The last few files read are
    kept, so the reference-set window can preview a set without re-reading them."""
    from .spectral import read_planes
    try:
        st = os.stat(path)
        key = (os.path.abspath(path), st.st_mtime, st.st_size)
    except OSError:
        key = None
    if key is not None and key in _STACK_CACHE:
        return _STACK_CACHE[key]
    planes = read_planes(path, read_metadata(path))
    out = planes[0, 0] if planes.shape[0] * planes.shape[1] == 1 else planes.max(axis=(0, 1))
    if key is not None:
        while len(_STACK_CACHE) >= 12:
            _STACK_CACHE.pop(next(iter(_STACK_CACHE)))
        _STACK_CACHE[key] = out
    return out


def spectrum_from_regions(paths_and_masks, normalise: bool = True) -> np.ndarray:
    """Mean spectrum over user-drawn regions, averaged across files.

    ``paths_and_masks`` is an iterable of ``(czi_path, bool_mask)``.  Each file
    contributes one mean spectrum; those are averaged with equal weight so that one
    large region does not dominate.  Background is NOT subtracted - the
    autofluorescence component absorbs broad-spectrum background by construction.
    """
    spectra = []
    for path, mask in paths_and_masks:
        stack = load_projected_stack(path)
        if mask.shape != stack.shape[1:]:
            raise ReferenceError(
                f"{path}: region mask shape {mask.shape} does not match image "
                f"{stack.shape[1:]}")
        if not mask.any():
            raise ReferenceError(f"{path}: region mask is empty")
        spectra.append(stack[:, mask].mean(axis=1))
    if not spectra:
        raise ReferenceError("no regions supplied")
    s = np.mean(spectra, axis=0)
    return s / s.sum() if (normalise and s.sum() > 0) else s


def remove_autofluorescence(spectrum: np.ndarray, af_ref: np.ndarray,
                            fraction: float = 1.0) -> np.ndarray:
    """Strip the autofluorescence contribution from a mixed GFP-region spectrum.

    In intestinal tissue there is no pixel containing GFP and no gut granules, so a
    GFP region drawn there is always a mixture.  The largest multiple of ``af_ref``
    that can be removed while leaving every band non-negative is subtracted; this is
    the standard non-negativity bound and requires no assumption about the GFP shape.

    ``fraction`` < 1 removes proportionally less, for the case where the drawn region
    is known to be genuinely GFP-pure (e.g. coelomocytes) and no removal is wanted
    (pass 0.0).
    """
    s = np.asarray(spectrum, float)
    a = np.asarray(af_ref, float)
    alpha = float(np.min(s / np.maximum(a, 1e-12))) * float(fraction)
    out = s - alpha * a
    out[out < 0] = 0.0
    return out / out.sum() if out.sum() > 0 else out


def build_reference_set(name, gfp_regions, autofluor_regions, notes="",
                        date_measured=None, af_removal: float = 1.0,
                        signal_name: str = "gfp", extra_regions: "dict | None" = None,
                        extra_af_removal: "dict | None" = None) -> ReferenceSet:
    """Build a reference set from region lists of ``(czi_path, mask)``.

    ``af_removal`` controls autofluorescence stripping from the main signal's regions:
    1.0 (default) for regions drawn in granule-bearing tissue such as intestine,
    0.0 when the regions are genuinely granule-free (e.g. coelomocytes).
    ``extra_regions`` adds further fluorophores ``{name: [(czi_path, mask), ...]}``
    (each stripped of autofluorescence by ``extra_af_removal[name]``, default 1.0).
    The bands' wavelength ranges are recorded from the source images, so the set can
    later be converted to images taken with other bands.
    """
    extra_regions = extra_regions or {}
    extra_af_removal = extra_af_removal or {}
    gfp_paths = [p for p, _ in gfp_regions]
    af_paths = [p for p, _ in autofluor_regions]
    extra_paths = [p for regs in extra_regions.values() for p, _ in regs]
    acq = read_metadata(gfp_paths[0])

    for p in gfp_paths + af_paths + extra_paths:
        a = read_metadata(p)
        if tuple(a.bands) != tuple(acq.bands) or (
                a.band_ranges and acq.band_ranges and
                not _ranges_equal(a.band_ranges, acq.band_ranges)):
            raise ReferenceError(
                f"{p}: channel configuration differs from {gfp_paths[0]}; all source "
                f"images for one reference set must share the same lambda configuration.")

    af = spectrum_from_regions(autofluor_regions)

    def signal(regions, removal):
        # average per-file spectra, stripping autofluorescence from each file first
        per_file = []
        for p, mask in regions:
            s = spectrum_from_regions([(p, mask)])
            per_file.append(remove_autofluorescence(s, af, removal) if removal > 0 else s)
        v = np.mean(per_file, axis=0)
        return v / v.sum() if v.sum() > 0 else v

    gfp = signal(gfp_regions, af_removal)
    extra = {n: signal(regs, float(extra_af_removal.get(n, 1.0)))
             for n, regs in extra_regions.items() if regs}

    keep = ("pixel_size_nm", "bit_depth", "laser_nm", "attenuation", "detector_gain",
            "digital_gain", "pinhole_um", "pinhole_airy", "dwell_us", "average_frames",
            "magnification", "numerical_aperture")
    sources = {"gfp": gfp_paths, "autofluor": af_paths}
    sources.update({n: [p for p, _ in regs] for n, regs in extra_regions.items() if regs})
    return ReferenceSet(
        name=name, gfp=gfp, autofluor=af, bands=acq.bands,
        wavelengths_nm=acq.wavelengths_nm,
        acquisition={k: getattr(acq, k) for k in keep},
        sources=sources,
        date_measured=date_measured or acq.date or _dt.date.today().isoformat(),
        notes=notes, signal_name=signal_name or "gfp", extra=extra,
        band_ranges=tuple(acq.band_ranges))


def add_ranges_from_image(ref_path: str, czi_path: str) -> ReferenceSet:
    """Record the band wavelength ranges of an older reference set, taken from an
    image acquired with exactly the same bands, and save the set again."""
    rs = ReferenceSet.load(ref_path)
    acq = read_metadata(czi_path)
    if tuple(acq.bands) != tuple(rs.bands):
        raise ReferenceError(f"{os.path.basename(czi_path)} has other bands than reference "
                             f"set '{rs.name}'; choose an image taken with its settings")
    if not acq.band_ranges:
        raise ReferenceError(f"{os.path.basename(czi_path)} does not record band ranges")
    rs.band_ranges = tuple(acq.band_ranges)
    rs.ranges_source = os.path.basename(czi_path)
    rs.save(os.path.dirname(ref_path), os.path.basename(ref_path))
    return rs


def compare_genotype_autofluorescence(regions_a, regions_b, label_a="genotype A",
                                      label_b="genotype B",
                                      warn_deg: float = GENOTYPE_ANGLE_WARN_DEG) -> dict:
    """Angle between two genotypes' autofluorescence spectra.

    A large angle means one autofluorescence reference will not suit both genotypes,
    and unmixing with a single shared reference would bias one of them.
    """
    sa = spectrum_from_regions(regions_a)
    sb = spectrum_from_regions(regions_b)
    ang = spectral_angle(sa, sb)
    msg = ""
    if ang > warn_deg:
        msg = (f"autofluorescence spectra of {label_a} and {label_b} differ by "
               f"{ang:.1f}\u00b0 (threshold {warn_deg:.0f}\u00b0). One shared autofluorescence "
               f"reference may not suit both genotypes - consider measuring and using a "
               f"separate reference per genotype before quantifying.")
    return {"angle_deg": ang, "spectrum_a": sa, "spectrum_b": sb,
            "label_a": label_a, "label_b": label_b,
            "warn": ang > warn_deg, "message": msg}
