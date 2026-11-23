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

from .core import Acquisition, read_metadata, read_spectral_stack, spectral_angle, condition_number

SCHEMA_VERSION = 1

# Defaults; all are user-configurable from the GUI/CLI.
ANGLE_WARN_DEG = 38.0        # warn if GFP/autofluorescence separation falls below this
GENOTYPE_ANGLE_WARN_DEG = 5.0  # warn if two genotypes' autofluorescence differs by more
STALE_DAYS = 90              # warn if the reference set is older than this


class ReferenceError(Exception):
    """Raised when a reference set cannot be used for an image at all."""


@dataclass
class ReferenceSet:
    name: str
    gfp: np.ndarray                 # (n_bands,)
    autofluor: np.ndarray           # (n_bands,)
    bands: tuple                    # channel names, in order
    wavelengths_nm: tuple
    acquisition: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)   # {'gfp': [...], 'autofluor': [...]}
    date_measured: str = ""
    notes: str = ""
    path: str = ""
    schema_version: int = SCHEMA_VERSION

    # ---------------------------------------------------------------- #
    @property
    def matrix(self) -> np.ndarray:
        """(2, n_bands) reference matrix, rows ordered [autofluorescence, GFP]."""
        return np.stack([np.asarray(self.autofluor, float), np.asarray(self.gfp, float)])

    @property
    def component_names(self) -> tuple:
        return ("autofluorescence", "gfp")

    @property
    def angle_deg(self) -> float:
        return spectral_angle(self.gfp, self.autofluor)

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
        return f"{self.name}  ({self.date_measured or 'undated'}, {self.angle_deg:.1f}\u00b0)"

    # ---------------------------------------------------------------- #
    def to_json(self) -> dict:
        return dict(schema_version=self.schema_version, name=self.name,
                    date_measured=self.date_measured, notes=self.notes,
                    bands=list(self.bands), wavelengths_nm=list(self.wavelengths_nm),
                    spectra=dict(gfp=[float(x) for x in self.gfp],
                                 autofluor=[float(x) for x in self.autofluor]),
                    angle_deg=round(self.angle_deg, 3),
                    condition_number=round(self.condition_number, 3),
                    acquisition=self.acquisition, sources=self.sources)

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
                   schema_version=d.get("schema_version", 1))

    # ---------------------------------------------------------------- #
    def check_image(self, acq: Acquisition, strict: bool = False) -> dict:
        """Compare an image's acquisition against this reference set.

        Returns ``{'ok', 'refuse', 'reason', 'warnings', 'differences'}``.
        Channel mismatch is a hard refusal: the spectra simply do not correspond.
        Other setting differences are advisory and left to the user.
        """
        res = {"ok": True, "refuse": False, "reason": "", "warnings": [], "differences": {}}

        if tuple(acq.bands) != tuple(self.bands):
            res.update(ok=False, refuse=True, reason=(
                f"channel mismatch: image has {len(acq.bands)} bands "
                f"{list(acq.bands)[:4]}... but reference set '{self.name}' was measured on "
                f"{len(self.bands)} bands {list(self.bands)[:4]}... "
                f"The spectra do not correspond; this image cannot be unmixed with this set."))
            return res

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
                     f"warning threshold - GFP and autofluorescence may not be separable; "
                     f"unmixed values will be noise-amplified.")
        age = self.age_days()
        if age is not None and age > stale_days:
            w.append(f"reference set is {age} days old (threshold {stale_days}); "
                     f"check it against this session's control slide.")
        return w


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
    return sorted(out, key=lambda r: r.date_measured, reverse=True)


# --------------------------------------------------------------------------- #
# Building new reference sets
# --------------------------------------------------------------------------- #

def spectrum_from_regions(paths_and_masks, normalise: bool = True) -> np.ndarray:
    """Mean spectrum over user-drawn regions, averaged across files.

    ``paths_and_masks`` is an iterable of ``(czi_path, bool_mask)``.  Each file
    contributes one mean spectrum; those are averaged with equal weight so that one
    large region does not dominate.  Background is NOT subtracted - the
    autofluorescence component absorbs broad-spectrum background by construction.
    """
    spectra = []
    for path, mask in paths_and_masks:
        acq = read_metadata(path)
        stack = read_spectral_stack(path, acq)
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
                        date_measured=None, af_removal: float = 1.0) -> ReferenceSet:
    """Build a reference set from region lists of ``(czi_path, mask)``.

    ``af_removal`` controls autofluorescence stripping from the GFP regions:
    1.0 (default) for GFP regions drawn in granule-bearing tissue such as intestine,
    0.0 when the GFP regions are genuinely granule-free (e.g. coelomocytes).
    """
    gfp_paths = [p for p, _ in gfp_regions]
    af_paths = [p for p, _ in autofluor_regions]
    acq = read_metadata(gfp_paths[0])

    for p in gfp_paths + af_paths:
        a = read_metadata(p)
        if tuple(a.bands) != tuple(acq.bands):
            raise ReferenceError(
                f"{p}: channel configuration differs from {gfp_paths[0]}; all source "
                f"images for one reference set must share the same lambda configuration.")

    af = spectrum_from_regions(autofluor_regions)
    # average per-file GFP spectra, stripping autofluorescence from each file first
    per_file = []
    for p, mask in gfp_regions:
        s = spectrum_from_regions([(p, mask)])
        per_file.append(remove_autofluorescence(s, af, af_removal) if af_removal > 0 else s)
    gfp = np.mean(per_file, axis=0)
    gfp = gfp / gfp.sum() if gfp.sum() > 0 else gfp

    keep = ("pixel_size_nm", "bit_depth", "laser_nm", "attenuation", "detector_gain",
            "digital_gain", "pinhole_um", "pinhole_airy", "dwell_us", "average_frames",
            "magnification", "numerical_aperture")
    return ReferenceSet(
        name=name, gfp=gfp, autofluor=af, bands=acq.bands,
        wavelengths_nm=acq.wavelengths_nm,
        acquisition={k: getattr(acq, k) for k in keep},
        sources={"gfp": gfp_paths, "autofluor": af_paths},
        date_measured=date_measured or acq.date or _dt.date.today().isoformat(),
        notes=notes)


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
