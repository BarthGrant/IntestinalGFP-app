"""Load ``per_animal.csv`` result tables into one table.

Each row is one animal (one image).  The condition comes from the file's own
``condition`` column; where that is blank it falls back to the name of the folder the
CSV sits in, so two separate runs (e.g. ``wild_type/`` and ``mutant/``) combine
without editing.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field

# Friendly names for the columns people usually plot, in menu order.
KEY_METRICS = [
    # wormendosomeAPP, in the order they are shown
    ("puncta_per_100um2", "Puncta per 100 µm²"),
    ("n_puncta", "Number of puncta"),
    ("puncta_intensity_median", "Punctum intensity (median, a.u.)"),
    ("puncta_area_um2_median", "Punctum area (median, µm²)"),
    ("punctate_fraction_of_signal", "Fraction of signal in puncta"),
    ("signal_mean_in", "Signal (mean in outline, a.u.)"),
    ("signal_integrated_in", "Integrated signal in outline (a.u.)"),
    ("signal_p95_in", "Signal 95th percentile in outline (a.u.)"),
    ("signal_mean_out", "Signal outside the outline (mean, a.u.)"),
    ("roi_area_um2", "Outline area (µm²)"),
    ("roi_area_fraction", "Outline area (fraction of the image)"),
    ("shape_structure_area_um2", "Segmented structure area (µm²)"),
    ("shape_skeleton_length_um", "Skeleton length (µm)"),
    ("shape_n_branches", "Branches (count)"),
    ("shape_n_junctions", "Junctions (count)"),
    ("shape_mean_branch_length_um", "Mean branch length (µm)"),
    ("shape_tubule_length_per_area", "Tubule length per area (µm/µm²)"),
    ("shape_junctions_per_um", "Junctions per µm"),
    ("shape_tubularity_index", "Tubularity index"),
    ("signal_mean_in_incl_granules", "Signal incl. gut granules (mean, a.u.)"),
    ("granule_area_fraction", "Gut granule fraction of outline"),
    # IntestinalGFP results, if such a table is loaded
    ("gfp_mean_in", "GFP abundance (mean unmixed GFP in intestine, a.u.)"),
    ("gfp_integrated_in", "Integrated GFP in intestine (a.u.)"),
    ("gfp_p95_in", "GFP 95th percentile in intestine (a.u.)"),
    ("punctate_fraction_of_gfp", "Fraction of GFP in puncta"),
    ("af_mean_in", "Autofluorescence (mean in intestine, a.u.)"),
    ("autofluor_removed_fraction", "Fraction of signal removed as autofluorescence"),
    ("residual_fraction_in_roi", "Unmixing residual fraction"),
]
LABELS = dict(KEY_METRICS)

# The panel set used for the one-click summary figure.
SUMMARY_METRICS = ["gfp_mean_in", "puncta_per_100um2", "puncta_intensity_median",
                   "punctate_fraction_of_gfp", "puncta_area_um2_median",
                   "shape_mean_branch_length_um",
                   # wormendosomeAPP names (whichever the results have are used)
                   "signal_mean_in", "punctate_fraction_of_signal"]

# Columns that are identifiers or settings, never offered as measurements.
NOT_METRICS = {"file", "path", "condition", "residual_flag", "acquisition_mismatch",
               "pixel_size_nm", "n_bands", "roi_threshold", "puncta_threshold",
               "raw_max", "raw_saturated_px", "despiked_px", "qc_flags", "qc_bad", "qc_n_bad", "qc_n_warn", "outline_how",
               # settings recorded per image by IntestinalGFP 1.2-1.4, not measurements
               "threshold_mode", "outline_mode", "roi_threshold_auto",
               "puncta_threshold_auto", "puncta_k_sigma_effective",
               "puncta_threshold_upper", "puncta_method", "classifier_cutoff",
               "background_radius_um",
               # settings recorded per image by wormendosomeAPP
               "channel", "dapi_channel", "z_step_um", "n_z", "z_projection",
               "camera_background", "deconvolution", "decon_iterations", "decon_noise", "decon_device",
               "psf_sa_waves", "psf_fwhm_lateral_nm", "psf_fwhm_axial_nm",
               "granule_objects_dropped", "image_stem"}


def label_for(metric: str) -> str:
    return LABELS.get(metric, metric.replace("_", " "))


def _num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


@dataclass
class Animal:
    file: str
    condition: str
    source: str                      # the CSV it came from
    values: dict = field(default_factory=dict)
    residual_high: bool = False
    settings_mismatch: str = ""
    qc_bad: str = ""                 # wormendosomeAPP quality flags marked 'bad'

    @property
    def flagged(self) -> bool:
        return self.residual_high or bool(self.settings_mismatch) or bool(self.qc_bad)


def _from_other_app(path: str) -> bool:
    """True for a per_animal.csv written by IntestinalGFP (its measures are named
    gfp_*, this app's signal_*); mixing the two would compare unlike measurements."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            head = next(csv.reader(fh), [])
    except OSError:
        return False
    return "gfp_mean_in" in head and "signal_mean_in" not in head


@dataclass
class Dataset:
    animals: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    order: list = field(default_factory=list)        # condition display order
    renames: dict = field(default_factory=dict)      # original -> shown name
    hidden: set = field(default_factory=set)         # original names left out
    other_app: list = field(default_factory=list)    # tables of another app, not read

    # ---- loading ---------------------------------------------------------
    def add_path(self, path: str) -> list:
        """Add a per_animal.csv, or every per_animal.csv under a folder.

        Returns the CSV paths actually read.
        """
        found = []
        if os.path.isdir(path):
            for root, _dirs, files in os.walk(path):
                for fn in files:
                    if fn.lower() == "per_animal.csv":
                        fp = os.path.join(root, fn)
                        if _from_other_app(fp):     # e.g. an IntestinalGFP run lying in
                            self.other_app.append(fp)   # a subfolder
                        else:
                            found.append(fp)
            found.sort()
        elif os.path.isfile(path):
            found = [path]
        read = []
        for f in found:
            if os.path.abspath(f) in (os.path.abspath(s) for s in self.sources):
                continue
            self._read_csv(f)
            read.append(f)
        return read

    def _read_csv(self, path: str):
        folder = os.path.basename(os.path.dirname(os.path.abspath(path))) or "condition"
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rdr = csv.DictReader(fh)
            if not rdr.fieldnames or "file" not in rdr.fieldnames:
                raise ValueError(f"{path} does not look like a results "
                                 f"per_animal.csv (no 'file' column)")
            for row in rdr:
                cond = (row.get("condition") or "").strip() or folder
                vals = {k: _num(v) for k, v in row.items()
                        if k not in NOT_METRICS and k is not None}
                self.animals.append(Animal(
                    file=row.get("file", ""), condition=cond, source=path, values=vals,
                    residual_high=(row.get("residual_flag", "").strip().upper() == "HIGH"),
                    settings_mismatch=(row.get("acquisition_mismatch") or "").strip(),
                    qc_bad=((row.get("qc_bad") or row.get("qc_flags") or "").strip()
                            if (_num(row.get("qc_n_bad")) or 0) > 0 else "")))
                if cond not in self.order:
                    self.order.append(cond)
        self.sources.append(path)

    def clear(self):
        self.__init__()

    # ---- views -----------------------------------------------------------
    def metrics(self) -> list:
        """Numeric columns with at least one finite value, key ones first."""
        have = set()
        for a in self.animals:
            for k, v in a.values.items():
                if v == v:
                    have.add(k)
        if "granule_area_fraction" not in have:     # no DAPI channel: the same as signal
            have.discard("signal_mean_in_incl_granules")
        keys = [k for k, _ in KEY_METRICS if k in have]
        rest = sorted(have - set(keys))
        return keys + rest

    def shown_name(self, cond: str) -> str:
        return self.renames.get(cond, cond)

    def conditions(self) -> list:
        """Original condition names, in display order, excluding hidden ones."""
        return [c for c in self.order if c not in self.hidden]

    def groups(self, metric: str, exclude_flagged: bool = False):
        """``[(shown_name, values, flags, files)]`` for each visible condition."""
        out = []
        for c in self.conditions():
            vals, flags, files = [], [], []
            for a in self.animals:
                if a.condition != c:
                    continue
                v = a.values.get(metric, float("nan"))
                if v != v:
                    continue
                if exclude_flagged and a.flagged:
                    continue
                vals.append(v)
                flags.append(a.flagged)
                files.append(a.file)
            out.append((self.shown_name(c), vals, flags, files))
        return out

    def flagged_animals(self) -> list:
        return [a for a in self.animals if a.flagged and a.condition not in self.hidden]
