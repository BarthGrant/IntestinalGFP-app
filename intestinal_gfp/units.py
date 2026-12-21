"""Finding the images to analyse: spectral (lambda) CZI files.

Each CZI file is one analysis unit.  Its raw bands are read when needed; what the
main window needs for its table (pixel size, slices, bands, a thumbnail) comes from the
file's metadata and a quick read.  ZEN ``*_Unmixing.czi`` companions are left out:
their unmixed components are auto-scaled per image, and the raw file is analysed
instead.
"""

from __future__ import annotations

import glob
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

EXTS = (".czi",)


@dataclass
class Stack:
    """The spectral stack of one image, and what is known about it."""
    path: str
    channel: str                         # e.g. "14 bands, 500-595 nm"
    acq: object = None                   # spectral.Acquisition
    pixel_size_um: "float | None" = None
    z_step_um: "float | None" = None
    n_z: int = 1
    n_t: int = 1
    notes: list = field(default_factory=list)
    member: str = ""
    data: "np.ndarray | None" = field(default=None, repr=False)    # (Z, bands, Y, X)

    def load(self) -> np.ndarray:
        """The raw bands of the first time point, (Z, bands, Y, X) float32.  Read each
        time and not kept: a spectral z-stack can take a gigabyte or more."""
        if self.data is not None:
            return self.data
        from .spectral import read_planes
        return read_planes(self.path, self.acq)[0]

    def reader(self):
        """A (Z, Y, X) image for thumbnails: the sum over bands."""
        return self.load().sum(axis=1)


@dataclass
class Unit:
    """One analysis unit: one CZI image (one animal / field)."""
    label: str
    channels: dict                       # {description: Stack} (one entry)
    source: str

    def channel_names(self) -> list:
        return list(self.channels)

    @property
    def stack(self) -> Stack:
        return next(iter(self.channels.values()))


def _z_step_um(path: str) -> "float | None":
    try:
        import czifile
        root = ET.fromstring(czifile.CziFile(path).metadata())
        for e in root.iter("Distance"):
            if e.attrib.get("Id") == "Z":
                v = e.find("Value")
                if v is not None and v.text:
                    return float(v.text) * 1e6
    except Exception:
        pass
    return None


def read_unit(path: str) -> Unit:
    from .spectral import read_metadata
    acq = read_metadata(path)
    if not acq.bands:
        raise ValueError("not a spectral (lambda) image: no bands such as '500-Ch1' in "
                         "its channels" + (f" ({', '.join(acq.components)})" if acq.components else ""))
    wl = acq.wavelengths_nm
    desc = f"{len(acq.bands)} bands, {min(wl)}-{max(wl)} nm" if wl else f"{len(acq.bands)} bands"
    notes = []
    if acq.components:
        notes.append("ZEN unmixed file: its raw bands are used")
    if (acq.n_t or 1) > 1:
        notes.append(f"time series of {acq.n_t} time points: only the first is used")
    px = acq.pixel_size_nm / 1000.0 if np.isfinite(acq.pixel_size_nm) else None
    nz = max(int(acq.n_z or 1), 1)
    st = Stack(path=path, channel=desc, acq=acq, pixel_size_um=px,
               z_step_um=_z_step_um(path) if nz > 1 else None, n_z=nz,
               n_t=max(int(acq.n_t or 1), 1), notes=notes)
    label = os.path.basename(path)
    return Unit(label=label, channels={desc: st}, source=path)


def collect_inputs(paths: list) -> list:
    """Files to analyse from files and folders (folders are searched one level deep and
    in their subfolders)."""
    out = []
    for p in paths:
        if os.path.isdir(p):
            for f in sorted(glob.glob(os.path.join(p, "**", "*"), recursive=True)):
                if f.lower().endswith(EXTS) and os.path.isfile(f):
                    out.append(f)
        elif p.lower().endswith(EXTS):
            out.append(p)
    seen, res = set(), []
    for f in out:
        a = os.path.abspath(f)
        if a not in seen:
            seen.add(a)
            res.append(f)
    # ZEN's *_Unmixing.czi companions are left out, as in IntestinalGFP 1.x: their
    # components are auto-scaled per image, and the raw file is the one to analyse
    return [f for f in res if "_unmixing" not in os.path.basename(f).lower()]


def find_units(paths: list, search_dirs=(), errors: "list | None" = None) -> list:
    units = []
    for p in paths:
        try:
            units.append(read_unit(p))
        except Exception as exc:
            if errors is None:
                raise
            errors.append((p, exc))
    return units
