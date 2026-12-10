# Intestinal endosomal GFP analyser

Version 1.2.0

Quantifies a GFP-tagged endosomal protein in the *C. elegans* intestine from spectral
(lambda-scan) CZI images, by unmixing GFP from gut-granule autofluorescence against
stored reference spectra.

Nothing in the analysis is specific to any one protein. The reporter is whatever your
GFP reference spectrum describes, and channel wavelengths, pixel size and acquisition
settings are read from each file's own metadata — never assumed.

---

## Running it

**GUI**

```
python app.py
```

Choose images → choose a reference set → set parameters → choose an output folder → Run.
Files are selected explicitly; nothing is picked up implicitly from a folder you did not
point at.

**Command line**

```
python app.py --cli --input /path/to/images --output /path/to/results \
    --reference-set MIG-14_GFP_488nm_2026-09 --conditions folder
```

Useful flags:

| flag | effect |
|---|---|
| `--list-references` | print the reference library and exit |
| `--selftest` | import every module and verify the maths on synthetic data |
| `--conditions {folder,prefix,none}` | how to group files into conditions |
| `--strict-settings-match` | refuse any image whose acquisition differs from the reference set |
| `--shape-stability` | also report how threshold-sensitive each shape factor is (slow) |
| `--puncta-k-sigma`, `--roi-*` | analysis parameters, all recorded in `run_settings.txt` |
| `--thresholds FILE` | re-use the thresholds recorded in an earlier run's `thresholds.csv` |

---

## The reference library

Reference sets live as JSON files in a folder you choose. On first launch the app asks
for that folder (Documents or a shared lab folder both work), copies the built-in
MIG-14::GFP set into it, and remembers it; **Change folder...** under the reference set
switches to another. New sets from **Build reference set...** are saved there. From the
command line, `--references FOLDER` overrides the remembered folder. Each set stores both
spectra, the channel wavelengths they were measured on, the acquisition settings read
from the source CZIs, the source file paths, the measurement date, and your name for it.
The app remembers the last set you used.

**Checks applied on every run**

* **Channel mismatch is refused.** If an image's lambda configuration differs from the
  reference set's, the spectra do not correspond and that image is skipped with an
  explanation. This is not overridable — it is not a judgement call.
* **Setting differences are warned, not refused.** Gain, laser attenuation, pinhole,
  dwell time, bit depth, pixel size and objective are compared and any difference is
  listed item by item, then recorded in `run_settings.txt` as an accepted mismatch.
  `--strict-settings-match` turns these into refusals.
* **Spectral angle** between the two references is shown in the window and logged; below
  38° (configurable) you get a warning, because below roughly 20–30° the two components
  are not separably distinguishable in practice.
* **Staleness.** Past 90 days (configurable) the app reminds you to check the set against
  that session's control slide.

### Building a new reference set

`Build reference set...` in the GUI. Open one or more CZIs, mark each region as GFP,
autofluorescence, or autofluorescence from a second genotype, then either drag to
outline it or import a FIJI `RoiSet.zip`. Regions from several files are averaged with
equal weight, so one large region cannot dominate. You see both spectra and the angle
between them before anything is saved, and you name the set yourself.

* **GFP reference** — from GFP-expressing tissue *without gut granules* (coelomocytes in
  the same animals, or a non-intestinal GFP strain), imaged at the same settings. If you
  can only draw in intestine, leave the stripping box ticked: every intestinal GFP pixel
  also contains granule autofluorescence, so the raw region spectrum is a mixture, and
  the app removes the largest multiple of the autofluorescence reference that keeps all
  bands non-negative.
* **Autofluorescence reference** — from non-transgenic intestine at the same stage.
* **Two genotypes** — supply autofluorescence regions from both and the app reports the
  angle between their spectra. Above 5° it warns that one shared autofluorescence
  reference may not suit both genotypes.

---

## Setting thresholds by hand

Two thresholds decide what is measured in each image:

1. **Intestine outline** - applied to the smoothed autofluorescence image (gut granules
   mark the intestine). Automatic: Otsu's threshold.
2. **Puncta** - applied to the GFP image inside that outline. Automatic: median + k x
   robust SD of the GFP in the outline (k = 2.5 by default).

Tick **Set thresholds by hand** before *Run analysis* and a review window opens for each
image once it is unmixed. The left panel shows the intestine outline (yellow, dotted) on
the autofluorescence image; the right panel shows the puncta found (magenta) inside it on
the GFP image. Each starts at its automatic value. Move a slider, or type a value, and the
outlines redraw; zoom with the magnifier (the panels move together). Below each slider
the window reports the outline's area and the puncta cutoff as SD above the median, with
the automatic value for comparison. Until you move the puncta slider it stays automatic,
recalculated for whatever outline you set.

* **Accept** (or Return) measures the image at these thresholds.
* **Skip this image** leaves it out (listed as skipped in the log and run settings).
* **Automatic for this and all remaining images** stops reviewing.
* **Stop run** ends the run; images already accepted are written out.

The shape factors use the same puncta cutoff, and the stability scan is centred on it.

Every run writes **thresholds.csv**: for each image, the intestine and puncta thresholds
used, how they were set (`auto`, `by hand`, `earlier run`), the automatic values beside
them, and the puncta cutoff as k. The same table is in `run_settings.txt`, and
`per_animal.csv` carries `threshold_mode`, `roi_threshold_auto`,
`puncta_threshold_auto` and `puncta_k_sigma_effective`.

**Repeating a run exactly.** *Re-use thresholds...* (or `--thresholds thresholds.csv` on
the command line) applies the thresholds recorded in an earlier run, so hand-set results
can be reproduced - for example after changing an unrelated setting, or by a reviewer.
Images not in that file are reviewed (if *Set thresholds by hand* is ticked) or
thresholded automatically.

Thresholds are in the image's own units (unmixed detector counts), so a value set on one
image only means the same thing on another imaged identically. Setting thresholds by hand
adds a judgement to every image: decide the rule you are applying before you start, and
review the genotypes blind where you can.

## Outputs

| file | contents |
|---|---|
| `per_animal.csv` | one row per image: abundance, ROI geometry, background, autofluorescence-removed fraction, unmixing residual, puncta metrics, shape factors |
| `per_object.csv` | one row per detected punctum |
| `images/*_unmixed_GFP.tif` etc. | unmixed GFP, autofluorescence and residual images, 32-bit, with pixel size written into the TIFF |
| `images/*_QC.png` | GFP with the intestine outline, the autofluorescence image, and the residual image |
| `thresholds.csv` | the intestine and puncta thresholds used for each image, how each was set, and the automatic values beside them |
| `run_settings.txt` | version, reference set and its angle/date/sources/acquisition, every parameter, per-condition residual medians, every file analysed, the thresholds used per image, and every accepted settings mismatch |

### Reading the numbers

**Abundance** is `gfp_mean_in` — mean unmixed GFP inside the intestine ROI, in raw
detector units. These are comparable between animals imaged at the same settings.

> Do **not** substitute ZEN's `_Unmixing.czi` output for this. ZEN writes every component
> of every image auto-scaled so its own maximum is exactly 255 (`AutoScale=true`, with no
> scale factor stored), so a mean taken from it is really *mean ÷ that image's own
> maximum*. On this dataset that compressed a genuine 2.34× abundance difference to
> 1.29×. The app computes components from raw counts for exactly this reason, and refuses
> `*_Unmixing.czi` files as analysis input.

**Shape factors** are exploratory. On punctate signal — objects a few pixels across — a
skeleton has almost no network to measure, and the network-shaped metrics then track
where the detection threshold fell rather than the sample. Run `--shape-stability` and
check the per-metric coefficient of variation before reporting any of them. On the
MIG-14::GFP dataset only mean branch length was stable in every animal.

**Residual fraction** is a diagnostic for a bad reference set or a mis-specified channel
configuration, and it is flagged per image and summarised per condition. It is *not* a
test of whether granule spectra differ between conditions: it is strongly anti-correlated
with signal brightness (rho ≈ −0.95, including within a single genotype), so a brighter
group will always show a lower residual. Comparing granule spectra needs a
brightness-matched comparison instead.

---

## Building a standalone app

**macOS**

Double-click `build_mac.command` in Finder. It finds a suitable Python (python.org,
Homebrew, conda or pyenv; 3.10+ with Tk 8.6+), builds in a private virtual environment,
and saves the output to `build_log.txt`. Or, from Terminal:

```
bash build_mac.sh
```

The script refuses Apple's system Python (3.9 in `/System/Library`), whose Tk crashes
under PyInstaller, and requires Tk 8.6+. Use a python.org interpreter or
`brew install python-tk`:

```
PYTHON=/usr/local/bin/python3 bash build_mac.sh
```

The result is `dist/IntestinalGFP.app`, a normal Mac app: double-click it (no Terminal
window) or drag it to Applications. The built-in reference sets are inside it, read-only;
your own sets live in the folder you choose on first launch, so rebuilding or replacing
the app never touches them. The script
runs the built binary's startup check and self-test and fails the build if either does.

**Windows**

Push a `v*` tag, or run the `build-windows` workflow manually. It builds with the same
spec, then runs `--selftest` *inside the frozen binary* and fails the build on any
missing module — a frozen build can import cleanly in CI and still break at run time.
The artifact is named with the version.

The PyInstaller spec deliberately does **not** exclude scipy or scikit-image submodules.
Both load parts of themselves lazily; excluding submodules the code never names directly
yields a binary that starts and then fails inside `scipy.optimize` or
`skimage.morphology`. The folder is larger, and it works.

---

## Layout

```
app.py                      GUI and CLI, version string, self-test
intestinal_gfp/
    core.py                 metadata, unmixing, despiking, ROI, puncta
    references.py           reference library, match/angle/staleness checks
    pipeline.py             per-image analysis, TIF and QC output, run_settings
    batch.py                batch runner, condition grouping
    shape.py                shape factors and their stability scan
    review.py               per-image threshold review window
    refbuilder.py           'Build reference set' window, FIJI ROI import
references/                 reference sets (JSON)
intestinal_gfp.spec         PyInstaller one-folder spec
build_mac.command           double-click Mac build launcher
build_mac.sh                macOS build with interpreter checks
.github/workflows/          versioned Mac and Windows builds with in-binary self-test
```
