# Intestinal endosomal GFP analyser

Version 1.5.1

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
| `--thresholds FILE` | re-use the thresholds, drawn regions and classifiers recorded in an earlier run's `thresholds.csv` |
| `--classifier FILE` | find the puncta in every image with a saved classifier (`classifiers/*.joblib`) |
| `--background-radius-um R` | subtract background with this radius before segmenting (0 = off) |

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

* **Different bands are converted, not guessed.** Images taken with the reference set's
  own bands are unmixed directly. Otherwise the bands the image and the reference share
  are used, or, if there are too few, the reference spectra are converted to the
  image's bands (see *Images taken with other bands* below). An image whose bands lie
  outside what the reference measured is skipped with an explanation.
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
* **Main signal name and other fluorophores** — name the main signal (e.g. `gfp` or
  `tagrfp`), and mark regions of **another fluorophore** (e.g. mCherry or tagRFP-t in a
  double-labelled strain) to make a three- or four-component set. Every pair of spectra
  must be distinguishable; the smallest angle between any pair is shown.
* **Older reference sets** — sets made before v1.5 do not record each band's
  wavelength range. **Add band ranges to an older reference set...** reads them from one
  of the CZIs the set was measured on. Without them the app learns the ranges from the
  first image analysed that has the same bands.

---

## Images taken with other bands

A lambda scan on the LSM800 records, for each split position, the light below the split
on one detector and the light above it on the other. Each band's exact range is stored
in the CZI. From v1.5 the reference set stores those ranges too, and fits each spectrum
as a smooth emission curve over wavelength, so it can predict what any other band would
have recorded. For each image the app chooses, in order:

1. **exact** — the image has the reference's bands: unmixed directly (as before).
2. **shared** — the image shares enough bands with the reference: only those are used.
3. **resampled** — otherwise the reference spectra are converted to the image's bands.
   The two detectors' relative gain is fitted from the image itself when its detector
   settings differ from the reference's. Bands outside the reference's range are dropped,
   never extrapolated.

`per_animal.csv` records `unmix_mode`, `bands_used`, `unmix_angle_deg` (smallest angle
between the spectra on the bands used), `unmix_condition_number` and `detector_ratio`,
and the report flags converted images. On synthetic tests the converted spectra give the
same abundances as a reference measured on those bands to within 0.5%. Still, **compare
intensities only between images taken with the same settings**: counts, areas and
fractions are comparable across band settings, but absolute intensities depend on band
widths and detector gains. The app warns when one run mixes band settings.

**Every fluorophore in the image must be in the reference set.** Light from a
fluorophore the set does not contain is forced into the components it does contain.
For example, GFP + RFP images (488 + 561 nm) unmixed with the two-component MIG-14::GFP set
give a GFP image that matches ZEN's three-component GFP (r = 0.93 on Snap-2219), but the
RFP light ends up in the autofluorescence image, from which the intestine outline is
drawn. For such images build a reference set with an RFP component, or check the outlines.

The built-in MIG-14::GFP set records its band ranges from v1.5.1 (read from Snap-2217,
taken with its settings); copies of it saved by earlier versions take them from the
built-in set automatically.

## Autofluorescence, other fluorophores and z-stacks

The **Unmixing** row under Settings (command line in brackets):

* **analyse** (`--component`) — which signal puncta are measured on: the reference set's
  main signal, or any other fluorophore in it. The other signals' mean intensities in
  the intestine are reported as `comp_<name>_mean_in`.
* **autofluorescence from** (`--af-source`):
  * *the reference set* — as before.
  * *control images* (`--af-controls FILES`) — the mean spectrum of the brightest
    granule pixels in images of animals without the fluorescent protein (e.g. N2) from
    the same session. Use this when granule autofluorescence varies between sessions.
    Controls taken with other bands are converted as above.
  * *each image's own pixels* — the brightest granule pixels with the least signal in
    each image. Use only where many granules carry little signal; the app needs at least
    50 such pixels and otherwise falls back to the reference set's spectrum, with a
    warning. Recorded per image in `autofluor_source`.
* **z-stacks** (`--z-projection`) — each slice is unmixed, then the unmixed images are
  combined by **maximum** or **sum** projection, or every slice is analysed separately.
  Time series are analysed one time point at a time. Rows are named e.g.
  `Snap-12.czi [t2 z3]`.

## Saved settings, the report and statistics

* **Save settings... / Load settings...** store every analysis setting, the reference
  set's name, the unmixing choices and the classifier in a small JSON file. Share it so
  everyone in the lab runs the same analysis; from the command line, `--preset FILE`
  (options given on the command line override it).
* **report.html** — written in every results folder: the settings, a per-condition
  summary, any skipped images and warnings, and every image's QC picture with its key
  numbers and flags (high residual, converted bands, settings differences, hand-set
  thresholds). **Open report** opens it after a run.
* **Open in Stats** opens the IntestinalGFP Stats window (the same program as the
  separate Stats app) with the results just written.
* **Check** in the review window's classifier mode estimates how well the classifier
  generalises: it trains on all but one group of your brush strokes and scores the strokes
  it did not see, five times over, and reports the percentage of puncta and background
  pixels classified as you painted them. Below about 80% for either, paint more
  examples, especially where it disagrees.

---

## Setting the region and finding the puncta by hand

Two choices decide what is measured in each image:

1. **The region** (the intestine outline). Automatic: Otsu's threshold on the smoothed
   autofluorescence image (gut granules mark the intestine).
2. **The puncta threshold** - which GFP pixels inside the region count as labelled
   structures. Automatic: median + k x robust SD of the GFP in the region (k = 2.5).

Tick **Review each image by hand** before *Run analysis* and a review window opens
for each image once it is unmixed: the smoothed autofluorescence on the left, the GFP
image on the right, the region outlined in yellow (dotted) on both and the puncta found
in magenta on the GFP image.

**1. Region** - choose one:

* **Draw on GFP** - drag freehand on the GFP image. *Draw* outlines the region (a new
  Draw replaces it); the pen then switches to *Add*, so further strokes add areas; *Erase*
  cuts areas out (a hole, a gonad, an embryo). *Clear drawing* starts again. Turn the pen
  *Off* to zoom and pan with the magnifier and hand (the panels move together), then pick
  the pen again. *GFP display* makes the GFP image brighter or dimmer while you draw.
* **Threshold autofluorescence** - move the region threshold slider (or type a value);
  *Automatic (Otsu)* restores the automatic outline.

The next image opens with the same choice.

**2. Puncta** - choose *Thresholds* (below) or *Classifier* (next section).

**Thresholds** - as in MetaMorph's inclusive threshold, GFP pixels
inside the region whose (lightly smoothed) intensity lies between the two limits are
selected, and highlighted in magenta (*Highlight selected pixels* turns the fill off,
leaving outlines). Move a slider or type a value.

* **Lower threshold** - starts automatic (median + k x SD of the GFP in the region you
  set) and stays automatic until you move it; *Automatic (median + k x SD)* returns to
  it. The window reports it as SD above the region's median.
* **Upper threshold** - starts at the brightest pixel, i.e. no upper limit; *No upper
  limit* returns it there. Pulled down, pixels brighter than it are left out (for
  example saturated spots or leftover gut-granule signal). Bright puncta then lose
  their cores and become rings, exactly as in MetaMorph.

Without an upper limit, touching puncta are split (watershed) as in the automatic
analysis. With one, each connected patch of selected pixels is one object, as
MetaMorph counts them, and the count in the window is the final count. The shape
factors use the lower threshold only.

**3. Accept** (or Return) measures the image. *Skip this image* leaves it out; *Automatic
for all remaining* stops reviewing; *Stop run* ends the run (images already accepted are
written out). The shape factors use the same puncta cutoff and the stability scan is
centred on it.

**What is recorded.** Every run writes **thresholds.csv**: for each image, whether the
region was drawn or thresholded, the thresholds used, how they were set (`auto`, `by hand`,
`earlier run`) and the automatic values beside them. Drawn regions are saved as 8-bit
masks in **rois/** (`<image>_outline.tif`, 255 inside, with the pixel size; they open in
FIJI). The same table is in `run_settings.txt`; `per_animal.csv` carries `outline_mode`,
`threshold_mode`, `roi_threshold_auto`, `puncta_threshold_auto` and
`puncta_k_sigma_effective`.

**Repeating a run exactly.** *Re-use thresholds...* (or `--thresholds thresholds.csv` on
the command line) applies an earlier run's thresholds and drawn regions again - after
changing an unrelated setting, or for a reviewer. Keep `rois/` next to its
`thresholds.csv`. Images not in that file are reviewed (if the box is ticked) or analysed
automatically.

Thresholds are in the image's own units (unmixed detector counts), so a value set on one
image only means the same thing on another imaged identically. Drawing regions and setting
thresholds adds a judgement to every image: decide the rule before you start, and review
the genotypes blind where you can.

## Finding puncta with a trained classifier

Instead of thresholds, the puncta can be found by a pixel classifier that you train by
example - the method of Fiji's Trainable Weka Segmentation and of ilastik, here built
on scikit-image and scikit-learn. Every pixel is described by a set of filtered versions
of the GFP image at several scales (smoothed intensity, edges, texture, from 0.5 to 8
pixels), and a random forest (100 trees) learns from the pixels you paint which
combinations mean "punctum". Because it uses shape and texture as well as brightness, it
can keep dim puncta and reject bright haze that a single threshold cannot separate.

In the review window choose **2. Puncta: Classifier (paint and train)**:

1. **Paint** with *Puncta (green)* over a few GFP structures you want counted, including
   dim ones, and with *Background (blue)* over things you do not: cytoplasmic haze,
   the edge of the region, faint spots you would reject. Short strokes on 10-20 puncta
   and a similar amount of background are usually enough. Zoom in first (pen *Off*,
   magnifier) for small puncta; *brush* sets the stroke radius in pixels.
2. Press **Train**. The puncta it finds are highlighted in magenta. *Show probability*
   shows its confidence for every pixel.
3. **Correct it**: paint over its mistakes (green on missed puncta, blue on false ones)
   and press *Train* again. Each training adds to what it has learned.
4. Set the **Probability cutoff** (default 0.50): higher counts only pixels it is surer
   of. Then *Accept*.

The classifier carries on to the next image, where it is applied straight away; you can
paint more and retrain there, so it learns from several images. **Classifier for all
remaining** analyses this image and every remaining one with the current classifier and
cutoff (the remaining images get the automatic region) without reviewing them.

**Train on both genotypes.** The classifier sees raw brightness (on one intensity scale
fixed when it is first trained, so a 2-fold brighter punctum stays 2-fold brighter). If
it learns only from wild-type images it may judge mutant puncta, which can be brighter or
dimmer, by an unrepresentative standard. Paint a few images of each condition before
applying it to the rest, and check it on images it was not trained on.

**What is saved.** Every classifier version used is saved in `classifiers/`
(`classifier_1.joblib`, ...) and `thresholds.csv` names the file and cutoff used for each
image; `run_settings.txt` lists each classifier (training pixels, images, intensity
scale). With classifier-found puncta the shape factors are computed from the classifier's
puncta (the stability scan, which varies a threshold, is left blank).

**Using a classifier again.** *Load classifier...* in the main window (or `--classifier
FILE` on the command line) applies a saved classifier to every image of a new batch at
its saved cutoff; with *Review each image by hand* ticked it is instead the starting
classifier in the review window, where it can be refined (saved again as a new version).
*Re-use thresholds...* reloads the classifier each image used. Only load classifier
files you or a colleague made: like any Python "pickle" file, a classifier file can run
code when opened. A saved random forest can only be read by the scikit-learn version
that wrote it; the file also keeps the painted pixels, so if it was made by a different
build (e.g. Mac vs Windows) the app retrains it from them with the same settings and
seed, says so, and records it in `run_settings.txt` - results can then differ slightly.

## Background subtraction

**subtract background, radius (µm)** in Settings (`--background-radius-um`; 0 = off, the
default) removes slowly varying background before segmentation, like a rolling-ball or
top-hat filter: a grey-level opening with a square of side 2r + 1 pixels, smoothed with
a Gaussian of r/2, is subtracted. Structures narrower than about twice the radius are
kept; broad, uneven intestinal background is removed, so one threshold (or classifier)
fits the whole intestine. Try a radius somewhat larger than the largest punctum, e.g.
1-2 µm. It changes only how puncta are found: the thresholds, the classifier and the
review window all work on the subtracted image, but every intensity
(`gfp_mean_in`, puncta intensities, punctate fraction) is measured on the unsubtracted
unmixed GFP. The radius is recorded in `per_animal.csv` (`background_radius_um`).

## Outputs

| file | contents |
|---|---|
| `per_animal.csv` | one row per image: abundance, ROI geometry, background, autofluorescence-removed fraction, unmixing residual, puncta metrics, shape factors |
| `per_object.csv` | one row per detected punctum |
| `images/*_unmixed_GFP.tif` etc. | unmixed GFP, autofluorescence and residual images, 32-bit, with pixel size written into the TIFF |
| `images/*_QC.png` | GFP with the intestine outline, the autofluorescence image, and the residual image |
| `thresholds.csv` | for each image: drawn or thresholded region, the thresholds used (lower and upper), how each was set, and the automatic values beside them |
| `rois/*_outline.tif` | regions drawn by hand, as 8-bit masks |
| `classifiers/*.joblib` | each puncta classifier version used, with its training pixels |
| `report.html` | one-page report: settings, summary per condition, warnings, every image's QC picture with its numbers and flags |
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
    review.py               per-image review window: region, thresholds or classifier
    classifier.py           trainable random-forest puncta classifier
    refbuilder.py           'Build reference set' window, FIJI ROI import
    spectra.py              smooth spectral model, band conversion, exact NNLS
    autofluor.py            autofluorescence from control images or each image
    report.py               report.html
    presets.py              saved settings files
gfpstats/                   the Stats window (shared with IntestinalGFP-Stats)
references/                 reference sets (JSON)
intestinal_gfp.spec         PyInstaller one-folder spec
build_mac.command           double-click Mac build launcher
build_mac.sh                macOS build with interpreter checks
.github/workflows/          versioned Mac and Windows builds with in-binary self-test
```
