# IntestinalGFP

Version 2.1.0

Quantifies GFP-tagged endosomal proteins (e.g. MIG-14::GFP) in the *C. elegans*
intestine from **spectral (lambda) confocal images** (Zeiss LSM .czi). Each pixel's
spectrum is **unmixed** into the GFP and the gut's autofluorescence, the intestine is
**outlined by hand**, and puncta are found by thresholds or a trained classifier.

Version 2 keeps the linear unmixing of IntestinalGFP 1.x unchanged and puts it in the
windows, review, report and Stats of wormendosomeAPP 1.6: a step-by-step main window,
one review window with keyboard shortcuts, quality flags, blind review, a draft Methods
paragraph, one colour per condition and figure panels. Version 2.1 adds the
**Build reference set** window (below), so new reference sets are made in the app itself. With the same outlines and
thresholds it gives the same numbers as 1.5.1 (checked on Snap-2243 and Snap-2305:
identical puncta counts, intensities, punctate fractions and autofluorescence numbers).

## Installing

Download the zip for your computer from the
[latest release](https://github.com/BarthGrant/IntestinalGFP-app/releases/latest).
The apps are not signed by Apple or Microsoft, so the first launch needs one extra step.

**Mac (Apple silicon, macOS 15 Sequoia or later)**

1. Unzip, drag **IntestinalGFP** to Applications and double-click it. macOS blocks it;
   click **Done** (not Move to Trash).
2. Open **System Settings > Privacy & Security** and scroll down to **Security**.
3. Click **Open Anyway** (shown for about an hour after the blocked attempt), enter your
   login password, then click **Open**.

This is needed only once. Alternatively, in Terminal, run once:
`xattr -dr com.apple.quarantine /Applications/IntestinalGFP.app`

**Windows 10/11**

1. Right-click the zip and choose **Extract All**. Keep the whole folder together.
2. Double-click **IntestinalGFP.exe** in the extracted folder.
3. If "Windows protected your PC" appears, click **More info**, then **Run anyway**.

At start the app checks GitHub (at most once a day) for a newer version.

## The window

1. **Add images and set conditions** - drag folders of .czi images onto the window (one
   folder per genotype or condition; the folder name becomes the condition). The table
   checks every image against the chosen reference set: ✓ it can be unmixed, • it can
   with a note (e.g. a detector setting differs from the reference's), ! it cannot (and
   why). ZEN's `*_Unmixing.czi` companions are left out: their components are scaled
   per image, so the raw file is analysed instead.
2. **Reference spectra** - the reference set (GFP and autofluorescence spectra), the
   component to measure, and where the autofluorescence spectrum comes from (see below).
   **Experiment presets** save every setting under a name.
3. **Analysis** - what to measure on (maximum or sum projection of a z-stack, or one
   slice chosen for each image; single images are measured as they are), whether to
   **leave gut granules out of the outline**, **blind review**, re-using outlines from an
   earlier run, and a saved puncta classifier. Advanced settings hold the puncta,
   granule and unmixing parameters.
4. **Run** - a summary to check, then every image is unmixed and the review window
   opens for each in turn.
5. **Results** - the report opens by itself; Stats, figure panels and the results folder.

## Reference sets

Reference sets are JSON files in a folder you choose. On first launch the app asks for
that folder (Documents or a shared lab folder), copies the built-in MIG-14::GFP set into
it and remembers it; if IntestinalGFP 1.x already had a folder, that one is used.
**Folder...** changes it; **Add reference set...** copies a set into it. Each set holds
both spectra, the bands and band wavelength ranges they were measured on, the
acquisition settings and the measurement date.

On every image the app checks:

* **Bands**: images taken with the reference's bands are unmixed directly; otherwise
  the bands both share are used, or the reference spectra are converted to the image's
  bands from their fitted emission curves (as in 1.5).
* **Settings**: gain, laser attenuation, pinhole, dwell time, bit depth, pixel size and
  objective are compared; differences are listed in the table and the log (refused only
  with *refuse images taken with other settings* in Advanced settings).
* **Separation**: the angle between the GFP and autofluorescence spectra; below 38° the
  unmixing becomes noisy and the image is flagged.
* **Age**: sets older than 90 days are flagged, as a reminder to check them against the
  session's control slide.

### Building a reference set

**Build reference set...** (step 2) measures a new set from lambda-scan images taken with
exactly the settings of the images you will analyse: images of the GFP strain, and of
animals without GFP (e.g. N2) for the autofluorescence.

1. **Open images...** - all must have the same bands (the window refuses others).
2. Choose what the next region is - **signal** (named, e.g. GFP), **autofluorescence**,
   **autofluorescence, 2nd genotype** (optional: the window reports the angle between the
   two genotypes' autofluorescence and warns above 5°), or **another fluorophore**
   (named, e.g. tagRFP-t, for a three-component set) - then **Draw** around it, take the
   **Whole image**, or use outlines drawn in FIJI (**FIJI RoiSet...**).
3. **Pixels used from each region**: every pixel, or only the brightest few percent.
   The built-in MIG-14::GFP set is the brightest 1% of each whole image (4 GFP-strain
   images, 3 N2 images); rebuilding it this way from those images reproduces it
   (r = 0.99999999 GFP, 0.9999994 autofluorescence).
4. **remove the autofluorescence in the GFP regions** (ticked by default): GFP regions in
   the intestine also contain gut-granule autofluorescence, so the largest amount of the
   autofluorescence spectrum that keeps every band non-negative is removed. Untick only
   for regions without gut granules (e.g. coelomocytes).
5. Check the spectra, the angle between them and any warnings, name the set and
   **Save**. It goes into the reference folder and is selected in step 2. Each file's
   spectrum is averaged with equal weight, so one large region cannot dominate. The set
   records the source images, the acquisition settings, the band ranges and how it was
   made.

**Band ranges for an older set...** (in the same window) adds the band wavelength ranges
to a set made before IntestinalGFP 1.5, from one image taken with its settings.

**Autofluorescence spectrum from**: *the reference set*; *control images* (animals
without GFP imaged the same day: the mean spectrum of their brightest granule pixels);
or *each image* (estimated from its own granules with little GFP - check against
controls).

## The review window

The image shown is the unmixed GFP; **Show** (or V) switches to all bands summed
(before unmixing) and to the unmixed autofluorescence. Set the view (C, then click the
intestine; brightness), draw the outline (D, then A / E to add or erase), and choose the
puncta: the automatic threshold (outline median + k·robust SD), a threshold moved by
hand, or a classifier trained by painting puncta and background. With *leave gut
granules out*, granules found in the unmixed autofluorescence are outlined in orange
and cut out; puncta touching them are dropped. **Exclude...** leaves an image out with
a reason. With one slice per image, a **Slice** slider ([ and ]) chooses the slice.

Keys: C centre · D draw · A add · E erase · H pan · P / B paint puncta / background ·
\+ / − zoom · 0 whole image · V switch image · [ ] slice · Return accept.

### Blind review

Tick **blind review** (step 3) to see the images in random order with file names and
conditions hidden. Results are saved with the real names and conditions in the usual
order, and the methods paragraph says the review was blind. The main window still lists
the files, so for full blinding have someone else set up the run.

## Quality checks

Saturated pixels, a dim signal, a z-stack's sharpest slice at its top or bottom, drift
within a stack, and spectra too close to unmix reliably are flagged above the image in
the review window, on the image's card in the report, and in `per_animal.csv`
(`qc_flags`, `qc_bad`). The report also flags a high unmixing residual and pixels where
the unmixing blew up and were replaced. Stats counts images with red flags as
*flagged*, so they can be marked or left out.

## Outputs

| file | contents |
|------|----------|
| `per_animal.csv` | one row per image: GFP mean/integrated/95th percentile in the outline, outline area, granule fraction, puncta count, density, area, intensity, punctate fraction, shape factors; unmixing: reference set, autofluorescence source, bands, spectral angle, autofluorescence in the outline, autofluorescence-removed fraction, residual fraction, despiked pixels |
| `per_object.csv` | one row per punctum, with its position |
| `images/*_unmixed_gfp.tif`, `*_unmixed_autofluorescence.tif` | the measured images, 32-bit, calibrated |
| `images/*_QC.png` | all bands summed, unmixed GFP with outline and puncta, unmixed autofluorescence with granules, residual |
| `unmixed/*_unmixed.tif` (+ `.json`) | unmixed GFP stacks for figure panels |
| `thresholds.csv`, `rois/` | outlines (calibrated in µm for Fiji), thresholds and slices, for re-use |
| `report.html` | draft Methods, settings, per-condition summary, excluded images, every image's close-up, QC picture and flags |
| `methods.txt` | the draft Methods paragraph; fill in the parts in [brackets] |
| `excluded.csv` | images left out in the review, with the reason |
| `run_settings.txt` | every parameter, the reference set, every image |

**Open in Stats** compares conditions (rank or t tests, all measures, figures).
**Make figure panels...** makes panels from the unmixed images with the same display
range for every panel, a scale bar and a contact sheet by condition.

## Reading the numbers

GFP abundance (`signal_mean_in`) is the mean unmixed GFP inside the outline, in raw
detector units: comparable between animals imaged with the same settings. Do not use
ZEN's `_Unmixing.czi` output instead - ZEN scales each component to its own maximum.
Shape factors are exploratory on punctate signal. The residual fraction diagnoses a poor
reference set; it falls as signal brightness rises, so it is not a test of whether
granule spectra differ between conditions.

## Building

Mac: double-click `build_mac.command`. Windows and Mac builds are made by GitHub Actions
on a `v*` tag; each runs the self-test (synthetic spectral image: unmixing accuracy,
puncta, granules, report, windows) inside the built program.
