"""The 'Build reference set' window (Qt).

A reference set is the spectrum of each fluorophore (GFP, and any other) and of gut-granule
autofluorescence, measured on the same microscope settings as the images to be unmixed.
Here the user opens lambda-scan images, marks regions in them as GFP, autofluorescence
(animals without GFP, e.g. N2), autofluorescence of a second genotype, or another
fluorophore, sees the spectra and the angle between them, names the set and saves it to
the reference folder.

Regions are drawn freehand, imported from a FIJI RoiSet.zip, or taken as the whole image.
Each region can contribute every pixel in it, or only its brightest pixels: the built-in
MIG-14::GFP set is the brightest 1% of each whole image (4 GFP-strain images, 3 N2
images), with the autofluorescence removed from the GFP spectrum.  The spectra themselves
are computed by references.build_reference_set, exactly as in IntestinalGFP 1.5.1.
"""

from __future__ import annotations

import datetime as _dt
import os

import numpy as np

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
                               QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMessageBox, QPushButton,
                               QRadioButton, QScrollArea, QSlider, QVBoxLayout, QWidget)

from .common import Callout, colour_dot, style_sheet

KINDS = [("signal", "signal (GFP)", "#2fbf5a"),
         ("af", "autofluorescence (animals without GFP, e.g. N2)", "#b0b0b0"),
         ("af_b", "autofluorescence, 2nd genotype (optional)", "#ff6b5b"),
         ("extra", "another fluorophore", "#4f8dff")]
EXTRA_COLOURS = ("#4f8dff", "#e08e0b", "#b56be0", "#e0d20b")
LASSO = "#00e5ff"
MIN_PX = 20


def _section(title: str) -> QLabel:
    lab = QLabel(title)
    lab.setStyleSheet("font-weight: 600; font-size: 13px; margin-top: 8px;")
    return lab


def _muted(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("muted")
    lab.setWordWrap(True)
    return lab


class RefBuilderDialog(QDialog):
    """Build a reference set from regions in lambda-scan images and save it."""

    def __init__(self, parent, ref_folder: str, on_saved=None):
        super().__init__(parent)
        import matplotlib
        matplotlib.use("QtAgg")
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        from matplotlib.widgets import LassoSelector

        self.ref_folder = ref_folder
        self.on_saved = on_saved
        self.files: list = []           # [{path, acq, sum}]
        self.cur = -1
        self.regions: list = []         # [{kind, name, path, mask, source}]
        self.preview = None             # the ReferenceSet last computed, or None
        self.saved_path = None
        self._artists = []
        self._pan_from = None
        self._zoom = 1.0

        self.setWindowTitle("Build reference set")
        self.setStyleSheet(style_sheet())
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ------------------------------ image ------------------------------ #
        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(0)
        bar = QHBoxLayout()
        bar.setContentsMargins(12, 8, 12, 8)
        bar.addWidget(QLabel("Image"))
        self.file_combo = QComboBox()
        self.file_combo.setMinimumWidth(240)
        self.file_combo.activated.connect(self._show_file)
        bar.addWidget(self.file_combo)
        bar.addSpacing(12)
        bar.addWidget(QLabel("brightness"))
        self.bright = QSlider(Qt.Horizontal)
        self.bright.setRange(0, 60)
        self.bright.setValue(30)
        self.bright.setFixedWidth(140)
        self.bright.valueChanged.connect(self._brightness)
        bar.addWidget(self.bright)
        bar.addStretch(1)
        self.zoom_lbl = _muted("whole image")
        bar.addWidget(self.zoom_lbl)
        left.addLayout(bar)

        self.fig = Figure(dpi=100)
        self.fig.patch.set_facecolor("#111")
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_axis_off()
        self.ax.set_facecolor("#111")
        self.im = None
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setFocusPolicy(Qt.StrongFocus)
        self.canvas.setMinimumSize(520, 480)
        self.canvas.installEventFilter(self)
        left.addWidget(self.canvas, 1)
        self.empty_lbl = QLabel("Open the lambda-scan images the reference set is to be measured "
                                "from (step 1 on the right).", self.canvas)
        self.empty_lbl.setStyleSheet("color: #bbb; background: transparent; font-size: 14px;")
        self.empty_lbl.move(24, 24)
        self.empty_lbl.resize(480, 60)
        self.empty_lbl.setWordWrap(True)
        legend = QHBoxLayout()
        legend.setContentsMargins(12, 6, 12, 6)
        self.legend_box = legend
        left.addLayout(legend)
        lw = QWidget()
        lw.setLayout(left)
        outer.addWidget(lw, 1)

        self.lasso = LassoSelector(self.ax, onselect=self._on_lasso,
                                   props=dict(color=LASSO, linewidth=1.5))
        self.canvas.mpl_connect("button_press_event", self._press)
        self.canvas.mpl_connect("motion_notify_event", self._move)
        self.canvas.mpl_connect("button_release_event", self._release)

        # ------------------------------ panel ------------------------------ #
        panel = QWidget()
        panel.setObjectName("sidePanel")
        p = QVBoxLayout(panel)
        p.setContentsMargins(16, 12, 16, 12)
        p.setSpacing(6)

        p.addWidget(_section("1  Images"))
        p.addWidget(_muted("Lambda-scan .czi images taken with exactly the settings of the images "
                           "you will analyse: images of the GFP strain, and of animals without GFP "
                           "(e.g. N2) for the autofluorescence."))
        ob = QPushButton("Open images…")
        ob.clicked.connect(lambda: self.open_files())
        p.addWidget(ob)
        self.files_lbl = _muted("")
        p.addWidget(self.files_lbl)

        p.addWidget(_section("2  Mark regions"))
        p.addWidget(_muted("Choose what the next region is, then drag around it on the image, "
                           "or take the whole image."))
        self.kind_group = QButtonGroup(self)
        self.sig_name = QLineEdit("GFP")
        self.sig_name.setFixedWidth(80)
        self.extra_name = QLineEdit("tagRFP-t")
        self.extra_name.setFixedWidth(80)
        self.kind_btns = {}
        for i, (k, lab, col) in enumerate(KINDS):
            row = QHBoxLayout()
            rb = QRadioButton(lab)
            rb.setIcon(colour_dot(col, 10))
            self.kind_group.addButton(rb, i)
            self.kind_btns[k] = rb
            row.addWidget(rb)
            if k == "signal":
                row.addWidget(self.sig_name)
            elif k == "extra":
                row.addWidget(self.extra_name)
            row.addStretch(1)
            p.addLayout(row)
        self.kind_btns["signal"].setChecked(True)
        self.sig_name.textChanged.connect(lambda _t: self._regions_changed())
        self.extra_name.textEdited.connect(lambda _t: self.kind_btns["extra"].setChecked(True))

        tools = QHBoxLayout()
        self.draw_btn = QPushButton("Draw (D)")
        self.draw_btn.setCheckable(True)
        self.pan_btn = QPushButton("Pan (H)")
        self.pan_btn.setCheckable(True)
        tg = QButtonGroup(self)
        tg.addButton(self.draw_btn)
        tg.addButton(self.pan_btn)
        self.draw_btn.clicked.connect(lambda: self._set_tool("draw"))
        self.pan_btn.clicked.connect(lambda: self._set_tool("pan"))
        whole = QPushButton("Whole image")
        whole.setObjectName("compact")
        whole.setToolTip("Mark the whole image as a region of the chosen kind.")
        whole.clicked.connect(self.add_whole_image)
        fiji = QPushButton("FIJI RoiSet…")
        fiji.setToolTip("Use outlines drawn in FIJI (RoiSet.zip or .roi) for this image.")
        fiji.clicked.connect(lambda: self.import_roiset())
        for w in (self.draw_btn, self.pan_btn, whole, fiji):
            tools.addWidget(w)
        tools.addStretch(1)
        p.addLayout(tools)

        self.region_list = QListWidget()
        self.region_list.setMinimumHeight(120)
        self.region_list.setTextElideMode(Qt.ElideMiddle)
        self.region_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.region_list.itemClicked.connect(self._region_clicked)
        p.addWidget(self.region_list)
        rrow = QHBoxLayout()
        rm = QPushButton("Remove region")
        rm.clicked.connect(self.remove_selected)
        clr = QPushButton("Remove all")
        clr.clicked.connect(self.clear_regions)
        rrow.addWidget(rm)
        rrow.addWidget(clr)
        rrow.addStretch(1)
        p.addLayout(rrow)

        p.addWidget(_section("Pixels used from each region"))
        self.px_all = QRadioButton("every pixel in the region")
        self.px_top = QRadioButton("only the brightest")
        pg = QButtonGroup(self)
        pg.addButton(self.px_all)
        pg.addButton(self.px_top)
        self.top_pct = QDoubleSpinBox()
        self.top_pct.setRange(0.1, 50.0)
        self.top_pct.setSingleStep(0.5)
        self.top_pct.setValue(1.0)
        self.top_pct.setSuffix(" %")
        self.px_all.setChecked(True)
        p.addWidget(self.px_all)
        trow = QHBoxLayout()
        trow.addWidget(self.px_top)
        trow.addWidget(self.top_pct)
        trow.addStretch(1)
        p.addLayout(trow)
        p.addWidget(_muted("The built-in MIG-14::GFP set is the brightest 1% of each whole image. "
                           "Use every pixel for regions you outline closely by hand."))
        self.px_all.toggled.connect(lambda _on: self._regions_changed())
        self.top_pct.valueChanged.connect(lambda _v: self._regions_changed())
        self.strip_cb = QCheckBox("remove the autofluorescence in the GFP regions")
        self.strip_cb.setChecked(True)
        self.strip_cb.setToolTip(
            "GFP regions in the intestine also contain gut-granule autofluorescence, so their "
            "spectrum is a mixture. Ticked, the largest amount of the autofluorescence spectrum "
            "that keeps every band non-negative is removed (as for the built-in set). Untick "
            "only for GFP regions without gut granules, e.g. coelomocytes.")
        self.strip_cb.toggled.connect(lambda _on: self._regions_changed())
        p.addWidget(self.strip_cb)

        p.addWidget(_section("3  Check and save"))
        self.sfig = Figure(figsize=(3.6, 2.4), dpi=100)
        self.sax = self.sfig.add_subplot(111)
        self.scanvas = FigureCanvasQTAgg(self.sfig)
        self.scanvas.setMinimumHeight(220)
        p.addWidget(self.scanvas)
        self.check_lbl = _muted("")
        p.addWidget(self.check_lbl)
        self.callout = Callout()
        p.addWidget(self.callout)
        nrow = QHBoxLayout()
        nrow.addWidget(QLabel("Name"))
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g. MIG-14_GFP_488nm_2026-12")
        self._name_auto = True
        self.name_edit.textEdited.connect(lambda _t: setattr(self, "_name_auto", False))
        nrow.addWidget(self.name_edit, 1)
        p.addLayout(nrow)
        self.save_btn = QPushButton("Save reference set")
        self.save_btn.setObjectName("primary")
        self.save_btn.clicked.connect(self.save)
        brow = QHBoxLayout()
        old = QPushButton("Band ranges for an older set…")
        old.setToolTip("Sets made before IntestinalGFP 1.5 do not record each band's wavelength "
                       "range. Read them from one image taken with that set's settings.")
        old.clicked.connect(self.add_ranges)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        brow.addStretch(1)
        brow.addWidget(close)
        brow.addWidget(self.save_btn)
        p.addLayout(brow)
        p.addStretch(1)
        orow = QHBoxLayout()
        orow.addWidget(old)
        orow.addStretch(1)
        p.addLayout(orow)

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setFixedWidth(450)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(scroll)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._compute)
        for key, fn in (("D", lambda: self._set_tool("draw")), ("H", lambda: self._set_tool("pan")),
                        ("0", lambda: self._apply_view(1.0, *self._whole_centre())),
                        ("+", lambda: self._zoom_by(1.25)), ("=", lambda: self._zoom_by(1.25)),
                        ("-", lambda: self._zoom_by(0.8)),
                        (QKeySequence.Delete, self.remove_selected),
                        (QKeySequence.Undo, self.undo)):
            QShortcut(QKeySequence(key) if isinstance(key, str) else key, self, fn)
        self._set_tool("draw")
        self._legend()
        self._regions_changed()
        scr = self.screen().availableGeometry() if self.screen() else None
        if scr is not None:
            self.resize(min(1400, scr.width() - 60), min(920, scr.height() - 60))
        else:
            self.resize(1300, 880)

    # =================================================================== #
    # files

    def open_files(self, paths=None):
        from ..references import load_projected_stack, read_metadata
        if paths is None:
            paths, _ = QFileDialog.getOpenFileNames(self, "Lambda-scan images", "",
                                                    "Zeiss spectral images (*.czi)")
        added, problems = 0, []
        for path in paths or []:
            if any(os.path.abspath(f["path"]) == os.path.abspath(path) for f in self.files):
                continue
            if path.lower().endswith("_unmixing.czi"):
                problems.append(f"{os.path.basename(path)}: ZEN's unmixed output, not a "
                                f"lambda scan")
                continue
            try:
                acq = read_metadata(path)
                stack = load_projected_stack(path)
            except Exception as exc:
                problems.append(f"{os.path.basename(path)}: {exc}")
                continue
            if len(acq.bands) < 3:
                problems.append(f"{os.path.basename(path)}: {len(acq.bands)} band(s) - not a "
                                f"lambda scan")
                continue
            if self.files:
                a0 = self.files[0]["acq"]
                if tuple(acq.bands) != tuple(a0.bands) or (
                        acq.band_ranges and a0.band_ranges and
                        not _close(acq.band_ranges, a0.band_ranges)):
                    problems.append(f"{os.path.basename(path)}: other bands than "
                                    f"{os.path.basename(self.files[0]['path'])} - one reference "
                                    f"set is measured with one band setting")
                    continue
            self.files.append(dict(path=path, acq=acq, sum=stack.sum(axis=0).astype(np.float32)))
            self.file_combo.addItem(os.path.basename(path))
            added += 1
        if added:
            self._show_file(len(self.files) - 1)
            self._auto_name()
        self._files_text()
        if problems:
            QMessageBox.warning(self, "Build reference set",
                                "Not opened:\n\n" + "\n".join(problems))
        self._regions_changed()
        return added

    def _files_text(self):
        if not self.files:
            self.files_lbl.setText("")
            return
        a = self.files[0]["acq"]
        laser = "/".join(str(x) for x in (a.laser_nm or [])) or "?"
        self.files_lbl.setText(f"{len(self.files)} image(s) · {len(a.bands)} bands "
                               f"({min(a.wavelengths_nm)}–{max(a.wavelengths_nm)} nm) · "
                               f"laser {laser} nm · {a.pixel_size_nm:.1f} nm/px")

    def _auto_name(self):
        if not self._name_auto or not self.files:
            return
        a = self.files[0]["acq"]
        laser = "-".join(str(x) for x in (a.laser_nm or []))
        date = (a.date or _dt.date.today().isoformat())[:7]
        sig = (self.sig_name.text().strip() or "GFP").replace(" ", "_")
        self.name_edit.setText(f"{sig}_{laser}nm_{date}" if laser else f"{sig}_{date}")

    def _show_file(self, i):
        if not (0 <= i < len(self.files)):
            return
        new_shape = self.im is None or self.files[i]["sum"].shape != self.im.get_array().shape
        self.cur = i
        self.file_combo.setCurrentIndex(i)
        img = self.files[i]["sum"]
        self.H, self.W = img.shape
        self._pcts = np.percentile(img, [1, 90, 95, 98, 99, 99.5, 99.8, 99.95, 100])
        if self.im is None:
            self.im = self.ax.imshow(img, cmap="gray", interpolation="nearest")
        else:
            self.im.set_data(img)
            self.im.set_extent((-0.5, self.W - 0.5, self.H - 0.5, -0.5))
        self.empty_lbl.hide()
        self._brightness()
        if new_shape:
            self._apply_view(1.0, *self._whole_centre())
        self._draw_regions()

    def _brightness(self):
        if self.im is None:
            return
        b = 7 - self.bright.value() / 10.0          # 1 .. 7 into the percentile list
        i0, f = int(np.floor(b)), b - np.floor(b)
        p = self._pcts[1:]
        hi = float(p[min(max(i0, 0), 7)] * (1 - f) + p[min(max(i0 + 1, 0), 7)] * f)
        self.im.set_clim(float(self._pcts[0]), max(hi, float(self._pcts[0]) + 1e-6))
        self.canvas.draw_idle()

    # =================================================================== #
    # regions

    def _kind(self):
        """(kind, display name, colour) for the next region."""
        k = KINDS[max(self.kind_group.checkedId(), 0)][0]
        if k == "signal":
            return k, self.sig_name.text().strip() or "GFP", KINDS[0][2]
        if k == "extra":
            n = self.extra_name.text().strip() or "fluorophore"
            names = []
            for r in self.regions:
                if r["kind"] == "extra" and r["name"] not in names:
                    names.append(r["name"])
            if n not in names:
                names.append(n)
            return k, n, EXTRA_COLOURS[names.index(n) % len(EXTRA_COLOURS)]
        return k, {"af": "autofluorescence", "af_b": "autofluorescence 2"}[k], \
            {"af": KINDS[1][2], "af_b": KINDS[2][2]}[k]

    def _colour(self, r):
        if r["kind"] == "extra":
            names = []
            for q in self.regions:
                if q["kind"] == "extra" and q["name"] not in names:
                    names.append(q["name"])
            return EXTRA_COLOURS[names.index(r["name"]) % len(EXTRA_COLOURS)]
        return {"signal": KINDS[0][2], "af": KINDS[1][2], "af_b": KINDS[2][2]}[r["kind"]]

    def add_region(self, mask, source="drawn"):
        if self.cur < 0:
            return False
        if int(mask.sum()) < MIN_PX:
            self.callout.show_message("warn", f"That region has fewer than {MIN_PX} pixels - "
                                              f"ignored.")
            return False
        k, name, _col = self._kind()
        self.regions.append(dict(kind=k, name=name, path=self.files[self.cur]["path"],
                                 mask=mask, source=source))
        self._regions_changed()
        return True

    def add_whole_image(self):
        if self.cur < 0:
            return
        self.add_region(np.ones((self.H, self.W), bool), "whole image")

    def import_roiset(self, path=None):
        from ..fiji_rois import masks_from_roiset
        if self.cur < 0:
            QMessageBox.information(self, "Build reference set", "Open an image first.")
            return
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "FIJI outlines", "",
                                                  "FIJI outlines (*.zip *.roi)")
        if not path:
            return
        try:
            m = masks_from_roiset(path, (self.H, self.W))
        except Exception as exc:
            QMessageBox.critical(self, "Build reference set", f"Could not read {path}: {exc}")
            return
        self.add_region(m, os.path.basename(path))

    def remove_selected(self):
        rows = sorted({i.row() for i in self.region_list.selectedIndexes()}, reverse=True)
        for r in rows:
            if 0 <= r < len(self.regions):
                self.regions.pop(r)
        if rows:
            self._regions_changed()

    def undo(self):
        if self.regions:
            self.regions.pop()
            self._regions_changed()

    def clear_regions(self):
        if self.regions and QMessageBox.question(
                self, "Build reference set", "Remove all regions?") != QMessageBox.Yes:
            return
        self.regions = []
        self._regions_changed()

    def _region_clicked(self, item):
        r = self.regions[self.region_list.row(item)]
        i = next((j for j, f in enumerate(self.files) if f["path"] == r["path"]), -1)
        if i >= 0 and i != self.cur:
            self._show_file(i)

    def _effective(self, r):
        """The pixels of a region that are used: all, or its brightest few percent."""
        m = r["mask"]
        if self.px_all.isChecked():
            return m
        f = next(f for f in self.files if f["path"] == r["path"])
        vals = f["sum"][m]
        if vals.size == 0:
            return m
        cut = np.percentile(vals, 100.0 - self.top_pct.value())
        return m & (f["sum"] >= cut)

    def _regions_changed(self):
        self.region_list.clear()
        for r in self.regions:
            n_used = int(self._effective(r).sum()) if self.files else int(r["mask"].sum())
            label = {"signal": self.sig_name.text().strip() or "GFP"}.get(r["kind"], r["name"])
            stem = os.path.splitext(os.path.basename(r["path"]))[0]
            it = QListWidgetItem(colour_dot(self._colour(r), 10),
                                 f"{label} · {stem} · {r['source']} · {n_used:,} px")
            it.setToolTip(f"{label}: {r['path']} ({r['source']}), {n_used:,} pixels used")
            self.region_list.addItem(it)
        self._auto_name()
        self._draw_regions()
        self._legend()
        self._timer.start()

    def _legend(self):
        lay = self.legend_box
        while lay.count():
            w = lay.takeAt(0).widget()
            if w is not None:
                w.setParent(None)
        shown = [("signal", self.sig_name.text().strip() or "GFP", KINDS[0][2]),
                 ("af", "autofluorescence", KINDS[1][2])]
        if any(r["kind"] == "af_b" for r in self.regions):
            shown.append(("af_b", "autofluorescence 2", KINDS[2][2]))
        seen = []
        for r in self.regions:
            if r["kind"] == "extra" and r["name"] not in seen:
                seen.append(r["name"])
                shown.append(("extra", r["name"], self._colour(r)))
        for _k, txt, col in shown:
            sw = QLabel()
            sw.setPixmap(colour_dot(col, 6).pixmap(12, 12))
            lay.addWidget(sw)
            lab = QLabel(txt)
            lab.setObjectName("muted")
            lay.addWidget(lab)
            lay.addSpacing(10)
        hint = QLabel("scroll to pan · pinch or ⌘/Ctrl-scroll to zoom · 0 whole image")
        hint.setObjectName("muted")
        lay.addStretch(1)
        lay.addWidget(hint)

    def _draw_regions(self):
        for a in self._artists:
            try:
                a.remove()
            except Exception:
                pass
        self._artists = []
        if self.cur < 0:
            self.canvas.draw_idle()
            return
        path = self.files[self.cur]["path"]
        for r in self.regions:
            if r["path"] != path:
                continue
            col = self._colour(r)
            m = r["mask"]
            if m.all():                                    # whole image: a frame
                from matplotlib.patches import Rectangle
                a = Rectangle((-0.5 + 2, -0.5 + 2), self.W - 4, self.H - 4, fill=False,
                              edgecolor=col, linewidth=2.5)
                self.ax.add_patch(a)
                self._artists.append(a)
            else:
                cs = self.ax.contour(m.astype(np.uint8), levels=[0.5], colors=[col],
                                     linewidths=1.6)
                self._artists.append(cs)
            if not self.px_all.isChecked():
                eff = self._effective(r)
                rgba = np.zeros(m.shape + (4,), np.float32)
                c = _hex(col)
                rgba[eff] = (*c, 0.75)
                a = self.ax.imshow(rgba, interpolation="nearest")
                self._artists.append(a)
        self.canvas.draw_idle()

    # =================================================================== #
    # the spectra

    def _groups(self):
        sig, af, af_b, extra = [], [], [], {}
        for r in self.regions:
            item = (r["path"], self._effective(r))
            if r["kind"] == "signal":
                sig.append(item)
            elif r["kind"] == "af":
                af.append(item)
            elif r["kind"] == "af_b":
                af_b.append(item)
            else:
                extra.setdefault(r["name"], []).append(item)
        return sig, af, af_b, extra

    def _compute(self):
        from ..references import (GENOTYPE_ANGLE_WARN_DEG, build_reference_set,
                                  compare_genotype_autofluorescence)
        self.preview = None
        self.genotype = None
        sig, af, af_b, extra = self._groups()
        signame = self.sig_name.text().strip() or "GFP"
        self.sax.clear()
        missing = []
        if not sig:
            missing.append(f"a {signame} region")
        if not af:
            missing.append("an autofluorescence region")
        if missing or not self.files:
            self.check_lbl.setText("")
            self.callout.show_message(
                "idle", ("Open images, then mark " if not self.files else "Still needed: ")
                + " and ".join(missing) + "." if missing else "Open images.")
            self.save_btn.setEnabled(False)
            self.sax.text(0.5, 0.5, "the spectra appear here", ha="center", va="center",
                          transform=self.sax.transAxes, color="#888")
            self.sax.set_axis_off()
            self.scanvas.draw_idle()
            return
        try:
            rs = build_reference_set(
                name=self.name_edit.text().strip() or "unnamed",
                gfp_regions=sig, autofluor_regions=af,
                af_removal=1.0 if self.strip_cb.isChecked() else 0.0,
                signal_name=signame, extra_regions=extra, notes=self._notes())
        except Exception as exc:
            self.callout.show_message("bad", str(exc))
            self.save_btn.setEnabled(False)
            self.scanvas.draw_idle()
            return
        self.preview = rs
        warns = [m for m in rs.check_quality() if "days old" not in m]   # age: not a builder matter
        if af_b:
            try:
                self.genotype = compare_genotype_autofluorescence(
                    af, af_b, label_a="the first genotype", label_b="the second genotype")
            except Exception as exc:
                warns.append(f"could not compare the two genotypes: {exc}")
        self._plot(rs)
        lines = [f"Angle between {rs.signal_name} and autofluorescence {rs.angle_deg:.1f}° "
                 f"(the larger, the better they separate) · condition number "
                 f"{rs.condition_number:.2f}"]
        if rs.extra:
            from ..references import min_pairwise_angle
            lines.append(f"Smallest angle between any two spectra "
                         f"{min_pairwise_angle(rs.matrix):.1f}°")
        if self.genotype is not None:
            g = self.genotype["angle_deg"]
            lines.append(f"Autofluorescence of the two genotypes differs by {g:.1f}° "
                         + ("" if self.genotype["warn"] else
                            f"(under {GENOTYPE_ANGLE_WARN_DEG:.0f}°: one autofluorescence "
                            f"spectrum suits both)"))
            if self.genotype["warn"]:
                warns.append(self.genotype["message"])
        lines.append(f"Measured {rs.date_measured or 'undated'} · from "
                     f"{len({p for p, _ in sig + af + af_b})} image(s)")
        self.check_lbl.setText("\n".join(lines))
        if warns:
            self.callout.show_message("warn", "\n".join(warns))
        else:
            self.callout.show_message("ok", "The spectra are well separated. Name the set and "
                                            "save it.")
        self.save_btn.setEnabled(True)

    def _plot(self, rs):
        ax = self.sax
        ax.set_axis_on()
        bands = list(rs.bands)
        wl = np.array([float(w) for w in rs.wavelengths_nm])
        dets = sorted({b.split("-Ch")[-1] for b in bands}) if all("-Ch" in b for b in bands) else [""]
        cols = [KINDS[1][2], KINDS[0][2]] + list(EXTRA_COLOURS)
        styles = ("-", "--", ":")
        for (cname, spec), col in zip(zip(rs.component_names, rs.matrix), cols):
            spec = np.asarray(spec, float)
            peak = max(float(spec.max()), 1e-12)
            for d, ls in zip(dets, styles):
                ii = [i for i, b in enumerate(bands) if (not d) or b.endswith("Ch" + d)]
                lab = cname if d in ("", dets[0]) else None
                ax.plot(wl[ii], spec[ii] / peak, ls, marker="o", ms=3, color=col, label=lab,
                        lw=1.4)
        ax.set_xlabel("band (nm)" + ("   solid Ch1 · dashed Ch2" if len(dets) > 1 else ""),
                      fontsize=8)
        ax.set_ylabel("relative", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0),
                  ncol=3, borderaxespad=0.2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        self.sfig.tight_layout()
        self.scanvas.draw_idle()

    def _notes(self):
        sig, af, af_b, extra = self._groups()
        signame = self.sig_name.text().strip() or "GFP"
        pix = ("every pixel in each region" if self.px_all.isChecked() else
               f"the brightest {self.top_pct.value():g}% of pixels in each region")
        srcs = sorted({r["source"] for r in self.regions})
        txt = (f"{signame}: {len(sig)} region(s); autofluorescence: {len(af)} region(s)"
               + "".join(f"; {n}: {len(v)} region(s)" for n, v in extra.items())
               + f". Spectra from {pix} ({', '.join(srcs)}); autofluorescence "
               f"{'removed' if self.strip_cb.isChecked() else 'not removed'} from the "
               f"{signame} regions"
               + (" and removed from the other fluorophores' regions" if extra else "")
               + ". Built in IntestinalGFP's 'Build reference set' window.")
        if af_b and self.genotype is not None:
            txt += (f" Autofluorescence of a second genotype ({len(af_b)} region(s)) differs by "
                    f"{self.genotype['angle_deg']:.1f} deg.")
        return txt

    def save(self):
        if self.preview is None:
            return None
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.information(self, "Build reference set", "Give the reference set a name.")
            self.name_edit.setFocus()
            return None
        self.preview.name = name
        self.preview.notes = self._notes()
        safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in name) + ".json"
        dst = os.path.join(self.ref_folder, safe)
        if os.path.exists(dst) and not getattr(self, "_auto_yes", False):
            if QMessageBox.question(self, "Build reference set",
                                    f"There is already a reference set called {safe} in the "
                                    f"reference folder. Replace it?") != QMessageBox.Yes:
                return None
        try:
            path = self.preview.save(self.ref_folder)
        except Exception as exc:
            QMessageBox.critical(self, "Build reference set", f"Could not save: {exc}")
            return None
        self.saved_path = path
        if self.on_saved:
            self.on_saved(path)
        self.accept()
        return path

    def add_ranges(self):
        from ..references import add_ranges_from_image
        rp, _ = QFileDialog.getOpenFileName(self, "The older reference set", self.ref_folder,
                                            "Reference set (*.json)")
        if not rp:
            return
        cp, _ = QFileDialog.getOpenFileName(self, "One image taken with that set's settings", "",
                                            "Zeiss spectral images (*.czi)")
        if not cp:
            return
        try:
            rs = add_ranges_from_image(rp, cp)
        except Exception as exc:
            QMessageBox.critical(self, "Build reference set", str(exc))
            return
        QMessageBox.information(self, "Build reference set",
                                f"Recorded the band ranges of '{rs.name}' from "
                                f"{os.path.basename(cp)}. It can now be used for images taken "
                                f"with other bands.")
        if self.on_saved:
            self.on_saved(rp)

    # =================================================================== #
    # drawing, panning, zooming

    def _set_tool(self, key):
        self.tool = key
        (self.draw_btn if key == "draw" else self.pan_btn).setChecked(True)
        self.lasso.set_active(key == "draw")
        self.canvas.setCursor(Qt.CrossCursor if key == "draw" else Qt.OpenHandCursor)

    def _on_lasso(self, verts):
        from ..review import mask_from_path
        if self.tool != "draw" or self.cur < 0:
            return
        self.add_region(mask_from_path(verts, (self.H, self.W)), "drawn")

    def _press(self, ev):
        if self.tool == "pan" and ev.inaxes is self.ax and ev.button == 1:
            self._pan_from = (ev.x, ev.y)
            self.canvas.setCursor(Qt.ClosedHandCursor)

    def _move(self, ev):
        if self._pan_from is not None:
            dx, dy = ev.x - self._pan_from[0], ev.y - self._pan_from[1]
            self._pan_from = (ev.x, ev.y)
            r = self.canvas.devicePixelRatioF()
            self._pan_px(dx / r, -dy / r)

    def _release(self, ev):
        if self._pan_from is not None:
            self._pan_from = None
            self.canvas.setCursor(Qt.OpenHandCursor)

    def _whole_centre(self):
        return (getattr(self, "W", 1) / 2, getattr(self, "H", 1) / 2)

    def _apply_view(self, zoom, cx, cy):
        if self.im is None:
            return
        zoom = float(min(max(zoom, 1.0), 40.0))
        w, h = self.W / zoom, self.H / zoom
        cw, ch = max(self.canvas.width(), 1), max(self.canvas.height(), 1)
        if w / h > cw / ch:
            h = w * ch / cw
        else:
            w = h * cw / ch
        cx = min(max(cx, min(w / 2, self.W / 2) - 0.5), self.W - 0.5 - min(w / 2, self.W / 2))
        cy = min(max(cy, min(h / 2, self.H / 2) - 0.5), self.H - 0.5 - min(h / 2, self.H / 2))
        self.ax.set_xlim(cx - w / 2, cx + w / 2)
        self.ax.set_ylim(cy + h / 2, cy - h / 2)
        self._zoom = zoom
        self.zoom_lbl.setText("whole image" if zoom < 1.05 else f"zoom ×{zoom:.1f}")
        self.canvas.draw_idle()

    def _centre(self):
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        return (x0 + x1) / 2, (y0 + y1) / 2

    def _zoom_by(self, f, about=None):
        nz = min(max(self._zoom * f, 1.0), 40.0)
        cx, cy = self._centre()
        if about is not None:
            k = self._zoom / nz
            cx, cy = about[0] + (cx - about[0]) * k, about[1] + (cy - about[1]) * k
        self._apply_view(nz, cx, cy)

    def _pan_px(self, dx_px, dy_px):
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        sx = (x1 - x0) / max(self.canvas.width(), 1)
        sy = (y0 - y1) / max(self.canvas.height(), 1)
        cx, cy = self._centre()
        self._apply_view(self._zoom, cx - dx_px * sx, cy - dy_px * sy)

    def _data_at(self, pos):
        r = self.canvas.devicePixelRatioF()
        return self.ax.transData.inverted().transform((pos.x() * r,
                                                       (self.canvas.height() - pos.y()) * r))

    def eventFilter(self, obj, ev):
        if obj is self.canvas and self.im is not None:
            t = ev.type()
            if t == QEvent.Wheel:
                pd, ad = ev.pixelDelta(), ev.angleDelta()
                zoom_mod = bool(ev.modifiers() & (Qt.ControlModifier | Qt.MetaModifier))
                if not pd.isNull() and not zoom_mod:
                    self._pan_px(pd.x(), pd.y())
                else:
                    steps = (ad.y() or ad.x()) / 120.0 if not ad.isNull() else pd.y() / 50.0
                    self._zoom_by(1.25 ** max(-2.0, min(2.0, steps)), about=self._data_at(ev.position()))
                return True
            if t == QEvent.NativeGesture:
                try:
                    if ev.gestureType() == Qt.ZoomNativeGesture:
                        self._zoom_by(1.0 + float(ev.value()), about=self._data_at(ev.position()))
                        return True
                except Exception:
                    pass
            if t == QEvent.Resize:
                QTimer.singleShot(0, lambda: self._apply_view(self._zoom, *self._centre()))
        return super().eventFilter(obj, ev)


def _hex(col: str):
    col = col.lstrip("#")
    return tuple(int(col[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def _close(a, b, tol=0.5) -> bool:
    if len(a) != len(b):
        return False
    return all(abs(float(x) - float(y)) <= tol for ra, rb in zip(a, b) for x, y in zip(ra, rb))
