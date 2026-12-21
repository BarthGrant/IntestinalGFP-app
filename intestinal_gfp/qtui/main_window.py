"""The main window (Qt): five numbered steps, each with a status mark.

1  Add images and set conditions   - a drop zone, then a table with thumbnails
2  Reference spectra               - the reference set each image is checked against
3  Analysis                        - what to measure on, gut granules, outlines
4  Run                             - one main button, a status line, details on demand
5  Results                         - report, Stats, figure panels

Every problem is explained once, in the step it belongs to; the Run step only points
to it.  The analysis itself is the shared ``intestinal_gfp`` code.
"""

from __future__ import annotations

import datetime
import glob
import json
import os
import sys
import threading
import traceback

from PySide6.QtCore import QByteArray, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox,
                               QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFrame,
                               QGridLayout, QHBoxLayout, QHeaderView, QInputDialog,
                               QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QRadioButton,
                               QScrollArea, QSizePolicy, QStackedWidget, QTableWidget,
                               QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)

from ..params import Params
from .common import (Bridge, Callout, Collapsible, DropZone, StepCard, ThumbnailMaker,
                     app_icon, colour_dot, style_sheet, thumb_icon, tone)

STACK_EXTS = (".czi",)
AF_CHOICES = [("reference", "the reference set"), ("controls", "control images"),
              ("per_image", "each image (own granules)")]
Z_CHOICES = [("max", "maximum projection"), ("sum", "sum projection"),
             ("slice", "one slice (chosen for each image)")]
Z_OLD = {"each": "slice"}        # IntestinalGFP 1.x analysed each slice separately


def _num_ok(text: str, allow_blank=False) -> bool:
    if allow_blank and not text.strip():
        return True
    try:
        float(text)
        return True
    except ValueError:
        return False


class MainWindow(QMainWindow):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.TITLE = ctx.TITLE
        self.setWindowTitle(self.TITLE)
        self.setWindowIcon(app_icon())
        self.settings = ctx.load_settings()
        self.files, self.units, self.unit_errors = [], [], []
        self.search_dirs, self.cond_override = [], {}
        self.classifier, self.classifier_path, self.recorded_path = None, "", ""
        self._clf_session = {}
        self._ref_sets, self._ref_paths = [], []
        self.ref_folder = None
        self._loading = True
        self._running = False
        self._n_bad = 0
        self._rows = []
        self.bridge = Bridge(self)
        self.thumbs = ThumbnailMaker(self)
        self.thumbs.ready.connect(self._thumb_ready)
        lo = self.settings.get("last_results", "")
        self.last_out = lo if lo and os.path.exists(os.path.join(lo, "per_animal.csv")) else ""
        rp = os.path.join(self.last_out, "report.html") if self.last_out else ""
        self.last_report = rp if rp and os.path.exists(rp) else ""
        d = Params().to_dict()
        d.update({k: v for k, v in self.settings.get("params", {}).items() if k in d})
        self.fields = {}
        self.setStyleSheet(style_sheet())
        self._menus()

        root = QWidget()
        rl = QVBoxLayout(root)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        self.banner = QFrame()
        self.banner.setObjectName("banner")
        self.banner.hide()
        rl.addWidget(self.banner)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        rl.addWidget(scroll, 1)
        page = QWidget()
        scroll.setWidget(page)
        self.page = QVBoxLayout(page)
        self.page.setContentsMargins(16, 14, 16, 16)
        self.page.setSpacing(12)
        self.setCentralWidget(root)

        self._build_step1()
        self._build_step2(d)
        self._build_step3(d)
        self._build_step4()
        self._build_step5()
        self.page.addStretch(1)

        self.ref_folder = self._ref_folder_saved()
        self._load_ref_sets(d.get("reference_set", ""))
        self.setAcceptDrops(True)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(self._save_now)
        self._loading = False
        self._fill_table()
        self._validate()
        geo = self.settings.get("qt_geometry")
        if geo:
            try:
                self.restoreGeometry(QByteArray.fromBase64(geo.encode()))
            except Exception:
                pass
        else:
            self.resize(1180, 940)
        self.setMinimumSize(980, 640)
        self.say(f"{self.TITLE} started.")
        QTimer.singleShot(2500, lambda: self._check_updates(quiet=True))
        if not self.ref_folder and not os.environ.get("INTESTINALGFP_NO_PROMPT"):
            QTimer.singleShot(600, lambda: self.choose_ref_folder(first_run=True))

    # =================================================================== #
    # building the steps

    def _field(self, key, d, width=70, blank_zero=False, tip=None):
        e = QLineEdit()
        v = d.get(key, "")
        e.setText("" if blank_zero and not float(v or 0) else (f"{v:g}" if isinstance(v, float) else str(v)))
        if blank_zero:
            e.setPlaceholderText("from file")
        e.setFixedWidth(width)
        tip = tip or self.ctx.TIPS.get(key)
        if tip:
            e.setToolTip(tip)
        e.textChanged.connect(lambda _=None, k=key: self._changed(k))
        self.fields[key] = e
        return e

    @staticmethod
    def _row(*widgets, stretch=True, spacing=8):
        h = QHBoxLayout()
        h.setSpacing(spacing)
        for w in widgets:
            if isinstance(w, str):
                lab = QLabel(w)
                h.addWidget(lab)
            elif w is None:
                h.addSpacing(14)
            else:
                h.addWidget(w)
        if stretch:
            h.addStretch(1)
        return h

    def _build_step1(self):
        c = self.card1 = StepCard(1, "Add images and set conditions")
        self.stack = QStackedWidget()
        self.drop = DropZone()
        self.drop.clicked.connect(self.add_folder)
        self.stack.addWidget(self.drop)
        t = self.table = QTableWidget(0, 7)
        t.setHorizontalHeaderLabels(["Condition", "Image", "Bands", "Slices", "Pixel µm",
                                     "z step µm", "Check"])
        t.verticalHeader().hide()
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.ExtendedSelection)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        from PySide6.QtCore import QSize
        t.setIconSize(QSize(40, 40))
        t.setAlternatingRowColors(True)
        t.setShowGrid(False)
        t.setWordWrap(False)
        t.verticalHeader().setDefaultSectionSize(46)
        hh = t.horizontalHeader()
        for i, mode in enumerate([QHeaderView.ResizeToContents, QHeaderView.Interactive,
                                  QHeaderView.Interactive, QHeaderView.ResizeToContents,
                                  QHeaderView.ResizeToContents, QHeaderView.ResizeToContents,
                                  QHeaderView.Stretch]):
            hh.setSectionResizeMode(i, mode)
        t.setColumnWidth(1, 250)
        t.setColumnWidth(2, 200)
        t.setMinimumHeight(220)
        t.doubleClicked.connect(lambda _i: self.set_condition())
        self.stack.addWidget(t)
        c.body.addWidget(self.stack)
        b = []
        for txt, fn in (("Add folder…", self.add_folder), ("Add files…", self.add_files),
                        ("Remove", self.remove_files), ("Clear", self.clear_files)):
            btn = QPushButton(txt)
            btn.clicked.connect(fn)
            b.append(btn)
        self.cond_combo = QComboBox()
        self.cond_combo.addItems(["folder", "prefix", "none"])
        self.cond_combo.setCurrentText(self.settings.get("conditions", "folder"))
        self.cond_combo.setToolTip("folder: each image's condition is the name of its folder "
                                   "(e.g. WT_untreated)\nprefix: the part of the file name before "
                                   "the last - or _ (WT-3 → WT)\nnone: set conditions yourself "
                                   "with Set condition")
        self.cond_combo.currentTextChanged.connect(lambda _=None: (self._fill_table(), self._schedule_save()))
        setc = QPushButton("Set condition…")
        setc.clicked.connect(self.set_condition)
        c.body.addLayout(self._row(*b, None, "conditions from", self.cond_combo, setc))
        self.summary = QLabel()
        self.summary.setObjectName("muted")
        self.summary.setWordWrap(True)
        c.body.addWidget(self.summary)
        self.page.addWidget(c)

    def _build_step2(self, d):
        c = self.card2 = StepCard(2, "Reference spectra")
        self.preset_combo = QComboBox()
        self.preset_combo.setMinimumWidth(260)
        self.preset_combo.setToolTip("A named set of every setting (reference set, "
                                     "autofluorescence, puncta) for one kind of experiment. "
                                     "Choose one to set them all.")
        self.preset_combo.activated.connect(lambda _i: self._preset_chosen())
        sv = QPushButton("Save as preset…")
        sv.clicked.connect(self._preset_save)
        dl = QPushButton("Delete")
        dl.clicked.connect(self._preset_delete)
        ex = QPushButton("Export…")
        ex.clicked.connect(self.save_preset)
        im = QPushButton("Import…")
        im.clicked.connect(self.load_preset)
        c.body.addLayout(self._row("Experiment preset", self.preset_combo, sv, dl, None, ex, im))
        self._refresh_presets()

        self.ref_combo = QComboBox()
        self.ref_combo.setMinimumWidth(320)
        self.ref_combo.setToolTip("The GFP and autofluorescence spectra used to unmix every "
                                  "image. They must have been measured with the same laser, "
                                  "bands and detector settings as the images.")
        self.ref_combo.activated.connect(lambda _i: self._ref_chosen())
        fb = QPushButton("Folder…")
        fb.setToolTip("Where reference sets are kept (a folder in Documents or a shared lab "
                      "folder). The built-in MIG-14::GFP set is copied there.")
        fb.clicked.connect(lambda: self.choose_ref_folder(first_run=False))
        ab = QPushButton("Add reference set…")
        ab.setToolTip("Copy a reference set (.json) into the reference folder.")
        ab.clicked.connect(self.add_ref_set)
        bb = QPushButton("Build reference set…")
        bb.setToolTip("Measure a new reference set from lambda-scan images of the GFP strain "
                      "and of animals without GFP (e.g. N2), taken with the settings of the "
                      "images to be analysed.")
        bb.clicked.connect(self.build_ref_set)
        c.body.addLayout(self._row("Reference set", self.ref_combo, fb, ab, bb))
        self.ref_lbl = QLabel()
        self.ref_lbl.setObjectName("muted")
        self.ref_lbl.setWordWrap(True)
        c.body.addWidget(self.ref_lbl)
        self.comp_combo = QComboBox()
        self.comp_combo.setMinimumWidth(140)
        self.comp_combo.setToolTip("The unmixed component whose puncta are measured.")
        self.comp_combo.activated.connect(lambda _i: self._changed(""))
        self.af_combo = QComboBox()
        self.af_combo.addItems([l for _, l in AF_CHOICES])
        ak = [k for k, _ in AF_CHOICES]
        self.af_combo.setCurrentIndex(ak.index(d["af_source"]) if d["af_source"] in ak else 0)
        self.af_combo.setToolTip("reference set: the autofluorescence spectrum in the set.\n"
                                 "control images: measured today in animals without GFP "
                                 "(best when the gut's autofluorescence may differ from the "
                                 "reference's).\neach image: estimated from each image's "
                                 "own granules (check against controls).")
        self.af_combo.currentIndexChanged.connect(lambda _=None: self._changed(""))
        self.af_files = [f for f in d.get("af_control_files") or [] if os.path.exists(f)]
        cb = QPushButton("Control images…")
        cb.clicked.connect(self.choose_af_controls)
        self.af_lbl = QLabel()
        self.af_lbl.setObjectName("muted")
        c.body.addLayout(self._row("Measure", self.comp_combo, None,
                                   "autofluorescence spectrum from", self.af_combo, cb,
                                   self.af_lbl))
        self.ref_callout = Callout()
        c.body.addWidget(self.ref_callout)
        self.page.addWidget(c)

    def _build_step3(self, d):
        c = self.card3 = StepCard(3, "Analysis")
        self.z_combo = QComboBox()
        self.z_combo.addItems([l for _, l in Z_CHOICES])
        zk = [k for k, _ in Z_CHOICES]
        zp0 = Z_OLD.get(d["z_projection"], d["z_projection"])
        self.z_combo.setCurrentIndex(zk.index(zp0) if zp0 in zk else 0)
        self.z_combo.setToolTip("What is measured from each z-stack: a projection of all the "
                                "slices, or one slice. With one slice, the review window opens "
                                "on the sharpest slice and has a slider to choose another; the "
                                "slice used is recorded in the results. Single images are "
                                "measured as they are.")
        self.z_combo.currentIndexChanged.connect(lambda _=None: self._changed(""))
        self.gran_cb = QCheckBox("leave gut granules out of the outline (from the unmixed "
                                 "autofluorescence)")
        self.gran_cb.setChecked(bool(d.get("exclude_granules", False)))
        self.gran_cb.setToolTip("Bright autofluorescent granules, found in the unmixed "
                                "autofluorescence image, are cut out of the outlined area. "
                                "Off: the autofluorescence is unmixed away and the whole "
                                "outline is measured (as in IntestinalGFP 1.x).")
        self.gran_cb.toggled.connect(lambda _=None: self._changed(""))
        c.body.addLayout(self._row("Measure on", self.z_combo, None, self.gran_cb))
        self.blind_cb = QCheckBox("blind review: show the images in random order, without "
                                  "condition or file names")
        self.blind_cb.setChecked(bool(d.get("blind_review", False)))
        self.blind_cb.setToolTip("Guards against unconscious bias while outlining, setting "
                                 "thresholds and excluding images. The results are saved with "
                                 "the real names and conditions as usual. For full blinding, "
                                 "have someone else set up the run, since this window lists "
                                 "the files.")
        self.blind_cb.toggled.connect(lambda _=None: self._changed(""))
        c.body.addLayout(self._row(self.blind_cb))
        rec = QPushButton("Re-use outlines…")
        rec.clicked.connect(self.choose_recorded)
        self.rec_lbl = QLabel("from an earlier run's thresholds.csv")
        self.rec_lbl.setObjectName("muted")
        clf = QPushButton("Load classifier…")
        clf.clicked.connect(self.load_classifier)
        self.clf_lbl = QLabel("or train one while outlining")
        self.clf_lbl.setObjectName("muted")
        c.body.addLayout(self._row(rec, self.rec_lbl, None, clf, self.clf_lbl))
        self.p3_callout = Callout()
        c.body.addWidget(self.p3_callout)

        adv = QWidget()
        g = QGridLayout(adv)
        g.setContentsMargins(18, 0, 0, 0)
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(6)
        r = 0
        g.addWidget(QLabel("Unmixing"), r, 0)
        self.strict_cb = QCheckBox("refuse images taken with other settings than the reference")
        self.strict_cb.setChecked(bool(d.get("strict_settings_match", False)))
        self.strict_cb.toggled.connect(lambda _=None: self._changed(""))
        g.addLayout(self._row("spike removal (robust SD)", self._field("despike_z", d, 44),
                              "warn if the spectra are closer than",
                              self._field("angle_warn_deg", d, 44), "°", None, self.strict_cb), r, 1)
        r += 1
        g.addWidget(QLabel("Puncta"), r, 0)
        self.shape_cb = QCheckBox("shape factors")
        self.shape_cb.setChecked(bool(d["shape_factors"]))
        self.shape_cb.toggled.connect(lambda _=None: self._changed(""))
        g.addLayout(self._row("threshold k·SD", self._field("puncta_k_sigma", d, 44),
                              "min area µm²", self._field("puncta_min_area_um2", d, 56),
                              "background radius µm", self._field("background_radius_um", d, 44),
                              None, self.shape_cb), r, 1)
        r += 1
        g.addWidget(QLabel("Granules"), r, 0)
        g.addLayout(self._row("threshold k·SD", self._field("granule_k_sigma", d, 44),
                              "widened by µm", self._field("granule_dilate_um", d, 44),
                              "min area µm²", self._field("granule_min_area_um2", d, 44)), r, 1)
        r += 1
        g.addWidget(QLabel("Outline"), r, 0)
        g.addLayout(self._row("Auto outline (review window) leaves out parts thinner than",
                              self._field("auto_outline_width_um", d, 44), "µm"), r, 1)
        self.adv = Collapsible("Advanced settings", adv, opened=False)
        c.body.addWidget(self.adv)
        self.page.addWidget(c)

    def _build_step4(self):
        c = self.card4 = StepCard(4, "Run")
        self.out_edit = QLineEdit(self.settings.get("outdir", ""))
        self.out_edit.setPlaceholderText("choose a folder")
        self.out_edit.textChanged.connect(lambda _=None: self._changed(""))
        ch = QPushButton("Choose…")
        ch.clicked.connect(self.choose_out)
        h = QHBoxLayout()
        h.addWidget(QLabel("Results go in"))
        h.addWidget(self.out_edit, 1)
        h.addWidget(ch)
        c.body.addLayout(h)
        self.newdir_cb = QCheckBox(f"a new dated folder for each run, e.g. "
                                   f"intestinalgfp_results_{datetime.date.today().isoformat()} (recommended)")
        self.newdir_cb.setChecked(bool(self.settings.get("new_folder", True)))
        self.newdir_cb.toggled.connect(lambda _=None: self._changed(""))
        c.body.addWidget(self.newdir_cb)
        self.run_btn = QPushButton("Run analysis")
        self.run_btn.setObjectName("primary")
        self.run_btn.setDefault(True)
        self.run_btn.clicked.connect(self.run)
        self.ready_lbl = QLabel()
        self.ready_lbl.setWordWrap(True)
        rr = QHBoxLayout()
        rr.addWidget(self.run_btn)
        rr.addSpacing(12)
        rr.addWidget(self.ready_lbl, 1)
        c.body.addLayout(rr)
        self.prog = QProgressBar()
        self.prog.setTextVisible(False)
        self.prog.setFixedHeight(8)
        self.prog.hide()
        c.body.addWidget(self.prog)
        sr = QHBoxLayout()
        self.status_lbl = QLabel()
        self.status_lbl.setObjectName("muted")
        self.status_lbl.setWordWrap(True)
        self.details_btn = QToolButton()
        self.details_btn.setStyleSheet("QToolButton { border: none; }")
        self.details_btn.setText("Show details ▸")
        self.details_btn.clicked.connect(lambda: self._show_details(not self.log.isVisible()))
        sr.addWidget(self.status_lbl, 1)
        sr.addWidget(self.details_btn)
        c.body.addLayout(sr)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(160)
        self.log.hide()
        c.body.addWidget(self.log)
        self.page.addWidget(c)

    def _build_step5(self):
        c = self.card5 = StepCard(5, "Results")
        self.report_btn = QPushButton("Open report")
        self.report_btn.clicked.connect(self.open_report)
        st = QPushButton("Open in Stats")
        st.clicked.connect(self.open_stats)
        fp = QPushButton("Make figure panels…")
        fp.clicked.connect(self.figure_panels)
        fo = QPushButton("Show results folder")
        fo.clicked.connect(lambda: self.last_out and self._open_folder(self.last_out))
        self.results_lbl = QLabel()
        self.results_lbl.setObjectName("muted")
        c.body.addLayout(self._row(self.report_btn, st, fp, fo, None, self.results_lbl))
        self.page.addWidget(c)

    def _menus(self):
        mb = self.menuBar()
        fm = mb.addMenu("File")
        for txt, fn, key in (("Add folder…", self.add_folder, "Ctrl+Shift+O"),
                             ("Add files…", self.add_files, "Ctrl+O")):
            a = QAction(txt, self)
            a.setShortcut(QKeySequence(key))
            a.triggered.connect(fn)
            fm.addAction(a)
        fm.addSeparator()
        for txt, fn in (("Export settings to a file…", self.save_preset),
                        ("Import settings from a file…", self.load_preset)):
            a = QAction(txt, self)
            a.triggered.connect(fn)
            fm.addAction(a)
        hm = mb.addMenu("Help")
        a = QAction("Check for updates now", self)
        a.triggered.connect(lambda: self._check_updates(quiet=False))
        hm.addAction(a)
        self.upd_action = QAction("Check for updates at start", self)
        self.upd_action.setCheckable(True)
        self.upd_action.setChecked(self.settings.get("update_check", True))
        self.upd_action.toggled.connect(lambda on: (self.settings.update(update_check=bool(on)),
                                                    self.ctx.save_settings(self.settings)))
        hm.addAction(self.upd_action)
        hm.addSeparator()
        a = QAction("Instructions (README on GitHub)", self)
        a.triggered.connect(lambda: self._open_url(
            "https://github.com/BarthGrant/IntestinalGFP-app#readme"))
        hm.addAction(a)

    # =================================================================== #
    # values

    def _text(self, key) -> str:
        return self.fields[key].text().strip()

    def _z_key(self):
        return Z_CHOICES[max(self.z_combo.currentIndex(), 0)][0]

    def _af_key(self):
        return AF_CHOICES[max(self.af_combo.currentIndex(), 0)][0]

    def _ref_path(self) -> str:
        i = self.ref_combo.currentIndex()
        return self._ref_paths[i] if 0 <= i < len(self._ref_paths) else ""

    def _refset(self):
        p = self._ref_path()
        return next((s for s in self._ref_sets if s.path == p), None)

    def params(self) -> Params:
        d = Params().to_dict()
        for k, e in self.fields.items():
            t = type(d[k])
            txt = e.text().strip()
            try:
                d[k] = t(float(txt)) if t is int else t(txt)
            except ValueError:
                raise ValueError(f"'{txt}' is not a valid value for {k}")
        rs = self._refset()
        comp = self.comp_combo.currentText().strip()
        d.update(reference_set=self._ref_path(),
                 analysed_component="" if (rs is None or comp == rs.signal_name) else comp,
                 af_source=self._af_key(), af_control_files=list(self.af_files),
                 strict_settings_match=self.strict_cb.isChecked(),
                 exclude_granules=self.gran_cb.isChecked(),
                 z_projection=self._z_key(), shape_factors=self.shape_cb.isChecked(),
                 blind_review=self.blind_cb.isChecked(),
                 thresholds_file=self.recorded_path, classifier_file=self.classifier_path)
        return Params(**d)

    def _apply(self, d: dict):
        self._loading = True
        try:
            for k, e in self.fields.items():
                if k in d:
                    v = d[k]
                    e.setText(f"{v:g}" if isinstance(v, float) else str(v))
            if d.get("reference_set"):
                self._select_ref(d["reference_set"])
            ak = [k for k, _ in AF_CHOICES]
            if d.get("af_source") in ak:
                self.af_combo.setCurrentIndex(ak.index(d["af_source"]))
            if "af_control_files" in d:
                self.af_files = [f for f in d["af_control_files"] or [] if os.path.exists(f)]
            if "strict_settings_match" in d:
                self.strict_cb.setChecked(bool(d["strict_settings_match"]))
            if "exclude_granules" in d:
                self.gran_cb.setChecked(bool(d["exclude_granules"]))
            zk = [k for k, _ in Z_CHOICES]
            zp = Z_OLD.get(d.get("z_projection"), d.get("z_projection"))
            if zp in zk:
                self.z_combo.setCurrentIndex(zk.index(zp))
            if "shape_factors" in d:
                self.shape_cb.setChecked(bool(d["shape_factors"]))
            if "blind_review" in d:
                self.blind_cb.setChecked(bool(d["blind_review"]))
        finally:
            self._loading = False
        self._fill_components(d.get("analysed_component", ""))
        self._fill_table()
        self._validate()
        self._schedule_save()

    # =================================================================== #
    # reference sets

    def _ref_folder_saved(self):
        from ..references import is_inside_program
        f = self.settings.get("ref_folder")
        if not f:                       # IntestinalGFP 1.x's choice, if there was one
            try:
                with open(os.path.join(os.path.expanduser("~"), ".intestinal_gfp_settings.json")) as fh:
                    f = json.load(fh).get("ref_folder")
            except Exception:
                f = None
        if f and os.path.isdir(f) and not is_inside_program(f):
            return f
        return None

    def _load_ref_sets(self, keep: str = ""):
        from ..references import bundled_folder, list_sets
        folder = self.ref_folder or bundled_folder()
        try:
            sets = list_sets(folder)
        except Exception as exc:
            sets = []
            self.say(f"could not read the reference sets in {folder}: {exc}")
        self._ref_sets = sets
        self._ref_paths = [s.path for s in sets]
        self._loading_refs = True
        try:
            self.ref_combo.clear()
            for s in sets:
                self.ref_combo.addItem(s.label() if hasattr(s, "label") else s.name)
            if keep:
                self._select_ref(keep)
        finally:
            self._loading_refs = False
        self._fill_components(self.settings.get("params", {}).get("analysed_component", ""))

    def _select_ref(self, path: str):
        base = os.path.basename(path or "")
        for i, p in enumerate(self._ref_paths):
            if os.path.abspath(p) == os.path.abspath(path) or os.path.basename(p) == base:
                self.ref_combo.setCurrentIndex(i)
                return True
        return False

    def _fill_components(self, want: str = ""):
        rs = self._refset()
        cur = want or self.comp_combo.currentText()
        self.comp_combo.clear()
        if rs is None:
            return
        names = list(rs.component_names)
        sig = [n for n in names[1:]] or names
        self.comp_combo.addItems(sig)
        self.comp_combo.setCurrentText(cur if cur in sig else rs.signal_name)

    def _ref_chosen(self):
        self._fill_components()
        self._fill_table()
        self._changed("")

    def choose_ref_folder(self, first_run: bool = False) -> bool:
        from ..references import is_inside_program, seed_folder
        if first_run:
            QMessageBox.information(
                self, self.TITLE, "Choose a folder to keep reference sets in.\n\nThe built-in "
                "MIG-14::GFP set will be copied there, and sets you add are kept there. A "
                "folder in Documents or a shared lab folder works well. You can change it "
                "later with 'Folder…' in step 2.")
        start = self.ref_folder or os.path.expanduser("~/Documents")
        dirn = QFileDialog.getExistingDirectory(self, "Folder for reference sets",
                                                start if os.path.isdir(start) else os.path.expanduser("~"))
        if not dirn:
            if first_run:
                self.say("No reference folder chosen: the built-in reference sets are used "
                         "(read-only); choose a folder with 'Folder…' in step 2.")
            return False
        if is_inside_program(dirn):
            QMessageBox.critical(self, self.TITLE, "That folder is inside the program itself. "
                                 "Choose a folder elsewhere, e.g. in Documents.")
            return False
        try:
            copied = seed_folder(dirn)
        except Exception as exc:
            QMessageBox.critical(self, self.TITLE, f"Could not use {dirn}: {exc}")
            return False
        keep = self._ref_path()
        self.ref_folder = dirn
        self.settings["ref_folder"] = dirn
        self.ctx.save_settings(self.settings)
        self._load_ref_sets(keep)
        self.say(f"reference folder: {dirn}" + (f" (copied the built-in set(s): "
                                                 f"{', '.join(copied)})" if copied else ""))
        self._ref_chosen()
        return True

    def add_ref_set(self):
        import shutil
        from ..references import ReferenceSet
        if not self.ref_folder and not self.choose_ref_folder(first_run=True):
            return
        p, _ = QFileDialog.getOpenFileName(self, "Reference set", "", "Reference set (*.json)")
        if not p:
            return
        try:
            ReferenceSet.load(p)
        except Exception as exc:
            QMessageBox.critical(self, self.TITLE, f"Not a usable reference set: {exc}")
            return
        dst = os.path.join(self.ref_folder, os.path.basename(p))
        if os.path.exists(dst) and os.path.abspath(dst) != os.path.abspath(p):
            if QMessageBox.question(self, self.TITLE, f"{os.path.basename(p)} is already in the "
                                    f"reference folder. Replace it?") != QMessageBox.Yes:
                return
        if os.path.abspath(dst) != os.path.abspath(p):
            shutil.copy2(p, dst)
        self._load_ref_sets(dst)
        self._ref_chosen()

    def build_ref_set(self):
        from .refbuilder import RefBuilderDialog
        if not self.ref_folder and not self.choose_ref_folder(first_run=True):
            return None

        def saved(path):
            self._load_ref_sets(path)
            self._ref_chosen()
            self.say(f"reference set saved: {path}")

        dlg = RefBuilderDialog(self, self.ref_folder, on_saved=saved)
        self._ref_builder = dlg
        dlg.setWindowModality(Qt.ApplicationModal)
        dlg.show()
        return dlg

    def choose_af_controls(self):
        fs, _ = QFileDialog.getOpenFileNames(self, "Control images without GFP (same settings "
                                             "as the samples)", "", "Spectral images (*.czi)")
        if fs:
            self.af_files = list(fs)
            self.af_combo.setCurrentIndex([k for k, _ in AF_CHOICES].index("controls"))
            self._changed("")

    def _ref_text(self) -> "tuple[str, list]":
        rs = self._refset()
        if rs is None:
            return "", []
        age = rs.age_days()
        txt = (f"{', '.join(rs.component_names)} · {len(rs.bands)} bands · spectral angle "
               f"{rs.angle_deg:.1f}° · measured {getattr(rs, 'date_measured', '') or '?'}"
               + (f" ({age} days ago)" if age is not None else ""))
        if getattr(rs, "notes", ""):
            txt += f" · {rs.notes[:160]}"
        try:
            ang = float(self._text("angle_warn_deg") or 38)
        except ValueError:
            ang = 38.0
        return txt, rs.check_quality(ang, Params().stale_days)

    # =================================================================== #
    # reacting to changes

    def _changed(self, key: str):
        if self._loading or getattr(self, "_loading_refs", False):
            return
        self._validate()
        self._schedule_save()

    def _schedule_save(self):
        if not self._loading:
            self._save_timer.start(600)

    def _save_now(self):
        try:
            p = self.params().to_dict()
        except ValueError:
            p = None
        if p is not None:
            self.settings["params"] = p
        self.settings.update(outdir=self.out_edit.text().strip(),
                             conditions=self.cond_combo.currentText(),
                             new_folder=self.newdir_cb.isChecked(),
                             qt_geometry=bytes(self.saveGeometry().toBase64()).decode())
        self.ctx.save_settings(self.settings)

    def closeEvent(self, e):
        if self._running and QMessageBox.question(
                self, self.TITLE, "A run is in progress. Quit anyway? Finished images are "
                "saved; the rest are not analysed.") != QMessageBox.Yes:
            e.ignore()
            return
        self._save_now()
        e.accept()

    # =================================================================== #
    # checks and step status

    def _validate(self):
        if self._loading or not hasattr(self, "ready_lbl"):
            return
        bad_fields = []
        for k, e in self.fields.items():
            ok = _num_ok(e.text())
            e.setStyleSheet("" if ok else f"QLineEdit {{ color: {tone('bad')}; }}")
            if not ok:
                bad_fields.append(k)
        # step 1
        n = len(self.units)
        conds = {c for c in self._conditions().values()}
        if not n and not self.unit_errors:
            self.card1.set_status("idle", "add images")
        elif self._n_bad:
            self.card1.set_status("bad", f"{self._n_bad} with problems")
        else:
            self.card1.set_status("ok", f"{n} image{'s' if n != 1 else ''} · "
                                        f"{len(conds)} condition{'s' if len(conds) != 1 else ''}")
        # step 2
        rs = self._refset()
        txt, warns = self._ref_text()
        self.ref_lbl.setText(txt or ("No reference sets in "
                                     f"{self.ref_folder or 'the built-in folder'}: add one "
                                     "with 'Add reference set…' or 'Build reference set…'."))
        af = self._af_key()
        self.af_lbl.setText(f"{len(self.af_files)} control image(s)" if af == "controls" and self.af_files
                            else "")
        p2 = []
        if rs is None:
            p2.append("Choose a reference set: the GFP and autofluorescence spectra are "
                      "needed to unmix the images.")
        if af == "controls" and not self.af_files:
            p2.append("Autofluorescence from control images was chosen: choose the control "
                      "images (animals without GFP, same settings).")
        if p2:
            self.ref_callout.show_message("bad", "  ".join(p2))
            self.card2.set_status("bad", "needs attention")
        elif warns:
            self.ref_callout.show_message("warn", "Note: " + " ".join(warns))
            self.card2.set_status("warn", f"{rs.name}")
        else:
            self.ref_callout.hide()
            self.card2.set_status("ok", f"{rs.name} · {self.comp_combo.currentText()}")
        # step 3
        if bad_fields:
            self.p3_callout.show_message("bad", "Not a number: " + ", ".join(bad_fields)
                                         + " (Advanced settings).")
            self.adv.set_open(True)
            self.card3.set_status("bad", "needs attention")
        else:
            self.p3_callout.hide()
            self.card3.set_status("ok", dict(Z_CHOICES)[self._z_key()]
                                  + (" · granules left out" if self.gran_cb.isChecked() else ""))
        # step 4
        hard = []
        if not n or (self._n_bad and self._n_bad >= n):
            hard.append("1")
        if self.card2.chip.kind == "bad":
            hard.append("2")
        if self.card3.chip.kind == "bad":
            hard.append("3")
        if not self.out_edit.text().strip():
            hard.append("4")
        hard = sorted(set(hard))
        if self._running:
            self.run_btn.setEnabled(False)
        elif hard:
            self.run_btn.setEnabled(False)
            what = {"1": "add images (step 1)", "2": "fix step 2 (reference spectra)",
                    "3": "fix step 3 (analysis)", "4": "choose where results go"}
            self.ready_lbl.setText("To run: " + "; ".join(what[h] for h in hard) + ".")
            self.ready_lbl.setStyleSheet(f"color: {tone('bad')};")
            self.card4.set_status("idle", "not ready")
        else:
            self.run_btn.setEnabled(True)
            extra = (f"; {self._n_bad} image(s) with problems will be skipped" if self._n_bad else "")
            self.ready_lbl.setText(f"Ready to analyse {n - self._n_bad} image(s){extra}.")
            self.ready_lbl.setStyleSheet(f"color: {tone('ok')};")
            self.card4.set_status("ok", "ready")
        # step 5
        self.report_btn.setEnabled(bool(self.last_report))
        if self.last_out:
            self.card5.set_status("ok", os.path.basename(self.last_out.rstrip(os.sep)))
            self.results_lbl.setText(f"last results: {self.last_out}")
        else:
            self.card5.set_status("idle", "no results yet")
            self.results_lbl.setText("")

    def _estimate(self) -> str:
        return ""

    # =================================================================== #
    # the stack table

    def _refresh_units(self):
        from ..units import collect_inputs, find_units
        self.unit_errors = []
        try:
            self.units = (find_units(collect_inputs(self.files), self.search_dirs,
                                     errors=self.unit_errors) if self.files else [])
        except Exception as exc:
            self.units = []
            self.say(f"could not read the chosen files: {exc}")
        self._fill_table()
        msg = f"{len(self.units)} image(s) in {len(self.files)} chosen file(s)/folder(s)"
        if self.unit_errors:
            msg += f"; {len(self.unit_errors)} file(s) could not be used"
        self.say(msg)

    def _conditions(self) -> dict:
        from ..batch import group_by_folder, group_by_prefix
        mode = self.cond_combo.currentText()
        srcs = [u.source for u in self.units]
        base = (group_by_folder(srcs) if mode == "folder" else
                group_by_prefix(srcs) if mode == "prefix" else {})
        return {u.label: self.cond_override.get(u.label, base.get(u.source, ""))
                for u in self.units}

    def _unit_check(self, u, px_fb, dz_fb, decon, sig):
        """Problems and notes for one image: can the chosen reference set unmix it?"""
        problems, notes = [], []
        st = u.stack
        notes += list(st.notes)
        if not st.pixel_size_um:
            problems.append("pixel size not in the file")
        rs = self._refset()
        if rs is not None and st.acq is not None:
            try:
                chk = rs.check_image(st.acq, strict=self.strict_cb.isChecked())
                if chk["refuse"]:
                    problems.append(chk["reason"])
                else:
                    if chk["differences"]:
                        notes.append("settings differ from the reference: "
                                     + ", ".join(chk["differences"]))
                    try:
                        plan = rs.plan(st.acq)
                        if plan["mode"] != "exact":
                            notes.append(f"bands differ from the reference: spectra "
                                         f"{plan['mode']} ({len(plan['band_idx'])} bands)")
                    except Exception as exc:
                        problems.append(str(exc).split(". ")[0])
            except Exception as exc:
                problems.append(f"cannot check against the reference set: {exc}")
        return st, problems, notes

    def _fill_table(self):
        if not hasattr(self, "table"):
            return
        from ..colours import colour_map

        def num(k):
            try:
                return float(self._text(k) or 0)
            except ValueError:
                return 0.0
        px_fb, dz_fb = 0.0, 0.0
        decon, sig = False, ""
        conds = self._conditions()
        cmap = colour_map(conds.get(u.label, "") for u in self.units)
        rows = []
        for path, exc in self.unit_errors:
            rows.append((0, dict(cond="", image=os.path.basename(path), chans="", nz="", px="",
                                 dz="", status=("stacks not found: " if path.lower().endswith(".nd")
                                                else "cannot read: ") + str(exc),
                                 kind="bad"), ("error", path)))
        for u in self.units:
            st, problems, notes = self._unit_check(u, px_fb, dz_fb, decon, sig)
            px = (f"{st.pixel_size_um:.4g}" if st is not None and st.pixel_size_um else
                  (f"{px_fb:g}*" if px_fb else "?"))
            dz = (f"{st.z_step_um:.3g}" if st is not None and st.z_step_um else
                  ("-" if st is not None and st.n_z == 1 else (f"{dz_fb:g}*" if dz_fb else "?")))
            kind = "bad" if problems else ("warn" if notes else "ok")
            status = "; ".join(problems) if problems else ("ok" + ("  ·  " + "; ".join(notes) if notes else ""))
            rows.append((0 if problems else 1,
                         dict(cond=conds.get(u.label, ""), image=u.label, chans=", ".join(u.channels),
                              nz=str(st.n_z if st is not None else ""), px=px, dz=dz,
                              status=status, kind=kind, stack=st), ("unit", u)))
        rows.sort(key=lambda t: t[0])
        t = self.table
        t.setRowCount(len(rows))
        self._rows = []
        n_bad = 0
        for i, (_, r, ref) in enumerate(rows):
            self._rows.append(ref)
            cells = [r["cond"] or "-", r["image"], r["chans"], r["nz"], r["px"], r["dz"]]
            for j, v in enumerate(cells):
                it = QTableWidgetItem(v)
                if j in (3, 4, 5):
                    it.setTextAlignment(Qt.AlignCenter)
                t.setItem(i, j, it)
            if r["cond"]:
                t.item(i, 0).setIcon(colour_dot(cmap.get(r["cond"], "#9aa0a6"), 7))
            mark = {"bad": "!  ", "warn": "•  ", "ok": "✓  "}[r["kind"]]
            sit = QTableWidgetItem(mark + r["status"])
            from PySide6.QtGui import QColor
            sit.setForeground(QColor(tone({"ok": "ok", "warn": "warn", "bad": "bad"}[r["kind"]])))
            sit.setToolTip(r["status"])
            t.setItem(i, 6, sit)
            if r.get("stack") is not None:
                key = self._thumb_key(r["stack"])
                t.item(i, 1).setData(Qt.UserRole, key)
                if key in self.thumbs.cache:
                    t.item(i, 1).setIcon(thumb_icon(self.thumbs.cache[key]))
                else:
                    self.thumbs.request(key, r["stack"])
            n_bad += r["kind"] == "bad"
        self._n_bad = n_bad
        self.stack.setCurrentIndex(1 if rows else 0)
        groups = {}
        for c in conds.values():
            groups[c or "(none)"] = groups.get(c or "(none)", 0) + 1
        txt = ""
        if rows:
            txt = f"{len(self.units)} image(s)"
            if groups:
                txt += "  ·  " + ", ".join(f"{c} ({k})" for c, k in groups.items())
            if n_bad:
                txt += f"  ·  {n_bad} with problems, listed first - they would be skipped"
            if any(r["px"].endswith("*") or r["dz"].endswith("*") for _, r, _ in rows):
                txt += "  ·  * = from step 2's pixel / z step"
            txt += "  ·  double-click a row to set its condition"
        self.summary.setText(txt)
        self._validate()

    @staticmethod
    def _thumb_key(st) -> str:
        return f"{st.path}|{getattr(st, 'member', '')}|{st.channel}"

    def _thumb_ready(self, key, img):
        for i in range(self.table.rowCount()):
            it = self.table.item(i, 1)
            if it is not None and it.data(Qt.UserRole) == key:
                it.setIcon(thumb_icon(img))

    def _selected_units(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self._rows[r][1] for r in rows if r < len(self._rows) and self._rows[r][0] == "unit"]

    def set_condition(self):
        sel = self._selected_units()
        if not sel:
            self.say("select one or more images in the table first, then Set condition "
                     "(or double-click a row)")
            return
        cur = self._conditions().get(sel[0].label, "")
        name, ok = QInputDialog.getText(self, "Condition", f"Condition (genotype, treatment) "
                                        f"for the {len(sel)} selected image(s):", text=cur)
        if not ok:
            return
        for u in sel:
            self.cond_override[u.label] = name.strip()
        self._fill_table()

    def find_missing(self):
        d = QFileDialog.getExistingDirectory(self, "Folder that holds the missing stack files")
        if not d:
            return
        before = len(self.unit_errors)
        if d not in self.search_dirs:
            self.search_dirs.append(d)
        self._refresh_units()
        self.say(f"looked in {d}: {before - len(self.unit_errors)} of {before} file(s) now found")

    def _add_paths(self, paths):
        new = [p for p in paths if (os.path.isdir(p) or p.lower().endswith(STACK_EXTS))
               and p not in self.files]
        if new:
            self.files += new
            self._refresh_units()
        elif paths:
            self.say("nothing to add: use folders or spectral .czi files")

    def add_files(self):
        fs, _ = QFileDialog.getOpenFileNames(self, "Spectral images", self.settings.get("last_in", ""),
                                             "Spectral images (*.czi);;All files (*)")
        if fs:
            self.settings["last_in"] = os.path.dirname(fs[0])
            self._add_paths(fs)

    def add_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Folder of images (one per condition, "
                                             "or a folder holding them)",
                                             self.settings.get("last_in", ""))
        if d:
            self.settings["last_in"] = os.path.dirname(d)
            self._add_paths([d])

    def remove_files(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        sel = [self._rows[r] for r in rows if r < len(self._rows)]
        drop, drop_paths = set(), set()
        for kind, x in sel:
            if kind == "unit":
                drop.add(x.source)
                drop_paths |= {os.path.abspath(s.path) for s in x.channels.values()}
            else:
                drop.add(x)
        self.files = [f for f in self.files if f not in drop and os.path.abspath(f) not in drop_paths]
        if any(os.path.isdir(f) for f in self.files) and sel:
            self.say("images inside an added folder come back with the folder; remove the "
                     "folder, or leave them out in Stats")
        self._refresh_units()

    def clear_files(self):
        self.files, self.cond_override, self.search_dirs = [], {}, []
        self._refresh_units()

    def choose_out(self):
        d = QFileDialog.getExistingDirectory(self, "Where results go", self.out_edit.text())
        if d:
            self.out_edit.setText(d)

    # drag and drop anywhere on the window
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self.drop.set_hover(True)

    def dragLeaveEvent(self, e):
        self.drop.set_hover(False)

    def dropEvent(self, e):
        self.drop.set_hover(False)
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        self._add_paths(paths)

    # =================================================================== #
    # PSF, re-use, presets

    def choose_recorded(self):
        p, _ = QFileDialog.getOpenFileName(self, "thresholds.csv of an earlier run", "",
                                           "thresholds.csv (*.csv)")
        if p:
            self.recorded_path = p
            self.rec_lbl.setText(f"outlines re-used from {p} (others are drawn)")

    def load_classifier(self):
        p, _ = QFileDialog.getOpenFileName(self, "Saved classifier", "", "classifier (*.joblib)")
        if not p:
            return
        try:
            from ..classifier import PunctaClassifier
            self.classifier = PunctaClassifier.load(p)
        except Exception as exc:
            QMessageBox.critical(self, self.TITLE, str(exc))
            return
        self.classifier_path = p
        self._clf_session["clf"] = self.classifier
        self.clf_lbl.setText(os.path.basename(p))

    def _presets(self) -> dict:
        return dict(self.settings.get("presets", {}))

    def _refresh_presets(self):
        names = sorted(self._presets(), key=str.lower)
        cur = self.preset_combo.currentText()
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        if names:
            self.preset_combo.addItem("")
            self.preset_combo.addItems(names)
            self.preset_combo.setCurrentText(cur if cur in names else "")
        else:
            self.preset_combo.addItem("(none saved yet)")
        self.preset_combo.blockSignals(False)

    def _preset_chosen(self):
        name = self.preset_combo.currentText()
        d = self._presets().get(name)
        if d:
            self._apply(d)
            self.say(f"preset '{name}' applied")

    def _preset_save(self):
        try:
            p = self.params().to_dict()
        except ValueError as exc:
            QMessageBox.critical(self, self.TITLE, str(exc))
            return
        cur = self.preset_combo.currentText()
        name, ok = QInputDialog.getText(self, "Save preset", "Name for these settings (e.g. "
                                        "'RAB-7 intestine', 'FIRE-pHLy ALM'):",
                                        text=cur if cur in self._presets() else "")
        if not ok or not name.strip():
            return
        name = name.strip()
        for k in ("thresholds_file", "classifier_file"):
            p.pop(k, None)
        pr = self._presets()
        if name in pr and QMessageBox.question(self, self.TITLE, f"Replace the preset "
                                               f"'{name}'?") != QMessageBox.Yes:
            return
        pr[name] = p
        self.settings["presets"] = pr
        self.ctx.save_settings(self.settings)
        self._refresh_presets()
        self.preset_combo.setCurrentText(name)
        self.say(f"preset '{name}' saved (File > Export settings shares it with others)")

    def _preset_delete(self):
        name = self.preset_combo.currentText()
        pr = self._presets()
        if name in pr and QMessageBox.question(self, self.TITLE, f"Delete the preset "
                                               f"'{name}'?") == QMessageBox.Yes:
            del pr[name]
            self.settings["presets"] = pr
            self.ctx.save_settings(self.settings)
            self._refresh_presets()

    def save_preset(self):
        from ..presets import save_preset
        try:
            params = self.params()
        except ValueError as exc:
            QMessageBox.critical(self, self.TITLE, str(exc))
            return
        p, _ = QFileDialog.getSaveFileName(self, "Export settings", "intestinalgfp_settings.json",
                                           "settings (*.json)")
        if p:
            save_preset(p, params)
            self.say(f"settings saved to {p}")

    def load_preset(self):
        from ..presets import load_preset
        p, _ = QFileDialog.getOpenFileName(self, "Import settings", "", "settings (*.json)")
        if not p:
            return
        try:
            d, _ = load_preset(p)
        except Exception as exc:
            QMessageBox.critical(self, self.TITLE, str(exc))
            return
        self._apply(d)
        self.say(f"settings loaded from {p}")

    # =================================================================== #
    # status, log, notifications

    def say(self, msg: str):
        def put():
            self.log.appendPlainText(msg)
        if threading.current_thread() is threading.main_thread():
            put()
        else:
            self.bridge.call(put)

    def _status(self, text: str, kind: str = "muted"):
        def put():
            self.status_lbl.setText(text)
            self.status_lbl.setStyleSheet(f"color: {tone(kind)};")
        if threading.current_thread() is threading.main_thread():
            put()
        else:
            self.bridge.call(put)

    def _show_details(self, on: bool):
        self.log.setVisible(on)
        self.details_btn.setText("Hide details ▾" if on else "Show details ▸")
        if on:
            self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def _notify(self, title, msg):
        import subprocess
        try:
            if sys.platform == "darwin":
                t = msg.replace('"', "'")
                subprocess.Popen(["osascript", "-e", f'display notification "{t}" with title '
                                  f'"{self.ctx.APP_NAME}" subtitle "{title}" sound name "Glass"'])
            elif sys.platform.startswith("win"):
                import winsound
                winsound.MessageBeep(winsound.MB_ICONASTERISK)
        except Exception:
            pass

        def front():
            QApplication.alert(self)
            self.showNormal()
            self.raise_()
            self.activateWindow()
        self.bridge.call(front)

    def _open_url(self, url):
        import webbrowser
        webbrowser.open(url)

    def _open_folder(self, path):
        import subprocess
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", path])
            elif sys.platform.startswith("win"):
                os.startfile(path)
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception:
            pass

    # =================================================================== #
    # updates

    def _check_updates(self, quiet: bool):
        import time
        if quiet:
            if not self.settings.get("update_check", True):
                return
            last = float(self.settings.get("update_checked_at", 0) or 0)
            if time.time() - last < 20 * 3600:
                cached = self.settings.get("update_latest")
                if cached:
                    self._offer_update(cached, quiet=True)
                return

        def work():
            from ..update import latest_release
            try:
                info = latest_release()
            except Exception as exc:
                if not quiet:
                    self.bridge.call(lambda m=str(exc): QMessageBox.information(
                        self, self.TITLE, f"Could not check for updates ({m}). The latest "
                        f"version is always at github.com/BarthGrant/IntestinalGFP-app/releases"))
                return
            self.settings.update(update_checked_at=time.time(), update_latest=info)
            self.ctx.save_settings(self.settings)
            self.bridge.call(lambda: self._offer_update(info, quiet))
        threading.Thread(target=work, daemon=True).start()

    def _offer_update(self, info: dict, quiet: bool):
        from .. import __version__
        from ..update import newer_than
        v = info.get("version", "")
        if not newer_than(__version__, v):
            if not quiet:
                QMessageBox.information(self, self.TITLE, f"You have the latest version ({__version__}).")
            return
        if quiet and self.settings.get("update_skip") == v:
            return
        lay = self.banner.layout()
        if lay is None:
            lay = QHBoxLayout(self.banner)
            lay.setContentsMargins(16, 8, 16, 8)
        while lay.count():
            w = lay.takeAt(0).widget()
            if w:
                w.deleteLater()
        lab = QLabel(f"<b>Version {v} is available</b> (you have {__version__}).")
        lay.addWidget(lab)
        dl = QPushButton("Download")
        dl.setToolTip("Quit this app, then open the new one (on a Mac: unzip it; the first "
                      "time, right-click > Open).")
        dl.clicked.connect(lambda: self._open_url(info.get("download") or info.get("url")))
        wn = QPushButton("What's new")
        wn.clicked.connect(lambda: self._open_url(info.get("url")))
        later = QPushButton("Later")
        later.clicked.connect(self.banner.hide)
        skip = QPushButton("Skip this version")
        skip.clicked.connect(lambda: (self.settings.update(update_skip=v),
                                      self.ctx.save_settings(self.settings), self.banner.hide()))
        lay.addWidget(dl)
        lay.addWidget(wn)
        lay.addStretch(1)
        lay.addWidget(later)
        lay.addWidget(skip)
        self.banner.show()

    # =================================================================== #
    # running

    def _confirm_run(self, params) -> bool:
        from collections import Counter
        conds = Counter(c or "(none)" for c in self._conditions().values())
        pxs = sorted({f"{st.pixel_size_um:.4g}" for u in self.units for st in u.channels.values()
                      if st.pixel_size_um})
        zs = sorted({f"{st.z_step_um:.3g}" for u in self.units for st in u.channels.values()
                     if st.z_step_um and st.n_z > 1})
        lines = [("Images", f"{len(self.units) - self._n_bad} to analyse"
                  + (f" ({self._n_bad} with problems skipped)" if self._n_bad else "")),
                 ("Conditions", ", ".join(f"{c} ({k})" for c, k in conds.items())),
                 ("Reference set", (self._refset().name if self._refset() else "?")
                  + f" · measuring {self.comp_combo.currentText()}"),
                 ("Autofluorescence", dict(AF_CHOICES)[params.af_source]
                  + (f" ({len(params.af_control_files)} image(s))" if params.af_source == "controls" else "")),
                 ("Pixel / z step", f"{', '.join(pxs) or '?'} µm / {', '.join(zs) or '-'} µm"),
                 ("Measure on", dict(Z_CHOICES)[params.z_projection]),
                 ("Outlines", "drawn by hand on each image"
                  + ("; gut granules left out" if params.exclude_granules else ""))]
        if params.blind_review:
            lines.append(("Review", "blind: random order, condition and file names hidden"))
        if len(pxs) > 1 or len(zs) > 1:
            lines.append(("Note", "the images differ in pixel size or z step: compare intensities "
                                  "only between images taken alike"))
        m = ""
        dlg = QDialog(self)
        dlg.setWindowTitle("Ready to run")
        v = QVBoxLayout(dlg)
        v.setContentsMargins(20, 18, 20, 16)
        t = QLabel("Check before the run starts")
        t.setStyleSheet("font-size: 16px; font-weight: 600;")
        v.addWidget(t)
        g = QGridLayout()
        g.setHorizontalSpacing(16)
        g.setVerticalSpacing(6)
        for i, (k, val) in enumerate(lines):
            kl = QLabel(k)
            kl.setObjectName("muted")
            vl = QLabel(val)
            vl.setWordWrap(True)
            g.addWidget(kl, i, 0, Qt.AlignTop)
            g.addWidget(vl, i, 1)
        v.addLayout(g)
        if m:
            w = QLabel("⚠  " + m[0].upper() + m[1:])
            w.setWordWrap(True)
            w.setStyleSheet(f"color: {tone('bad')}; margin-top: 8px;")
            v.addWidget(w)
        bb = QDialogButtonBox()
        res = {"go": False, "fix": False}
        ok = bb.addButton("Run", QDialogButtonBox.AcceptRole)
        ok.setDefault(True)
        bb.addButton(QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        dlg.setMinimumWidth(560)
        if dlg.exec() != QDialog.Accepted:
            return False
        _ = res
        return True

    def _choose_results_folder(self, base: str, sources: list):
        base = os.path.abspath(os.path.expanduser(base))
        os.makedirs(base, exist_ok=True)

        def state(d):
            try:
                with open(os.path.join(d, "run_state.json")) as fh:
                    return json.load(fh)
            except Exception:
                return None

        def counts(d):
            n_dec = len(glob.glob(os.path.join(d, "unmixed", "*_unmixed.tif")))
            n_out = 0
            tp = os.path.join(d, "thresholds.csv")
            if os.path.exists(tp):
                with open(tp, encoding="utf-8-sig") as fh:
                    n_out = max(sum(1 for _ in fh) - 1, 0)
            return n_dec, n_out

        def ask_continue(d):
            n_dec, n_out = counts(d)
            if not (n_dec or n_out):
                return True
            box = QMessageBox(self)
            box.setWindowTitle(self.TITLE)
            box.setText(f"{os.path.basename(d) or d} already has results for some of these images: "
                        f"{n_dec} unmixed image(s) and {n_out} drawn outline(s).")
            box.setInformativeText("Continue there (re-use them and draw only the missing "
                                   "outlines), or start again in a new folder?")
            cont = box.addButton("Continue there", QMessageBox.AcceptRole)
            new = box.addButton("New folder", QMessageBox.DestructiveRole)
            box.addButton(QMessageBox.Cancel)
            box.setDefaultButton(cont)
            box.exec()
            if box.clickedButton() is cont:
                return True
            if box.clickedButton() is new:
                return False
            return None

        if not self.newdir_cb.isChecked():
            st = state(base)
            if st and set(st.get("sources", [])) & set(sources):
                ans = ask_continue(base)
                if ans is None:
                    return None, None
                if ans:
                    return base, True
            else:
                ours = {"unmixed", "images", "rois", "classifiers", "per_animal.csv",
                        "per_object.csv", "thresholds.csv", "report.html", "run_settings.txt",
                        "run_state.json", "methods.txt", "excluded.csv", "figure_panels",
                        ".DS_Store"}
                other = [f for f in os.listdir(base) if f not in ours and not f.startswith(".")]
                if other and QMessageBox.question(
                        self, self.TITLE, f"{base} already holds {len(other)} other file(s) or "
                        f"folder(s) (e.g. {other[0]}). Results will be added among them, and Stats "
                        f"may pick up other result tables in its subfolders.\n\nWrite here anyway? "
                        f"(No: tick 'a new dated folder for each run' instead.)") != QMessageBox.Yes:
                    return None, None
                return base, False
        cands = []
        for d in glob.glob(os.path.join(base, "intestinalgfp_results_*")):
            st = state(d)
            if st and set(st.get("sources", [])) & set(sources):
                cands.append((os.path.getmtime(os.path.join(d, "run_state.json")), d))
        if cands:
            d = max(cands)[1]
            ans = ask_continue(d)
            if ans is None:
                return None, None
            if ans:
                return d, True
        stamp = datetime.date.today().isoformat()
        d = os.path.join(base, f"intestinalgfp_results_{stamp}")
        k = 2
        while os.path.exists(d):
            d = os.path.join(base, f"intestinalgfp_results_{stamp}_{k}")
            k += 1
        os.makedirs(d)
        return d, False

    def run(self):
        from ..batch import RunStopped, read_thresholds, run_batch
        self._fill_table()
        if not self.run_btn.isEnabled():
            return
        try:
            params = self.params()
        except ValueError as exc:
            QMessageBox.critical(self, self.TITLE, str(exc))
            return
        if not self._confirm_run(params):
            return
        base = self.out_edit.text().strip()
        sources = sorted({os.path.abspath(u.source) for u in self.units})
        outdir, cont = self._choose_results_folder(base, sources)
        if outdir is None:
            return
        recorded = {}
        tp = os.path.join(outdir, "thresholds.csv")
        if os.path.exists(tp):
            if cont:
                recorded.update(read_thresholds(tp))
            else:
                os.replace(tp, os.path.join(outdir, f"thresholds_before_"
                                                    f"{datetime.datetime.now():%Y-%m-%d_%H%M}.csv"))
        if self.recorded_path:
            try:
                recorded.update(read_thresholds(self.recorded_path))
            except Exception as exc:
                QMessageBox.critical(self, self.TITLE, f"could not read {self.recorded_path}: {exc}")
                return
        conds = self._conditions()
        try:
            with open(os.path.join(outdir, "run_state.json"), "w") as fh:
                json.dump({"app": self.TITLE, "started": datetime.datetime.now().isoformat(timespec="seconds"),
                           "sources": sources, "inputs": self.files, "search_dirs": self.search_dirs,
                           "conditions": conds}, fh, indent=1)
        except OSError:
            pass
        self._run_params = params
        self._run_conds = conds
        self._save_now()
        self._running = True
        self.prog.setRange(0, 1000)
        self.prog.setValue(0)
        self.prog.show()
        self.card4.set_status("busy", "running")
        self.ready_lbl.setText("")
        self._validate()
        self.say(f"\nresults: {outdir}" + (f"  (continuing: {len(recorded)} outline(s) re-used)"
                                           if recorded and cont else ""))
        self._status("starting…", "busy")

        def phase(name, seconds, info=None):
            if name == "deconvolved" and seconds > 20:
                self._notify("Unmixing finished", "All images are unmixed - time to draw the "
                             "outlines.")

        def work():
            try:
                res = run_batch(self.files, params, outdir, progress=self._progress,
                                on_warning=lambda m: self.say("WARNING: " + m),
                                review=self._review_from_worker, thresholds=recorded,
                                classifier=self.classifier, decon_progress=self._decon_progress,
                                search_dirs=self.search_dirs, conditions_by_label=conds,
                                on_phase=phase)
                n_ok, n_sk = len(res["rows"]), len(res["skipped"])
                self.say(f"\nanalysed {n_ok}, skipped {n_sk}; results in {outdir}")
                self.last_out, self.last_report = outdir, res.get("report", "")
                self.settings["last_results"] = outdir
                self.ctx.save_settings(self.settings)
                n_bad = sum(1 for r in res["rows"] if (r.get("qc_n_bad") or 0) > 0)
                txt = f"Done: {n_ok} image(s) analysed" + (f", {n_sk} skipped" if n_sk else "")
                if n_bad:
                    txt += f"; {n_bad} with quality problems (red in the report)"
                self._status(txt, "warn" if n_bad else "ok")
                if self.last_report and self.settings.get("open_report", True):
                    self.bridge.call(self.open_report)
            except RunStopped:
                self.say("run stopped before any image was analysed")
                self._status("Stopped.", "warn")
                self.last_out = outdir
            except RuntimeError as exc:
                self.say(f"\nNOTHING ANALYSED: {exc}")
                self._status(f"Nothing analysed: {exc}", "bad")
                self.bridge.call(lambda m=str(exc): QMessageBox.critical(
                    self, self.TITLE, f"No image could be analysed.\n\n{m}"))
            except Exception:
                self.say("ERROR:\n" + traceback.format_exc())
                self._status("Error - see the details below.", "bad")
                self.bridge.call(lambda: self._show_details(True))
            finally:
                def done():
                    self._running = False
                    self.prog.hide()
                    self._validate()
                self.bridge.call(done)
        threading.Thread(target=work, daemon=True).start()

    def _progress(self, i, n, name):
        self._cur_unit, self._n_units = i, max(n, 1)
        self.bridge.call(lambda: self.prog.setValue(int(1000 * i / max(n, 1))))
        if name.startswith("unmixed"):
            self.say(f"\n{name}. Draw the outline on each image as it opens.")
            self._status("Outlining: each image opens in turn.", "busy")
        elif name in ("done", "stopped"):
            pass
        else:
            self.say(f"[{i + 1}/{n}] {name}: reading and unmixing…")
            left = name[name.rfind("(about"):] if "(about" in name else ""
            self._status(f"Unmixing {i + 1} of {n} {left}".strip(), "busy")

    def _decon_progress(self, k, n):
        i = getattr(self, "_cur_unit", 0)
        tot = getattr(self, "_n_units", 1)
        frac = (i + min(k / max(n, 1), 1.0)) / max(tot, 1)
        self.bridge.call(lambda: self.prog.setValue(int(1000 * frac)))

    def _review_from_worker(self, prep, index, total):
        from .review import ReviewDialog
        ev = threading.Event()
        box = {}

        def finished(dec):
            if dec.get("puncta_method"):
                self._review_method = dec["puncta_method"]
            box.update(dec)
            ev.set()

        def show():
            from ..colours import colour_map
            conds = getattr(self, "_run_conds", {})
            lab = prep.get("label", "")
            cond = conds.get(lab) or next((c for k, c in conds.items() if lab.startswith(k)), "")
            cmap = colour_map(conds.get(u.label, "") for u in self.units)
            try:
                blind = bool(getattr(self._run_params, "blind_review", False))
                dlg = ReviewDialog(self, prep, self._run_params, index, total, done=finished,
                                   condition="" if blind else cond,
                                   condition_colour=cmap.get(cond, ""), blind=blind,
                                   session=self._clf_session,
                                   start_method=getattr(self, "_review_method", None)
                                   or ("classifier" if self._clf_session.get("clf") else "threshold"))
                dlg.show()
                dlg.raise_()
                dlg.activateWindow()
            except Exception:
                self.say("ERROR opening the review window:\n" + traceback.format_exc())
                box.update(action="stop")
                ev.set()
        self.bridge.call(show)
        ev.wait()
        return box

    # =================================================================== #
    # results

    def open_report(self):
        import webbrowser
        if self.last_report and os.path.exists(self.last_report):
            webbrowser.open("file://" + os.path.abspath(self.last_report))

    def open_stats(self):
        try:
            from gfpstats.qt_stats import StatsWindow
        except Exception as exc:
            QMessageBox.critical(self, self.TITLE, f"Stats window unavailable: {exc}")
            return
        csv_path = os.path.join(self.last_out, "per_animal.csv") if self.last_out else ""
        w = StatsWindow([csv_path] if csv_path and os.path.exists(csv_path) else [])
        w.setWindowIcon(self.windowIcon())
        self._stats = getattr(self, "_stats", []) + [w]
        w.show()

    def figure_panels(self):
        from ..figures import COLOURS
        dlg = QDialog(self)
        dlg.setWindowTitle("Figure panels")
        v = QVBoxLayout(dlg)
        g = QGridLayout()
        g.setVerticalSpacing(8)
        dedit = QLineEdit(self.last_out or self.settings.get("last_panels_dir", ""))
        chb = QPushButton("Choose…")
        chb.clicked.connect(lambda: dedit.setText(QFileDialog.getExistingDirectory(
            dlg, "Results folder (with an 'unmixed' folder)", dedit.text()) or dedit.text()))
        g.addWidget(QLabel("Results folder"), 0, 0)
        g.addWidget(dedit, 0, 1)
        g.addWidget(chb, 0, 2)
        how = QComboBox()
        how.addItems(["maximum projection", "sum projection", "one slice"])
        zedit = QLineEdit()
        zedit.setPlaceholderText("measured")
        zedit.setToolTip("Blank: the slice measured for each image (the middle slice for "
                         "images measured on a projection).")
        zedit.setFixedWidth(70)
        g.addWidget(QLabel("Show"), 1, 0)
        g.addLayout(self._row(how, "slice (one slice)", zedit), 1, 1)
        col = QComboBox()
        col.addItems(list(COLOURS))
        col.setCurrentText(self.settings.get("panel_colour", "gray"))
        g.addWidget(QLabel("Colour"), 2, 0)
        g.addLayout(self._row(col), 2, 1)
        auto = QRadioButton("the same for every panel, from all images (0.05-99.95 percentile)")
        auto.setChecked(True)
        man = QRadioButton("the same for every panel, set:")
        grp = QButtonGroup(dlg)
        grp.addButton(auto)
        grp.addButton(man)
        lo, hi = QLineEdit(), QLineEdit()
        lo.setPlaceholderText("min")
        hi.setPlaceholderText("max")
        lo.setFixedWidth(80)
        hi.setFixedWidth(80)
        rv = QVBoxLayout()
        rv.addWidget(auto)
        rv.addLayout(self._row(man, lo, hi))
        g.addWidget(QLabel("Display range"), 3, 0, Qt.AlignTop)
        g.addLayout(rv, 3, 1)
        sb = QLineEdit(str(self.settings.get("panel_scale_um", 5)))
        sb.setFixedWidth(60)
        g.addWidget(QLabel("Scale bar µm"), 4, 0)
        g.addLayout(self._row(sb), 4, 1)
        crop = QCheckBox("crop each panel to its drawn outline (2 µm margin)")
        g.addWidget(crop, 5, 1)
        v.addLayout(g)
        msg = QLabel("Panels, a contact sheet (PDF/PNG) grouped by condition and panels_settings.txt "
                     "(display range etc. for the legend) go in figure_panels/ inside the "
                     "results folder.")
        msg.setObjectName("muted")
        msg.setWordWrap(True)
        v.addWidget(msg)
        pb = QProgressBar()
        pb.setTextVisible(False)
        pb.setFixedHeight(8)
        bb = QDialogButtonBox()
        go_b = bb.addButton("Make panels", QDialogButtonBox.ActionRole)
        bb.addButton(QDialogButtonBox.Close)
        bb.rejected.connect(dlg.reject)
        v.addWidget(pb)
        v.addWidget(bb)

        def go():
            d = dedit.text().strip()
            try:
                z = int(zedit.text()) if zedit.text().strip() else None
                disp = None if auto.isChecked() else (float(lo.text()), float(hi.text()))
                sbar = float(sb.text() or 0)
            except ValueError:
                QMessageBox.critical(dlg, self.TITLE, "slice, min, max and scale bar must be numbers")
                return
            hw = {"maximum projection": "max", "sum projection": "sum", "one slice": "slice"}[how.currentText()]
            self.settings.update(last_panels_dir=d, panel_colour=col.currentText(), panel_scale_um=sbar)
            self.ctx.save_settings(self.settings)
            go_b.setEnabled(False)

            def prog(k, n, name):
                self.bridge.call(lambda: (pb.setMaximum(max(n, 1)), pb.setValue(k)))

            def work():
                from ..figures import make_panels
                try:
                    r = make_panels(d, hw, z, col.currentText(), disp, scale_bar_um=sbar,
                                    crop_to_outline=crop.isChecked(), progress=prog)
                    text = (f"{r['n']} panels in {r['folder']} (display range "
                            f"{r['range'][0]:.4g}-{r['range'][1]:.4g} for all)")
                    self.say(text)
                    self.bridge.call(lambda: (msg.setText(text), msg.setStyleSheet(f"color: {tone('ok')};")))
                    self._open_folder(r["folder"])
                except Exception as exc:
                    self.bridge.call(lambda m=str(exc): QMessageBox.critical(dlg, self.TITLE, m))
                finally:
                    self.bridge.call(lambda: go_b.setEnabled(True))
            threading.Thread(target=work, daemon=True).start()
        go_b.clicked.connect(go)
        dlg.setMinimumWidth(640)
        dlg.show()
        self._panels_dlg = dlg


def run_qt(ctx) -> int:
    """Start the Qt app (the main window)."""
    import matplotlib
    matplotlib.use("QtAgg")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(ctx.APP_NAME)
    app.setWindowIcon(app_icon())
    w = MainWindow(ctx)
    w.show()
    return app.exec()


# keep flake-style linters quiet about names used only in some code paths
_ = (QSizePolicy,)
