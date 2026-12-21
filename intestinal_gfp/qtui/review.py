"""The review window (Qt): one large image, the tools in a side panel.

For each image the user sets the view (centre on the cell, zoom, brightness), draws the
outline (or checks an automatic one), checks the puncta (thresholds, or a classifier
trained by painting), then Accepts - or Excludes the image with a reason.  The decision
goes back to the analysis exactly as from the older Tk window, so the measurement is
the same.

Mouse and trackpad: scroll pans, pinch (or Ctrl/⌘ + scroll, or a mouse wheel) zooms
about the pointer.  Keys: C centre, D draw, A add, E erase, H pan, P paint puncta,
B paint background, + / − zoom, 0 whole image, V switch the image shown, Return accept.
"""

from __future__ import annotations

import os

import numpy as np
from scipy import ndimage as ndi

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QRadioButton, QScrollArea, QSlider, QSpinBox,
                               QToolButton, QVBoxLayout, QWidget)

from ..core import remove_small, roi_robust_stats
from ..review import mask_from_path, stamp_line
from .common import Callout, colour_dot, style_sheet, tone

OUTLINE = "#3ddc84"        # green: the outline, as in the report's close-ups
PUNCTA = "#ff4fd8"         # magenta
GRANULES = "#f59f00"       # orange: gut granules left out
LASSO = "#00e5ff"          # cyan while drawing
PAINT_PUNCTA = (1.0, 0.86, 0.10, 0.85)     # yellow strokes
PAINT_BG = (0.24, 0.55, 1.0, 0.85)         # blue strokes
SLIDER_STEPS = 1000

TOOLS = [("centre", "Centre", "C", "click the cell to centre and zoom in on it"),
         ("draw", "Draw", "D", "drag around the cell or tissue to outline it"),
         ("add", "Add", "A", "drag to add an area to the outline"),
         ("erase", "Erase", "E", "drag to cut an area out of the outline"),
         ("pan", "Pan", "H", "drag to move the image (scrolling moves it too)")]


class FloatSlider(QWidget):
    """A slider with a typed value and a reset button, over a float range."""

    def __init__(self, lo, hi, value, reset_label, on_move, on_reset, fmt="{:.4g}"):
        super().__init__()
        self.lo, self.hi, self.fmt = float(lo), float(hi), fmt
        self.on_move = on_move
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.s = QSlider(Qt.Horizontal)
        self.s.setRange(0, SLIDER_STEPS)
        self.e = QLineEdit()
        self.e.setFixedWidth(66)
        self.b = QPushButton(reset_label)
        self.b.clicked.connect(on_reset)
        lay.addWidget(self.s, 1)
        lay.addWidget(self.e)
        lay.addWidget(self.b)
        self._quiet = False
        self.set(value)
        self.s.valueChanged.connect(self._slid)
        self.e.editingFinished.connect(self._typed)

    def value(self) -> float:
        return self._v

    def set(self, v, quiet=True):
        self._v = float(v)
        if np.isfinite(self._v) and self._v > self.hi:     # keep the knob off the end stop
            self.hi = self._v * 1.05 if self._v > 0 else self._v + 1.0
        self._quiet = quiet
        span = self.hi - self.lo or 1.0
        self.s.setValue(int(round((min(max(self._v, self.lo), self.hi) - self.lo) / span * SLIDER_STEPS)))
        self.e.setText(self.fmt.format(self._v))
        self._quiet = False

    def _slid(self, k):
        if self._quiet:
            return
        self._v = self.lo + (self.hi - self.lo) * k / SLIDER_STEPS
        self.e.setText(self.fmt.format(self._v))
        self.on_move()

    def _typed(self):
        try:
            v = float(self.e.text())
        except ValueError:
            self.e.setText(self.fmt.format(self._v))
            return
        self.set(v)
        self.on_move()


def _section(title: str) -> QLabel:
    lab = QLabel(title)
    lab.setStyleSheet("font-weight: 600; font-size: 13px; margin-top: 6px;")
    return lab


class ReviewDialog(QDialog):
    def __init__(self, parent, prep: dict, params, index: int, total: int, done,
                 session: "dict | None" = None, start_method: str = "threshold",
                 condition: str = "", condition_colour: str = "", blind: bool = False):
        super().__init__(parent)
        import matplotlib
        matplotlib.use("QtAgg")
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        from matplotlib.widgets import LassoSelector
        self.prep, self.params, self.done = prep, params, done
        self.session = session if session is not None else {}
        self.finished_ = False
        self.name = prep.get("label") or os.path.basename(prep["path"])
        self.blind = blind
        self.shown_name = (f"image {index + 1} (blind review)" if blind else self.name)
        self.sig_name = prep.get("signal_name") or "signal"
        self.exclude_fn = prep.get("exclude_fn")
        self._excl, self._excl_key = None, None
        acq = prep["acq"]
        self.px_nm = acq.pixel_size_nm
        self.px_um2 = (acq.pixel_size_nm / 1000.0) ** 2
        self.gfp = prep.get("gfp_seg", prep["gfp"])
        sp = params.puncta_smooth_px
        self.sm_gfp = ndi.gaussian_filter(self.gfp, sp) if sp else self.gfp
        self.min_px = max(int(params.puncta_min_area_um2 / self.px_um2), 1)
        self.H, self.W = self.gfp.shape[:2]
        self.drawn = np.zeros(self.gfp.shape, bool)
        self.strokes = np.zeros(self.gfp.shape, np.uint8)
        self.strokes_added = np.zeros(self.gfp.shape, bool)
        self.puncta_linked, self.upper_on = True, False
        self.g_max = float(self.sm_gfp.max())
        self._prob, self._prob_key = None, None
        self._painting, self._last_xy, self._pan_from = False, None, None
        self._artists = []
        self._auto_mask, self._auto_used = None, False
        self.roi = np.zeros(self.gfp.shape, bool)
        prev = self.session.get("view")
        self.first_view = not (prev and prev.get("set"))

        self.setWindowTitle(f"Image {index + 1} of {total} - {self.shown_name}" if total
                            else self.shown_name)
        self.setWindowModality(Qt.ApplicationModal)
        self.setStyleSheet(style_sheet())
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---------------- the image ---------------- #
        self.views = [("deconvolved", f"{self.sig_name} (unmixed)", self.gfp)]
        if prep.get("raw_proj") is not None:
            self.views.append(("raw", "all bands summed (before unmixing)", np.asarray(prep["raw_proj"], np.float32)))
        if prep.get("af_view") is not None:
            self.views.append(("af", f"{prep.get('af_name', 'autofluorescence')} (unmixed)",
                               np.asarray(prep["af_view"], np.float32)))
        elif prep.get("dapi") is not None:
            self.views.append(("dapi", prep.get("left_title", "DAPI"), np.asarray(prep["dapi"], np.float32)))
        self.view_idx = 0
        self.fig = Figure(dpi=100)
        self.fig.patch.set_facecolor("#111")
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_axis_off()
        self.ax.set_facecolor("#111")
        self.g_lo = float(np.percentile(self.gfp, 1))
        self.g_pcts = np.percentile(self.gfp, [90, 95, 98, 99, 99.5, 99.8, 99.95, 100])
        bright0 = float(prev.get("bright", 5.0)) if prev else 5.0
        self.im = self.ax.imshow(self.gfp, cmap="gray", vmin=self.g_lo,
                                 vmax=float(self.g_pcts[min(max(int(round(bright0)), 0), 7)]),
                                 interpolation="nearest")
        self.stroke_im = self.ax.imshow(np.zeros(self.gfp.shape + (4,), np.float32),
                                        interpolation="nearest")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setFocusPolicy(Qt.StrongFocus)
        self.canvas.setMinimumSize(560, 520)
        self.canvas.installEventFilter(self)
        self.canvas.grabGesture(Qt.PinchGesture)
        imgbox = QVBoxLayout()
        imgbox.setContentsMargins(0, 0, 0, 0)
        imgbox.setSpacing(0)
        imgbox.addWidget(self.canvas, 1)
        legend = QHBoxLayout()
        legend.setContentsMargins(12, 6, 12, 6)
        for col, txt in ((OUTLINE, "outline"), (PUNCTA, "puncta"), (GRANULES, "gut granules (left out)"),
                         ("#ffdc1a", "painted puncta"), ("#3d8cff", "painted background")):
            if txt.startswith("gut") and self.exclude_fn is None:
                continue
            sw = QLabel()
            sw.setPixmap(colour_dot(col, 6).pixmap(12, 12))
            legend.addWidget(sw)
            lab = QLabel(txt)
            lab.setObjectName("muted")
            legend.addWidget(lab)
            legend.addSpacing(10)
        legend.addStretch(1)
        self.view_lbl = QLabel()
        self.view_lbl.setObjectName("muted")
        legend.addWidget(self.view_lbl)
        imgbox.addLayout(legend)
        left = QWidget()
        left.setLayout(imgbox)
        outer.addWidget(left, 1)

        # ---------------- the side panel ---------------- #
        side_w = QWidget()
        side = QVBoxLayout(side_w)
        side.setContentsMargins(16, 14, 16, 14)
        side.setSpacing(8)
        scroll = QScrollArea()
        scroll.setWidget(side_w)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setFixedWidth(372)
        panel = QFrame()
        panel.setObjectName("card")
        pv = QVBoxLayout(panel)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.addWidget(scroll, 1)

        head = QLabel(f"Image {index + 1} of {total}" if total else "Image")
        head.setStyleSheet("font-size: 18px; font-weight: 700;")
        side.addWidget(head)
        nm = QLabel("Blind review: name and condition hidden" if blind else self.name)
        if blind:
            nm.setObjectName("muted")
        nm.setWordWrap(True)
        nm.setTextInteractionFlags(Qt.TextSelectableByMouse)
        side.addWidget(nm)
        if condition:
            ch = QLabel(condition)
            ch.setStyleSheet(f"QLabel {{ color: white; background: {condition_colour or '#5e6670'}; "
                             f"border-radius: 9px; padding: 2px 10px; font-weight: 600; }}")
            row = QHBoxLayout()
            row.addWidget(ch)
            row.addStretch(1)
            side.addLayout(row)
        qc = prep.get("qc") or []
        if qc:
            bad = any(v == "bad" for _, v in qc)
            co = Callout()
            co.show_message("bad" if bad else "warn",
                            ("Check this image: " if bad else "Note: ") + "; ".join(t for t, _ in qc)
                            + (" - Exclude it if it cannot be used." if bad else ""))
            side.addWidget(co)

        # view
        side.addWidget(_section("View"))
        zr = QHBoxLayout()
        zm = QToolButton()
        zm.setText("−")
        zm.clicked.connect(lambda: self._zoom_by(1 / 1.5))
        self.zoom_lbl = QLabel("whole image")
        self.zoom_lbl.setMinimumWidth(84)
        self.zoom_lbl.setAlignment(Qt.AlignCenter)
        zp = QToolButton()
        zp.setText("+")
        zp.clicked.connect(lambda: self._zoom_by(1.5))
        whole = QPushButton("Whole image")
        whole.clicked.connect(lambda: self._apply_view(1.0, self.W / 2, self.H / 2))
        for w in (zm, self.zoom_lbl, zp, whole):
            zr.addWidget(w)
        zr.addStretch(1)
        side.addLayout(zr)
        br = QHBoxLayout()
        br.addWidget(QLabel("Brightness"))
        self.bright = QSlider(Qt.Horizontal)
        self.bright.setRange(0, 70)
        self.bright.setValue(int(round((7 - bright0) * 10)))
        self.bright.valueChanged.connect(self._brightness)
        br.addWidget(self.bright, 1)
        side.addLayout(br)
        sr = QHBoxLayout()
        sr.addWidget(QLabel("Show"))
        self.view_combo = QComboBox()
        self.view_combo.addItems([t for _, t, _ in self.views])
        self.view_combo.currentIndexChanged.connect(self._view_chosen)
        sr.addWidget(self.view_combo, 1)
        side.addLayout(sr)
        self.slice_sl = None
        if prep.get("slice_fn") is not None and prep.get("n_z", 1) > 1:
            nz = int(prep["n_z"])
            zr2 = QHBoxLayout()
            zr2.addWidget(QLabel("Slice"))
            self.slice_sl = QSlider(Qt.Horizontal)
            self.slice_sl.setRange(1, nz)
            self.slice_sl.setPageStep(1)
            self.slice_sl.setValue(int(prep["z"]) + 1)
            self.slice_sl.setToolTip("The slice to outline and measure ([ and ] step through "
                                     "the slices). The outline stays where it is.")
            self.slice_spin = QSpinBox()
            self.slice_spin.setRange(1, nz)
            self.slice_spin.setValue(int(prep["z"]) + 1)
            self.slice_sl.valueChanged.connect(self._slice_moved)
            self.slice_spin.valueChanged.connect(self.slice_sl.setValue)
            zr2.addWidget(self.slice_sl, 1)
            zr2.addWidget(self.slice_spin)
            side.addLayout(zr2)
            self.slice_lbl = QLabel()
            self.slice_lbl.setObjectName("muted")
            side.addWidget(self.slice_lbl)
            self._slice_timer = QTimer(self)
            self._slice_timer.setSingleShot(True)
            self._slice_timer.timeout.connect(self._load_slice)
            self._slice_label()
        self.fill_cb = QCheckBox("highlight puncta")
        self.fill_cb.setChecked(True)
        self.fill_cb.toggled.connect(lambda _=None: self._schedule())
        side.addWidget(self.fill_cb)
        self.viewset_btn = QPushButton("View set - draw the outline")
        self.viewset_btn.clicked.connect(self._view_set)
        side.addWidget(self.viewset_btn)

        # outline
        side.addWidget(_section("1  Outline"))
        tr = QHBoxLayout()
        tr.setSpacing(4)
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        self.tool_btns = {}
        for key, label, sc, tip in TOOLS:
            b = QToolButton()
            b.setText(label)
            b.setCheckable(True)
            b.setToolTip(f"{tip}  ({sc})")
            b.clicked.connect(lambda _=None, k=key: self._set_tool(k))
            self.tool_group.addButton(b)
            self.tool_btns[key] = b
            tr.addWidget(b)
        tr.addStretch(1)
        side.addLayout(tr)
        orow = QHBoxLayout()
        auto = QPushButton("Auto outline")
        auto.setToolTip("Find the cell body near the centre of the view (or the brightest one) "
                        "and outline it; then check and correct it.")
        auto.clicked.connect(lambda: self._auto_outline(True))
        clr = QPushButton("Clear outline")
        clr.clicked.connect(self._clear)
        orow.addWidget(auto)
        orow.addWidget(clr)
        orow.addStretch(1)
        side.addLayout(orow)
        self.pen_note = QLabel()
        self.pen_note.setWordWrap(True)
        self.pen_note.setObjectName("muted")
        side.addWidget(self.pen_note)
        self.roi_info = QLabel()
        self.roi_info.setWordWrap(True)
        side.addWidget(self.roi_info)

        # puncta
        side.addWidget(_section("2  Puncta"))
        mr = QHBoxLayout()
        self.m_thr = QRadioButton("Threshold")
        self.m_clf = QRadioButton("Classifier")
        self.m_clf.setToolTip("Paint a few puncta and some background, press Train; a "
                              "random-forest pixel classifier finds the rest.")
        (self.m_clf if start_method == "classifier" else self.m_thr).setChecked(True)
        self.m_thr.toggled.connect(lambda _=None: self._method_changed())
        mr.addWidget(self.m_thr)
        mr.addWidget(self.m_clf)
        mr.addStretch(1)
        side.addLayout(mr)
        # thresholds
        self.thr_box = QWidget()
        tg = QGridLayout(self.thr_box)
        tg.setContentsMargins(0, 0, 0, 0)
        p_auto = prep["puncta_threshold_auto"]
        roi0 = prep["roi_auto"]
        g_all = self.gfp[roi0] if roi0.any() else self.gfp.ravel()
        p_lo = float(np.median(self.gfp))
        p_hi = float(np.percentile(g_all, 99.95))
        if np.isfinite(p_auto):
            p_lo, p_hi = min(p_lo, p_auto), max(p_hi, p_auto * 1.05)
        self.p_sl = FloatSlider(p_lo, p_hi, p_auto if np.isfinite(p_auto) else p_lo, "Auto",
                                self._p_moved, self._p_auto)
        self.p_sl.setToolTip("Lower threshold; Auto = the region's median + k × robust SD.")
        self.u_sl = FloatSlider(p_lo, self.g_max, self.g_max, "None", self._u_moved, self._u_off)
        self.u_sl.setToolTip("Upper threshold: pixels brighter than this are left out. Off "
                             "unless moved.")
        tg.addWidget(QLabel("lower"), 0, 0)
        tg.addWidget(self.p_sl, 0, 1)
        tg.addWidget(QLabel("upper"), 1, 0)
        tg.addWidget(self.u_sl, 1, 1)
        side.addWidget(self.thr_box)
        # classifier
        self.clf_box = QWidget()
        cv = QVBoxLayout(self.clf_box)
        cv.setContentsMargins(0, 0, 0, 0)
        cr = QHBoxLayout()
        for key, label, sc, tip in (("puncta", "Paint puncta", "P", "paint over a few puncta, "
                                     "including dim ones you want counted"),
                                    ("bg", "Paint background", "B", "paint over background, "
                                     "haze and spots you do NOT want counted")):
            b = QToolButton()
            b.setText(label)
            b.setCheckable(True)
            b.setToolTip(f"{tip}  ({sc})")
            b.clicked.connect(lambda _=None, k=key: self._set_tool(k))
            self.tool_group.addButton(b)
            self.tool_btns[key] = b
            cr.addWidget(b)
        cr.addWidget(QLabel("brush"))
        self.brush = QSpinBox()
        self.brush.setRange(0, 8)
        self.brush.setValue(1)
        cr.addWidget(self.brush)
        cr.addStretch(1)
        cv.addLayout(cr)
        cb = QHBoxLayout()
        for txt, fn in (("Train", self._train), ("Check", self._check),
                        ("Clear strokes", self._clear_strokes)):
            b = QPushButton(txt)
            b.clicked.connect(fn)
            cb.addWidget(b)
        cb.addStretch(1)
        cv.addLayout(cb)
        c0 = self.session.get("clf")
        self.cut_sl = FloatSlider(0.05, 0.95, float(self.session.get("cut", c0.cutoff if c0 else 0.5)),
                                  "Default", self._cut_moved, self._cut_default, fmt="{:.2f}")
        crow = QHBoxLayout()
        crow.addWidget(QLabel("cutoff"))
        crow.addWidget(self.cut_sl, 1)
        cv.addLayout(crow)
        self.showprob_cb = QCheckBox("show probability")
        self.showprob_cb.toggled.connect(lambda _=None: self._show_prob_changed())
        cv.addWidget(self.showprob_cb)
        self.clf_status = QLabel()
        self.clf_status.setWordWrap(True)
        self.clf_status.setObjectName("muted")
        cv.addWidget(self.clf_status)
        side.addWidget(self.clf_box)
        self.p_info = QLabel()
        self.p_info.setWordWrap(True)
        side.addWidget(self.p_info)

        side.addStretch(1)
        keys = QLabel("Return accept · C centre · D draw · A add · E erase · H pan · "
                      "+ / − zoom · 0 whole · V switch image · "
                      + ("[ ] previous / next slice · " if self.slice_sl is not None else "")
                      + "scroll pans, pinch zooms")
        keys.setWordWrap(True)
        keys.setObjectName("muted")
        keys.setStyleSheet("font-size: 11px;")
        side.addWidget(keys)

        bar = QHBoxLayout()
        stop = QPushButton("Stop run")
        stop.clicked.connect(self._ask_stop)
        excl = QPushButton("Exclude…")
        excl.clicked.connect(self._exclude)
        self.clfrest_btn = QPushButton("Classifier for the rest")
        self.clfrest_btn.setToolTip("Analyse this and every remaining image with this classifier "
                                    "and the automatic outline, without reviewing them.")
        self.clfrest_btn.clicked.connect(self._classifier_rest)
        acc = QPushButton("Accept  ⏎")
        acc.setObjectName("primary")
        acc.clicked.connect(self._accept)
        bar.addWidget(stop)
        bar.addWidget(excl)
        bar.addStretch(1)
        bar.addWidget(acc)
        bwrap = QVBoxLayout()
        bwrap.setContentsMargins(16, 8, 16, 14)
        bwrap.addWidget(self.clfrest_btn, 0, Qt.AlignRight)
        bwrap.addLayout(bar)
        pv.addLayout(bwrap)
        outer.addWidget(panel)

        # ---------------- events and keys ---------------- #
        self.lasso = LassoSelector(self.ax, onselect=self._on_lasso,
                                   props=dict(color=LASSO, linewidth=1.5))
        self.canvas.mpl_connect("button_press_event", self._press)
        self.canvas.mpl_connect("motion_notify_event", self._move)
        self.canvas.mpl_connect("button_release_event", self._release)
        for seq, fn in (("C", lambda: self._set_tool("centre")), ("D", lambda: self._set_tool("draw")),
                        ("A", lambda: self._set_tool("add")), ("E", lambda: self._set_tool("erase")),
                        ("H", lambda: self._set_tool("pan")),
                        ("P", lambda: self._set_tool("puncta") if self.m_clf.isChecked() else None),
                        ("B", lambda: self._set_tool("bg") if self.m_clf.isChecked() else None),
                        ("+", lambda: self._zoom_by(1.5)), ("=", lambda: self._zoom_by(1.5)),
                        ("-", lambda: self._zoom_by(1 / 1.5)),
                        ("0", lambda: self._apply_view(1.0, self.W / 2, self.H / 2)),
                        ("V", lambda: self.view_combo.setCurrentIndex(
                            (self.view_combo.currentIndex() + 1) % self.view_combo.count())),
                        ("[", lambda: self._step_slice(-1)), ("]", lambda: self._step_slice(1)),
                        ("Return", self._return_key), ("Enter", self._return_key)):
            QShortcut(QKeySequence(seq), self, activated=fn)
        # Return accepts the image, never a button that happens to have the focus
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
            b.setDefault(False)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._redraw)

        self._method_changed(redraw=False)
        self._set_tool("centre")
        self._redraw()
        if prev:
            c = prev.get("centre", (0.5, 0.5))
            self._apply_view(float(prev.get("zoom", 1.0)), c[0] * self.W, c[1] * self.H)
        else:
            self._apply_view(1.0, self.W / 2, self.H / 2)
        if getattr(params, "auto_outline", False):
            self._auto_outline(False)
        scr = self.screen().availableGeometry() if self.screen() else None
        if scr is not None:
            self.resize(min(1400, scr.width() - 60), min(960, scr.height() - 60))
        else:
            self.resize(1300, 900)

    # =================================================================== #
    # view

    def _apply_view(self, zoom, cx, cy):
        zoom = float(min(max(zoom, 1.0), 40.0))
        w, h = self.W / zoom, self.H / zoom
        # keep the image's aspect inside the canvas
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
        self._store_view()
        self.canvas.draw_idle()

    def _store_view(self):
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        v = self.session.setdefault("view", {})
        v.update(zoom=getattr(self, "_zoom", 1.0),
                 centre=(((x0 + x1) / 2 + 0.5) / self.W, ((y0 + y1) / 2 + 0.5) / self.H),
                 bright=7 - self.bright.value() / 10.0)
        z = getattr(self, "_zoom", 1.0)
        self.zoom_lbl.setText("whole image" if z < 1.05 else f"zoom ×{z:.1f}")

    def _centre(self):
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        return (x0 + x1) / 2, (y0 + y1) / 2

    def _zoom_by(self, f, about=None):
        z = getattr(self, "_zoom", 1.0)
        nz = min(max(z * f, 1.0), 40.0)
        cx, cy = self._centre()
        if about is not None:
            k = z / nz
            cx, cy = about[0] + (cx - about[0]) * k, about[1] + (cy - about[1]) * k
        self._apply_view(nz, cx, cy)

    def _pan_px(self, dx_px, dy_px):
        """Move the view by screen pixels."""
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        sx = (x1 - x0) / max(self.canvas.width(), 1)
        sy = (y0 - y1) / max(self.canvas.height(), 1)
        cx, cy = self._centre()
        self._apply_view(getattr(self, "_zoom", 1.0), cx - dx_px * sx, cy - dy_px * sy)

    def _data_at(self, pos):
        """Image coordinates under a widget position (logical pixels)."""
        x = pos.x()
        y = self.canvas.height() - pos.y()
        r = self.canvas.devicePixelRatioF()
        xd, yd = self.ax.transData.inverted().transform((x * r, y * r))
        return xd, yd

    def eventFilter(self, obj, ev):
        if obj is self.canvas:
            t = ev.type()
            if t == QEvent.Wheel:
                pd, ad = ev.pixelDelta(), ev.angleDelta()
                mods = ev.modifiers()
                zoom_mod = bool(mods & (Qt.ControlModifier | Qt.MetaModifier))
                if not pd.isNull() and not zoom_mod:          # trackpad: scroll pans
                    self._pan_px(pd.x(), pd.y())
                else:                                         # mouse wheel or ⌘/Ctrl: zoom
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
                QTimer.singleShot(0, lambda: self._apply_view(getattr(self, "_zoom", 1.0), *self._centre()))
        return super().eventFilter(obj, ev)

    def _brightness(self):
        if self.showprob_cb.isChecked() or self.views[self.view_idx][0] != "deconvolved":
            if self.views[self.view_idx][0] != "deconvolved":
                self._view_chosen(self.view_idx)
            return
        b = 7 - self.bright.value() / 10.0
        i0, f = int(np.floor(b)), b - np.floor(b)
        hi = float(self.g_pcts[min(max(i0, 0), 7)] * (1 - f) + self.g_pcts[min(max(i0 + 1, 0), 7)] * f)
        self.im.set_clim(self.g_lo, hi)
        self.session.setdefault("view", {})["bright"] = b
        self.canvas.draw_idle()

    def _view_chosen(self, i):
        self.view_idx = i
        key, title, img = self.views[i]
        if key == "deconvolved" and not self.showprob_cb.isChecked():
            self.im.set_data(self.gfp)
            self.im.set_cmap("gray")
            self._brightness()
        elif key != "deconvolved":
            lo, hi = np.percentile(img, [1, 99.7])
            b = 7 - self.bright.value() / 10.0
            hi = lo + (hi - lo) * (0.4 + 0.6 * min(max(b / 7, 0), 1))
            self.im.set_data(img)
            self.im.set_cmap("gray")
            self.im.set_clim(float(lo), float(hi) if hi > lo else float(lo) + 1)
        self.view_lbl.setText(f"showing: {title}")
        self._schedule()

    # =================================================================== #
    # slice (when measuring one slice of each stack)

    def _slice_label(self):
        z = int(self.prep["z"]) + 1
        best = int(self.prep.get("sharpest_z", 0)) + 1
        self.slice_lbl.setText(f"slice {z} of {self.prep['n_z']}"
                               + ("  (the sharpest)" if z == best else f"  ·  sharpest is {best}"))

    def _step_slice(self, d):
        if self.slice_sl is not None:
            self.slice_sl.setValue(self.slice_sl.value() + d)

    def _slice_moved(self, v):
        if self.slice_spin.value() != v:
            self.slice_spin.blockSignals(True)
            self.slice_spin.setValue(v)
            self.slice_spin.blockSignals(False)
        self._slice_timer.start(120)

    def _load_slice(self):
        from ..pipeline import set_slice
        z = self.slice_sl.value() - 1
        if z == int(self.prep["z"]):
            return
        self._busy(True)
        try:
            set_slice(self.prep, z, self.params)
        except Exception as exc:
            self._busy(False)
            QMessageBox.warning(self, "Slice", f"Could not read slice {z + 1}: {exc}")
            return
        self._busy(False)
        self.gfp = self.prep["gfp_seg"]
        sp = self.params.puncta_smooth_px
        self.sm_gfp = ndi.gaussian_filter(self.gfp, sp) if sp else self.gfp
        self.g_max = float(self.sm_gfp.max())
        self.g_lo = float(np.percentile(self.gfp, 1))
        self.g_pcts = np.percentile(self.gfp, [90, 95, 98, 99, 99.5, 99.8, 99.95, 100])
        self.views = [(k, t, self.gfp if k == "deconvolved" else
                       np.asarray(self.prep["raw_proj"], np.float32) if k == "raw" else
                       np.asarray(self.prep["af_view"], np.float32) if k == "af" else img)
                      for k, t, img in self.views]
        if self.prep.get("exclude_fn") is not None:
            self.exclude_fn = self.prep["exclude_fn"]
            self._excl, self._excl_key = None, None
        self._prob, self._prob_key = None, None
        # threshold slider ranges follow the new slice; a typed threshold is kept
        p_auto = self.prep["puncta_threshold_auto"]
        roi0 = self.prep["roi_auto"]
        g_all = self.gfp[roi0] if roi0.any() else self.gfp.ravel()
        p_lo, p_hi = float(np.median(self.gfp)), float(np.percentile(g_all, 99.95))
        if np.isfinite(p_auto):
            p_lo, p_hi = min(p_lo, p_auto), max(p_hi, p_auto * 1.05)
        self.p_sl.lo, self.p_sl.hi = p_lo, p_hi
        self.p_sl.set(self.p_sl.value())
        self.u_sl.lo, self.u_sl.hi = p_lo, self.g_max
        self.u_sl.set(self.u_sl.value() if self.upper_on else self.g_max)
        self._slice_label()
        self._view_chosen(self.view_idx)

    def _view_set(self):
        self.session.setdefault("view", {})["set"] = True
        self._store_view()
        self.first_view = False
        if self.m_clf.isChecked() and self.drawn.any():
            self._set_tool("puncta")
        else:
            self._set_tool("add" if self.drawn.any() else "draw")

    # =================================================================== #
    # tools

    def _set_tool(self, key):
        self.tool = key
        b = self.tool_btns.get(key)
        if b is not None:
            b.setChecked(True)
        self.lasso.set_active(key in ("draw", "add", "erase"))
        z = getattr(self, "_zoom", 1.0)
        notes = {"centre": ("Click the cell of interest to centre it and zoom in; adjust the zoom "
                            "and brightness, then 'View set'. Kept for the next images."
                            if self.first_view else
                            f"Click the cell to centre it (zoom ×{z:.1f} and brightness kept from "
                            f"the last image) - or 'View set' if it is already centred."),
                 "draw": f"Drag around the cell or tissue on the {self.sig_name} image to outline it.",
                 "add": "Drag to add an area to the outline.",
                 "erase": "Drag to cut an area out of the outline.",
                 "pan": "Drag to move the image.",
                 "puncta": "Paint over a few puncta (yellow), including dim ones you want counted.",
                 "bg": "Paint over background (blue): haze and spots you do NOT want counted."}
        self.pen_note.setText(notes.get(key, ""))
        cursors = {"pan": Qt.OpenHandCursor, "centre": Qt.PointingHandCursor}
        self.canvas.setCursor(cursors.get(key, Qt.CrossCursor))

    def _press(self, ev):
        if ev.inaxes is not self.ax or ev.xdata is None or ev.button != 1:
            return
        if self.tool == "pan":
            self._pan_from = (ev.x, ev.y)
            self.canvas.setCursor(Qt.ClosedHandCursor)
            return
        if self.tool == "centre":
            z = getattr(self, "_zoom", 1.0)
            self._apply_view(3.0 if z < 1.05 else z, ev.xdata, ev.ydata)
            if getattr(self.params, "auto_outline", False) and (not self.drawn.any() or self._drawn_is_auto()):
                self._auto_outline(False, near=(ev.ydata, ev.xdata))
            if not self.first_view:
                self._view_set()
            return
        if self.tool in ("puncta", "bg"):
            self._painting = True
            self._last_xy = (ev.xdata, ev.ydata)
            self._stamp(self._last_xy, self._last_xy)

    def _move(self, ev):
        if self._pan_from is not None:
            dx, dy = ev.x - self._pan_from[0], ev.y - self._pan_from[1]
            self._pan_from = (ev.x, ev.y)
            r = self.canvas.devicePixelRatioF()
            self._pan_px(dx / r, -dy / r)
            return
        if self._painting and ev.inaxes is self.ax and ev.xdata is not None:
            xy = (ev.xdata, ev.ydata)
            self._stamp(self._last_xy, xy)
            self._last_xy = xy

    def _release(self, ev):
        if self._pan_from is not None:
            self._pan_from = None
            self.canvas.setCursor(Qt.OpenHandCursor)
        if self._painting:
            self._painting = False
            self._last_xy = None
            self._update_clf_widgets()

    def _on_lasso(self, verts):
        if self.tool not in ("draw", "add", "erase"):
            return
        m = mask_from_path(verts, self.gfp.shape)
        if m.sum() < 20:
            return
        if self.tool == "draw":
            self.drawn = m
            self._set_tool("add")
        elif self.tool == "add":
            self.drawn = self.drawn | m
        else:
            self.drawn = self.drawn & ~m
        self._schedule()

    def _clear(self):
        self.drawn = np.zeros(self.gfp.shape, bool)
        self._set_tool("draw")
        self._schedule()

    def _drawn_is_auto(self) -> bool:
        return self._auto_mask is not None and np.array_equal(self.drawn, self._auto_mask)

    def _auto_outline(self, by_button: bool, near=None):
        from ..autooutline import auto_outline
        if near is None and getattr(self, "_zoom", 1.0) > 1.05:
            cx, cy = self._centre()
            near = (cy, cx)
        if self.drawn.any() and not self._drawn_is_auto() and by_button:
            if QMessageBox.question(self, "Auto outline", "Replace the outline drawn so far with "
                                    "an automatic one?") != QMessageBox.Yes:
                return
        try:
            m, seed = auto_outline(self.prep["gfp"], self.px_nm / 1000.0, near=near,
                                   width_um=float(getattr(self.params, "auto_outline_width_um", 1.6)))
        except Exception as exc:
            self.pen_note.setText(f"automatic outline failed: {exc}")
            return
        if not m.any():
            self.pen_note.setText("No cell body found here: click the cell (Centre) and try "
                                  "again, or draw the outline.")
            return
        self.drawn, self._auto_mask, self._auto_used = m, m.copy(), True
        if getattr(self, "_zoom", 1.0) < 1.05:
            self._apply_view(3.0, float(seed[1]), float(seed[0]))
        self._schedule()
        if by_button or not self.first_view:
            self._set_tool("add")
        self.pen_note.setText("Automatic outline: check it against the cell - Add / Erase to "
                              "correct it, or Clear and draw your own - then Accept.")

    # =================================================================== #
    # puncta: thresholds and classifier

    def _method_changed(self, redraw=True):
        clf = self.m_clf.isChecked()
        self.thr_box.setVisible(not clf)
        self.clf_box.setVisible(clf)
        if not clf:
            if getattr(self, "tool", "") in ("puncta", "bg"):
                self._set_tool("add" if self.drawn.any() else "draw")
            if self.showprob_cb.isChecked():
                self.showprob_cb.setChecked(False)
        self._update_clf_widgets()
        if redraw:
            self._schedule()

    def _p_moved(self):
        self.puncta_linked = False
        self._schedule()

    def _p_auto(self):
        self.puncta_linked = True
        self._schedule()

    def _u_moved(self):
        self.upper_on = self.u_sl.value() < self.g_max * (1 - 1e-6)
        self._schedule()

    def _u_off(self):
        self.u_sl.set(self.g_max)
        self._u_moved()

    def _cut_moved(self):
        self.session["cut"] = float(self.cut_sl.value())
        self._schedule()

    def _cut_default(self):
        self.cut_sl.set(0.5)
        self._cut_moved()

    def _paint_value(self):
        return {"puncta": 2, "bg": 1}.get(getattr(self, "tool", ""), 0)

    def _stamp(self, p0, p1):
        before = self.strokes.copy()
        stamp_line(self.strokes, p0, p1, int(self.brush.value()), self._paint_value())
        self.strokes_added &= before == self.strokes
        self._draw_strokes()

    def paint(self, points, value, radius=1):
        """Paint a stroke through (x, y) points (used by tests)."""
        pts = list(points)
        before = self.strokes.copy()
        for a, b in zip(pts[:1] + pts[:-1], pts):
            stamp_line(self.strokes, a, b, radius, value)
        self.strokes_added &= before == self.strokes
        self._draw_strokes()
        self._update_clf_widgets()

    def _draw_strokes(self):
        rgba = np.zeros(self.strokes.shape + (4,), np.float32)
        rgba[self.strokes == 2] = PAINT_PUNCTA
        rgba[self.strokes == 1] = PAINT_BG
        self.stroke_im.set_data(rgba)
        self.canvas.draw_idle()

    def _clear_strokes(self):
        self.strokes[:] = 0
        self.strokes_added[:] = False
        self._draw_strokes()
        self._update_clf_widgets()

    def _pending(self):
        return (self.strokes > 0) & ~self.strokes_added

    def _busy(self, on):
        from PySide6.QtWidgets import QApplication
        if on:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            QApplication.processEvents()
        else:
            QApplication.restoreOverrideCursor()

    def _train(self):
        from ..classifier import PunctaClassifier
        roi = self._current_roi()
        new = self._pending()
        c = self.session.get("clf")
        if c is None:
            if not roi.any():
                QMessageBox.warning(self, "Classifier", "Draw the outline first.")
                return
            c = PunctaClassifier(PunctaClassifier.scale_for(self.gfp, roi), cutoff=float(self.cut_sl.value()))
        if new.any():
            c.add_strokes(self.gfp, np.where(new, self.strokes, 0).astype(np.uint8), self.name)
            self.strokes_added |= new
        self.session["clf"] = c
        if not c.can_train():
            QMessageBox.warning(self, "Classifier", "Paint some puncta (yellow) and some "
                                "background (blue) first.")
            self._update_clf_widgets()
            return
        self._busy(True)
        try:
            c.train()
        finally:
            self._busy(False)
        self._prob_key = None
        self._update_clf_widgets()
        self._schedule()

    def _check(self):
        c = self.session.get("clf")
        if c is None or not c.trained:
            QMessageBox.information(self, "Check classifier", "Train the classifier first.")
            return
        if self._pending().any():
            QMessageBox.information(self, "Check classifier", "Press Train first so the newest "
                                    "strokes are included.")
            return
        self._busy(True)
        try:
            v = c.validate(cutoff=float(self.cut_sl.value()))
        except Exception as exc:
            self._busy(False)
            QMessageBox.warning(self, "Check classifier", str(exc))
            return
        self._busy(False)
        QMessageBox.information(
            self, "Check classifier",
            f"Strokes were held out whole, {v['folds']} times in turn, and predicted by a "
            f"classifier trained on the rest (cutoff {v['cutoff']:.2f}):\n\n"
            f"puncta pixels called puncta: {v['puncta_agreement_pct']:.0f}%\n"
            f"background pixels called background: {v['background_agreement_pct']:.0f}%\n"
            f"balanced agreement: {v['balanced_pct']:.0f}%\n\n"
            f"({v['puncta_strokes']} puncta and {v['background_strokes']} background strokes.) "
            f"Low puncta agreement: paint more puncta, especially dim ones, or lower the cutoff. "
            f"Low background agreement: paint more of what it wrongly calls puncta. Painting on "
            f"several images, including each genotype, makes the check more meaningful.")
        self._update_clf_widgets()

    def _update_clf_widgets(self):
        c = self.session.get("clf")
        trained = c is not None and c.trained
        pend = int(self._pending().sum())
        if c is not None:
            n = c.n_samples()
            v = c.validation if trained else None
            chk = (f"; check: puncta {v['puncta_agreement_pct']:.0f}%, background "
                   f"{v['background_agreement_pct']:.0f}%" if v and v.get("revision") == c.revision else "")
            txt = (f"Trained (version {c.revision}) on {n[2]} puncta / {n[1]} background pixels "
                   f"from {len(c.trained_on)} image(s){chk}." if trained else
                   f"{n[2]} puncta / {n[1]} background pixels painted, not trained yet.")
        else:
            txt = "Not trained: paint puncta and background, then press Train."
        if pend:
            txt += f" {pend} new pixels painted: press Train to add them."
        self.clf_status.setText(txt)
        on = self.m_clf.isChecked() and trained
        self.clfrest_btn.setVisible(on)
        self.showprob_cb.setEnabled(on)

    def _show_prob_changed(self, redraw=True):
        if self.showprob_cb.isChecked() and self._prob is not None:
            self.im.set_data(self._prob)
            self.im.set_cmap("magma")
            self.im.set_clim(0, 1)
            self.view_lbl.setText("showing: puncta probability (classifier)")
        else:
            self._view_chosen(self.view_idx)
        self.canvas.draw_idle()
        if redraw:
            self._schedule()

    def _schedule(self):
        self._timer.start(110)

    # =================================================================== #
    # overlays and numbers

    def _current_roi(self):
        if self.exclude_fn is not None and self.drawn.any():
            key = (int(self.drawn.sum()), hash(np.packbits(self.drawn).tobytes()))
            if key != self._excl_key:
                self._excl = self.exclude_fn(self.drawn)
                self._excl_key = key
            return self.drawn & ~self._excl
        self._excl = None
        return self.drawn

    def _probability(self, roi):
        c = self.session.get("clf")
        if c is None or not c.trained or not roi.any():
            return None
        ys, xs = np.nonzero(roi)
        key = (c.revision, id(c), int(roi.sum()), ys.min(), ys.max(), xs.min(), xs.max())
        if key != self._prob_key:
            self._busy(True)
            try:
                self._prob = c.probability(self.gfp, roi)
            finally:
                self._busy(False)
            self._prob_key = key
            if self.showprob_cb.isChecked():
                self._show_prob_changed(redraw=False)
        return self._prob

    def _redraw(self):
        roi = self._current_roi()
        self.roi = roi
        med, sig = roi_robust_stats(self.gfp, roi) if roi.any() else (float("nan"),) * 2
        use_clf = self.m_clf.isChecked()
        upper, n_obj = None, 0
        fg = np.zeros(self.gfp.shape, bool)
        prob, c = None, None
        if use_clf:
            prob = self._probability(roi)
            if prob is not None:
                c = self.session["clf"]
                lbl = c.segment(self.gfp, roi, self.px_nm, float(self.cut_sl.value()),
                                min_area_um2=self.params.puncta_min_area_um2,
                                smooth_px=self.params.puncta_smooth_px, prob=prob)
                fg, n_obj = lbl > 0, int(lbl.max())
        else:
            if self.puncta_linked and roi.any():
                self.p_sl.set(med + self.params.puncta_k_sigma * sig)
            thr = float(self.p_sl.value())
            fg = (self.sm_gfp > thr) & roi
            upper = float(self.u_sl.value()) if self.upper_on else None
            if upper is not None:
                fg &= self.sm_gfp <= upper
            fg = remove_small(fg, self.min_px)
            n_obj = int(ndi.label(fg)[1])
        if self._excl is not None and self._excl.any():
            from ..core import segment_puncta
            if use_clf:
                lab = (c.segment(self.gfp, roi, self.px_nm, float(self.cut_sl.value()),
                                 min_area_um2=self.params.puncta_min_area_um2,
                                 smooth_px=self.params.puncta_smooth_px, prob=prob)
                       if fg.any() else np.zeros(fg.shape, np.int32))
            else:
                lab, _ = segment_puncta(self.gfp, self.drawn, self.px_nm,
                                        k_sigma=self.params.puncta_k_sigma,
                                        min_area_um2=self.params.puncta_min_area_um2,
                                        smooth_px=self.params.puncta_smooth_px,
                                        threshold=float(self.p_sl.value()), upper=upper)
            touch = np.unique(lab[ndi.binary_dilation(self._excl) & (lab > 0)])
            keep = (lab > 0) & ~np.isin(lab, touch)
            fg = keep
            n_obj = int(np.unique(lab[keep]).size)
        for a in self._artists:
            try:
                a.remove()
            except Exception:
                pass
        self._artists = []
        if self.drawn.any():
            self._artists.append(self.ax.contour(self.drawn, levels=[0.5], colors=OUTLINE, linewidths=1.6))
        if self._excl is not None and self._excl.any():
            self._artists.append(self.ax.contour(self._excl, levels=[0.5], colors=GRANULES, linewidths=0.8))
        if fg.any():
            if self.fill_cb.isChecked() and not self.showprob_cb.isChecked():
                rgba = np.zeros(fg.shape + (4,), np.float32)
                rgba[fg] = (1.0, 0.31, 0.85, 0.42)
                self._artists.append(self.ax.imshow(rgba, interpolation="nearest"))
            self._artists.append(self.ax.contour(fg, levels=[0.5], colors=PUNCTA, linewidths=0.8))
        self.canvas.draw_idle()

        area = self.drawn.sum() * self.px_um2
        if self.drawn.any():
            how = ("automatic outline" if self._drawn_is_auto() else
                   "automatic outline, corrected" if self._auto_used else "drawn by hand")
            txt = f"Outline: {area:,.0f} µm² ({how})"
            if self._excl is not None:
                txt += (f"; gut granules left out: "
                        f"{self._excl.sum() / max(self.drawn.sum(), 1) * 100:.0f}% of it")
            self.roi_info.setText(txt)
            self.roi_info.setStyleSheet("")
        else:
            self.roi_info.setText("No outline yet.")
            self.roi_info.setStyleSheet(f"color: {tone('warn')};")
        if not roi.any():
            self.p_info.setText("")
        elif use_clf:
            cc = self.session.get("clf")
            if cc is None or not cc.trained:
                self.p_info.setText("")
            else:
                self.p_info.setText(f"<b>{n_obj}</b> punct{'um' if n_obj == 1 else 'a'} "
                                    f"(probability ≥ {self.cut_sl.value():.2f}). To correct it, "
                                    f"paint over mistakes and Train again.")
        elif sig > 0:
            thr = float(self.p_sl.value())
            k = (thr - med) / sig
            tag = "automatic" if self.puncta_linked else (
                f"automatic would be {med + self.params.puncta_k_sigma * sig:.4g}")
            ut = (f"; upper {upper:.4g}" if upper is not None else "")
            self.p_info.setText(f"<b>{n_obj}</b> punct{'um' if n_obj == 1 else 'a'} - lower "
                                f"threshold {k:.2f} SD above the outline's median ({tag}){ut}"
                                + ("" if upper is not None else "; touching puncta are split in "
                                   "the final count"))

    # =================================================================== #
    # finishing

    def _return_key(self):
        """Return accepts the image - unless a number is being typed, which it enters."""
        from PySide6.QtWidgets import QAbstractSpinBox, QApplication
        w = QApplication.focusWidget()
        if isinstance(w, (QLineEdit, QAbstractSpinBox)):
            w.clearFocus()
            self.canvas.setFocus()
            return
        self._accept()

    def _region_decision(self):
        return {"mask": self.drawn.copy(), "roi": None, "mode": "drawn"}

    def _accept(self):
        if self._timer.isActive():
            self._timer.stop()
            self._redraw()
        if not self.roi.any():
            QMessageBox.warning(self, "Outline", f"There is no outline yet. Draw it on the "
                                f"{self.sig_name} image, or Exclude the image.")
            return
        if self.slice_sl is not None and self._slice_timer.isActive():
            self._slice_timer.stop()
            self._load_slice()
        decision = {"action": "accept", **self._region_decision()}
        decision["outline_how"] = ("automatic, accepted unchanged" if self._drawn_is_auto() else
                                   "automatic, corrected by hand" if self._auto_used else
                                   "drawn by hand")
        if self.m_clf.isChecked():
            c = self.session.get("clf")
            if c is None or not c.trained:
                QMessageBox.warning(self, "Puncta", "The classifier is not trained yet. Paint "
                                    "puncta and background and press Train, or choose Threshold.")
                return
            if self._pending().any() and QMessageBox.question(
                    self, "Puncta", "Some strokes on this image have not been used for training "
                    "yet. Accept without them? (No: go back and press Train.)") != QMessageBox.Yes:
                return
            decision.update(method="classifier", classifier=c, prob_cut=float(self.cut_sl.value()),
                            puncta=None, upper=None, puncta_method="classifier")
        else:
            decision.update(puncta=None if self.puncta_linked else float(self.p_sl.value()),
                            upper=float(self.u_sl.value()) if self.upper_on else None,
                            puncta_method="threshold")
        self._finish(decision)

    def _classifier_rest(self):
        c = self.session.get("clf")
        if c is None or not c.trained:
            return
        if QMessageBox.question(
                self, "Classifier for the rest",
                f"Analyse this image and every remaining image with this classifier (version "
                f"{c.revision}, cutoff {self.cut_sl.value():.2f}), without reviewing them?\n\n"
                f"This image keeps its outline; the remaining images get the automatic "
                f"outline.") != QMessageBox.Yes:
            return
        if not self.roi.any():
            QMessageBox.warning(self, "Outline", "There is no outline yet.")
            return
        self._finish({"action": "classifier_rest", "classifier": c,
                      "prob_cut": float(self.cut_sl.value()), "puncta_method": "classifier",
                      **self._region_decision()})

    def _exclude(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Exclude image")
        v = QVBoxLayout(dlg)
        v.addWidget(QLabel(f"Leave {'this image' if self.blind else self.name} out of the results because:"))
        grp = QButtonGroup(dlg)
        reasons = ["out of focus or blurred", "damaged, dying or abnormal cell",
                   "wrong cell or tissue / cell not in the field", "saturated", "too dim",
                   "animal moved"]
        btns = []
        for i, r in enumerate(reasons):
            b = QRadioButton(r)
            b.setChecked(i == 0)
            grp.addButton(b)
            v.addWidget(b)
            btns.append((b, r))
        orow = QHBoxLayout()
        ob = QRadioButton("other:")
        grp.addButton(ob)
        oe = QLineEdit()
        oe.textEdited.connect(lambda _=None: ob.setChecked(True))
        orow.addWidget(ob)
        orow.addWidget(oe, 1)
        v.addLayout(orow)
        from PySide6.QtWidgets import QDialogButtonBox
        bb = QDialogButtonBox()
        ex = bb.addButton("Exclude", QDialogButtonBox.AcceptRole)
        ex.setDefault(True)
        bb.addButton(QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        dlg.setMinimumWidth(420)
        if dlg.exec() != QDialog.Accepted:
            return
        r = oe.text().strip() if ob.isChecked() else next((r for b, r in btns if b.isChecked()), "")
        if not r:
            return
        self._finish({"action": "skip", "reason": r})

    def _ask_stop(self):
        if QMessageBox.question(self, "Stop run", "Stop the run here? Images already accepted "
                                "are saved; the rest are not analysed.") == QMessageBox.Yes:
            self._finish({"action": "stop"})

    def closeEvent(self, e):
        if not self.finished_:
            e.ignore()
            self._ask_stop()
            return
        e.accept()

    def reject(self):                   # Escape
        self._ask_stop()

    def _finish(self, decision):
        if self.finished_:
            return
        self.finished_ = True
        try:
            self.lasso.set_active(False)
            self.close()
            self.deleteLater()
        finally:
            self.done(decision)
