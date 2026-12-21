# PyInstaller spec - one-folder build of IntestinalGFP 2.
#
# Deliberately NO excludes for scipy or scikit-image submodules: both load parts of
# themselves lazily, and excluding submodules that the analysis never names directly
# produces a binary that imports fine and then fails at run time inside
# scipy.optimize / skimage.morphology.  The folder is larger; it works.

import os
import re
import sys
block_cipher = None

with open(os.path.join('intestinal_gfp', '__init__.py')) as _fh:
    VERSION = re.search(r'__version__\s*=\s*"([^"]+)"', _fh.read()).group(1)

extra_binaries, extra_datas, extra_hidden = [], [], []
# the window icon (the .app and .exe icons are set below) and the built-in reference sets
extra_datas += [(os.path.join("icons", "icon_256.png"), "icons"),
                (os.path.join("references", "*.json"), "references")]
try:
    from PyInstaller.utils.hooks import collect_data_files
    import certifi  # noqa: F401
    extra_datas += collect_data_files("certifi")
except ImportError:
    pass

a = Analysis(
    ["app.py"],
    pathex=[os.path.abspath(".")],
    binaries=extra_binaries,
    datas=extra_datas,
    hiddenimports=extra_hidden + [
        "intestinal_gfp", "intestinal_gfp.core", "intestinal_gfp.spectral",
        "intestinal_gfp.spectra", "intestinal_gfp.references", "intestinal_gfp.autofluor",
        "intestinal_gfp.units", "intestinal_gfp.pipeline", "intestinal_gfp.batch",
        "intestinal_gfp.shape", "intestinal_gfp.review", "intestinal_gfp.classifier",
        "intestinal_gfp.report", "intestinal_gfp.presets", "intestinal_gfp.params",
        "intestinal_gfp.figures", "intestinal_gfp.checks", "intestinal_gfp.autooutline",
        "intestinal_gfp.methods", "intestinal_gfp.update", "intestinal_gfp.colours",
        "intestinal_gfp.fiji_rois", "intestinal_gfp.qtui.refbuilder", "matplotlib.patches",
        "intestinal_gfp.qtui", "intestinal_gfp.qtui.common", "intestinal_gfp.qtui.main_window",
        "intestinal_gfp.qtui.review", "gfpstats", "gfpstats.data", "gfpstats.stats",
        "gfpstats.plot", "gfpstats.statsapp", "gfpstats.qt_stats", "certifi", "czifile",
        "matplotlib.backends.backend_qtagg", "PySide6.QtCore", "PySide6.QtGui",
        "PySide6.QtWidgets", "matplotlib.backends.backend_agg",
        "matplotlib.backends.backend_pdf", "matplotlib.backends.backend_svg",
        "tifffile", "imagecodecs",
        "scipy.fft", "scipy.optimize", "scipy.ndimage", "scipy.stats", "scipy.special",
        "scipy.spatial.transform._rotation_groups",
        "skimage.filters", "skimage.morphology", "skimage.measure",
        "skimage.segmentation", "skimage.draw", "skimage.feature", "skimage.registration",
        "sklearn", "sklearn.ensemble", "sklearn.ensemble._forest", "sklearn.tree",
        "sklearn.tree._utils", "sklearn.utils._typedefs",
        "sklearn.utils._sorting", "sklearn.utils._vector_sentinel",
        "sklearn.neighbors._partition_nodes", "joblib",
    ],
    hookspath=[],
    runtime_hooks=[],
    excludes=["PyQt5", "PyQt6", "PySide2", "IPython", "jupyter", "tkinter",
              "notebook", "pytest", "sphinx", "pandas.tests"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="IntestinalGFP",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,          # GUI app; --cli still works from a terminal
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join("icons", "intestinalgfp.ico") if sys.platform.startswith("win") else None,
)
coll = COLLECT(
    exe, a.binaries, a.zipfiles, a.datas,
    strip=False, upx=False, upx_exclude=[], name="IntestinalGFP",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="IntestinalGFP.app",
        bundle_identifier="edu.rutgers.grantlab.intestinalgfp",
        icon=os.path.join("icons", "intestinalgfp.icns"),
        version=VERSION,
        info_plist={
            "CFBundleName": "IntestinalGFP",
            "CFBundleDisplayName": "IntestinalGFP",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
        },
    )
