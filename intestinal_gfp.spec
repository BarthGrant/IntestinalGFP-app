# PyInstaller spec - one-folder build.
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

a = Analysis(
    ["app.py"],
    pathex=[os.path.abspath(".")],
    binaries=[],
    datas=[("references", "references")],
    hiddenimports=[
        "intestinal_gfp", "intestinal_gfp.core", "intestinal_gfp.references",
        "intestinal_gfp.pipeline", "intestinal_gfp.batch", "intestinal_gfp.shape",
        "intestinal_gfp.refbuilder", "intestinal_gfp.review",
        # pulled in only through matplotlib's backend registry / tkinter
        "matplotlib.backends.backend_tkagg", "matplotlib.backends.backend_agg",
        # czifile reaches for these at import time
        "tifffile", "imagecodecs",
        # scipy/skimage lazy loads
        "scipy.optimize", "scipy.ndimage", "scipy.spatial.transform._rotation_groups",
        "skimage.filters", "skimage.morphology", "skimage.measure",
        "skimage.segmentation", "skimage.draw", "skimage.feature",
        # the trainable puncta classifier (v1.4.0)
        "intestinal_gfp.classifier", "sklearn", "sklearn.ensemble",
        "sklearn.ensemble._forest", "sklearn.tree", "sklearn.tree._utils",
        "sklearn.utils._typedefs", "sklearn.utils._heap", "sklearn.utils._sorting",
        "sklearn.utils._vector_sentinel", "sklearn.neighbors._partition_nodes",
        "joblib",
        # v1.5.0: band conversion, autofluorescence sources, report, presets, Stats window
        "intestinal_gfp.spectra", "intestinal_gfp.autofluor", "intestinal_gfp.report",
        "intestinal_gfp.presets", "gfpstats", "gfpstats.data", "gfpstats.stats",
        "gfpstats.plot", "gfpstats.statsapp", "scipy.stats", "scipy.special",
        "matplotlib.backends.backend_pdf", "matplotlib.backends.backend_svg",
    ],
    hookspath=[],
    runtime_hooks=[],
    excludes=["PyQt5", "PyQt6", "PySide2", "PySide6", "IPython", "jupyter",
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
)
coll = COLLECT(
    exe, a.binaries, a.zipfiles, a.datas,
    strip=False, upx=False, upx_exclude=[], name="IntestinalGFP",
)

# On macOS wrap the folder in a proper .app bundle.  Without it the build is a bare
# Unix executable, which Finder opens by launching Terminal; console=False above only
# takes effect inside a bundle.
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="IntestinalGFP.app",
        bundle_identifier="edu.rutgers.grantlab.intestinalgfp",
        version=VERSION,
        info_plist={
            "CFBundleName": "IntestinalGFP",
            "CFBundleDisplayName": "Intestinal GFP analyser",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
        },
    )
