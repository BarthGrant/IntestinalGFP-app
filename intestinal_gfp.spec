# PyInstaller spec - one-folder build.
#
# Deliberately NO excludes for scipy or scikit-image submodules: both load parts of
# themselves lazily, and excluding submodules that the analysis never names directly
# produces a binary that imports fine and then fails at run time inside
# scipy.optimize / skimage.morphology.  The folder is larger; it works.

import os
block_cipher = None

a = Analysis(
    ["app.py"],
    pathex=[os.path.abspath(".")],
    binaries=[],
    datas=[("references", "references")],
    hiddenimports=[
        "intestinal_gfp", "intestinal_gfp.core", "intestinal_gfp.references",
        "intestinal_gfp.pipeline", "intestinal_gfp.batch", "intestinal_gfp.shape",
        "intestinal_gfp.refbuilder",
        # pulled in only through matplotlib's backend registry / tkinter
        "matplotlib.backends.backend_tkagg", "matplotlib.backends.backend_agg",
        # czifile reaches for these at import time
        "tifffile", "imagecodecs",
        # scipy/skimage lazy loads
        "scipy.optimize", "scipy.ndimage", "scipy.spatial.transform._rotation_groups",
        "skimage.filters", "skimage.morphology", "skimage.measure",
        "skimage.segmentation", "skimage.draw",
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
