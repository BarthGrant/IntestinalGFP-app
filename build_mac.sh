#!/usr/bin/env bash
# Build the Mac one-folder app.  Run from this directory:  bash build_mac.sh
set -euo pipefail

PY="${PYTHON:-python3}"

echo "== checking interpreter =="
"$PY" - <<'EOF'
import sys, sysconfig, os
v = sys.version_info
prefix = sysconfig.get_config_var("prefix") or ""
print(f"interpreter : {sys.executable}")
print(f"version     : {v.major}.{v.minor}.{v.micro}")

fail = []
if (v.major, v.minor) < (3, 10):
    fail.append(f"Python {v.major}.{v.minor} is too old; use 3.11 or newer.")
if prefix.startswith("/System/Library") or sys.executable.startswith("/usr/bin/python"):
    fail.append(
        "This is Apple's system Python (3.9 in /System/Library). It ships a Tk that "
        "crashes under PyInstaller and cannot be used to build this app.\n"
        "        Install a python.org interpreter (https://www.python.org/downloads/macos/) "
        "or 'brew install python-tk', then re-run with:\n"
        "            PYTHON=/usr/local/bin/python3 bash build_mac.sh")
try:
    import tkinter
    tkv = float(tkinter.TkVersion)
    print(f"Tk          : {tkv}")
    if tkv < 8.6:
        fail.append(f"Tk {tkv} is too old; Tk 8.6 or newer is required.")
except Exception as exc:
    fail.append(f"tkinter is not available in this interpreter ({exc}). "
                "Install python.org Python or 'brew install python-tk'.")

if fail:
    print("\nERROR:")
    for f in fail:
        print("  - " + f)
    raise SystemExit(1)
print("interpreter OK")
EOF

echo "== installing dependencies =="
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r requirements.txt pyinstaller

echo "== verifying the analysis imports and the CLI responds =="
"$PY" -c "import intestinal_gfp, intestinal_gfp.pipeline, intestinal_gfp.shape; print('import OK', intestinal_gfp.__version__)"
"$PY" app.py --list-references --references references || true

echo "== building =="
rm -rf build dist
"$PY" -m PyInstaller --clean --noconfirm intestinal_gfp.spec

echo "== startup and self-test on the built app =="
APP="dist/IntestinalGFP.app"
BIN="$APP/Contents/MacOS/IntestinalGFP"
if [ ! -x "$BIN" ]; then
  echo "ERROR: $APP was not produced" >&2
  exit 1
fi
if "$BIN" --list-references --references "$APP/Contents/Resources/references" \
   && "$BIN" --selftest; then
  echo "built app starts, finds its built-in reference sets, and passes the self-test"
else
  echo "ERROR: the built app failed its startup or self-test" >&2
  exit 1
fi
# the bare folder PyInstaller leaves beside the .app is not needed
rm -rf dist/IntestinalGFP

echo
echo "Done.  The app is dist/IntestinalGFP.app - drag it to Applications if you like."
echo "On first launch it asks where to keep reference sets and copies the built-in"
echo "MIG-14::GFP set there."
