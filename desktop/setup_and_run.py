#!/usr/bin/env python3
"""
setup_and_run.py
----------------
Bootstrap helper.  Run this once to:
  1. Print the project structure
  2. Verify all source files are present
  3. Check installed dependencies
  4. Launch main.py

Usage:
    python setup_and_run.py
    python setup_and_run.py /path/to/image.jpg    # auto-load on start
"""

import importlib
import os
import sys
import subprocess
from pathlib import Path

REQUIRED_FILES = [
    "main.py",
    "hand_tracker.py",
    "gesture_engine.py",
    "editor.py",
    "requirements.txt",
]

REQUIRED_PACKAGES = {
    "cv2":       "opencv-python",
    "mediapipe": "mediapipe",
    "numpy":     "numpy",
}

def check_files(base: Path) -> bool:
    ok = True
    print("\n📁  Project structure:")
    for f in REQUIRED_FILES:
        path = base / f
        status = "✅" if path.exists() else "❌ MISSING"
        print(f"   {status}  {f}")
        if not path.exists():
            ok = False
    return ok

def check_packages() -> bool:
    ok = True
    print("\n📦  Dependency check:")
    for module, pkg in REQUIRED_PACKAGES.items():
        try:
            importlib.import_module(module)
            print(f"   ✅  {pkg}")
        except ImportError:
            print(f"   ❌  {pkg}  ← run: pip install {pkg}")
            ok = False
    return ok

def main():
    base = Path(__file__).parent

    print("=" * 55)
    print("  Gesture-Controlled Photo Editor – Setup Check")
    print("=" * 55)

    files_ok   = check_files(base)
    pkgs_ok    = check_packages()

    if not files_ok:
        print("\n[ERROR] Missing source files.  Re-generate them.")
        sys.exit(1)

    if not pkgs_ok:
        print("\n[INFO] Installing missing packages…")
        req = base / "requirements.txt"
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(req)])

    print("\n✅  All checks passed.  Launching editor…\n")
    os.chdir(base)

    args = [sys.executable, str(base / "main.py")] + sys.argv[1:]
    os.execv(sys.executable, args)

if __name__ == "__main__":
    main()
