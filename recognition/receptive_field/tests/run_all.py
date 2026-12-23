#!/usr/bin/env python
"""Runs every test file in this folder: python tests/run_all.py"""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    failed = [f.name for f in sorted(Path(__file__).parent.glob("test_*.py")) if subprocess.call([sys.executable, str(f)])]
    print("FAILED: " + ", ".join(failed) if failed else "all tests passed")
    sys.exit(bool(failed))
