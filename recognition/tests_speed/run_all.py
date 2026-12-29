#!/usr/bin/env python
"""Runs every test file in this folder: python recognition/tests_speed/run_all.py

REFERENCE_REPO=/path/to/checkout  also compare the default path bit for bit with that checkout of the original code
SPEED_TEST_DEVICE=cuda            run test_model.py on a GPU (default: cpu)
"""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    failed = [f.name for f in sorted(Path(__file__).parent.glob("test_*.py")) if subprocess.call([sys.executable, str(f)])]
    print("FAILED: " + ", ".join(failed) if failed else "all tests passed")
    sys.exit(bool(failed))
