"""Makes the package importable from any working directory."""
import sys
from pathlib import Path

here = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(here), str(here.parents[1] / "generation" / "receptive_field")]
