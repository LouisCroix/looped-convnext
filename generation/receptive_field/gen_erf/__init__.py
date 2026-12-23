"""Generator adapters use the shared gradient and checkpoint utilities in erf."""
import sys
from pathlib import Path

_shared = Path(__file__).resolve().parents[3] / "recognition" / "receptive_field"
if str(_shared) not in sys.path:
    sys.path.insert(0, str(_shared))
