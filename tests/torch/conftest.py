"""PyTorch tests (see tests/conftest.py). The shared synthetic panels live one level up."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
