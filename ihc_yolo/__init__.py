"""IHC patch nucleus instance segmentation and per-nucleus DAB measurement."""
from pathlib import Path


ROOT = Path(__file__).resolve().parent
THRESHOLDS = ROOT / 'dab_thresholds.json'
