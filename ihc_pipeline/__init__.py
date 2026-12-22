"""IHC tissue segmentation, nucleus segmentation, and WSI counting pipeline."""
import os
from pathlib import Path

# Keep library-generated settings alongside this project.
os.environ.setdefault('YOLO_CONFIG_DIR', str(Path(__file__).resolve().parents[1] / '.ultralytics'))
