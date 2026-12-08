"""Central configuration for endoscopic reconstruction."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_ROOT = PROJECT_ROOT.parent / "0-data"

ESS_IO_PATH = DATA_ROOT / "ESS-IO"

OUTPUT_ROOT = PROJECT_ROOT / "outputs"

# Endoscopic field-of-view parameters (pixels)
FOV_CENTER = (980, 555)
FOV_RADIUS = 465
FOV_MARGIN = 60