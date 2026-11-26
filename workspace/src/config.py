"""Shared paths and locked numerical constants."""

from pathlib import Path

ROOT = Path(r"D:\Desktop\2026 APMCM Problems\数模")
CACHE = ROOT / "workspace" / "cache"
FIG = ROOT / "deliverables" / "figures"
TAB = ROOT / "deliverables" / "tables"
MODEL = ROOT / "deliverables" / "models"

DT = 0.5
SATURATION = 65535.0
# Attachment 1 has identically zero flue-gas columns. See the evaluation protocol.
MISSING_FLUE_HEATS = {1}
COMMON_GRID = None  # filled below to keep the constant explicit

def common_wavelength_grid() -> "np.ndarray":
    import numpy as np
    return np.arange(341.0, 1023.0 + 1e-9, 2.0)
