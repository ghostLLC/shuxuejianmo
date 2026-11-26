"""Load contest attachments without modifying the original xlsb files.

Each heat is cached as a float32 npz under workspace/cache. Time is defined by
the problem statement: neighboring rows are 0.5 s apart, t = 0 at sequence 1.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Desktop\2026 APMCM Problems\数模")
DATA_DIR = ROOT / "Data"
CACHE_DIR = ROOT / "workspace" / "cache"
DT = 0.5  # seconds

ATTACHMENTS = [
    (1, "Attachment 1. Heat No. 6B03205.xlsb", "6B03205"),
    (2, "Attachment 2. Heat No. 6B03206.xlsb", "6B03206"),
    (3, "Attachment 3. Heat No. 6B03270.xlsb", "6B03270"),
    (4, "Attachment 4. Heat No. 6B03271.xlsb", "6B03271"),
    (5, "Attachment 5. Heat No. 6C02057.xlsb", "6C02057"),
    (6, "Attachment 6. Heat No. 6C02058.xlsb", "6C02058"),
    (7, "Attachment 7. Heat No. 6C02059.xlsb", "6C02059"),
    (8, "Attachment 8. Heat No. 6C02060.xlsb", "6C02060"),
    (9, "Attachment 9. Heat No. 6C02107.xlsb", "6C02107"),
    (10, "Attachment 10. Heat No. 6C02108.xlsb", "6C02108"),
]


def cache_path(heat_index: int) -> Path:
    return CACHE_DIR / f"heat_{heat_index:02d}.npz"


def load_heat(heat_index: int, force: bool = False) -> dict:
    """Return one heat. Reads the xlsb only when the cache is absent."""
    path = cache_path(heat_index)
    if path.exists() and not force:
        return dict(np.load(path, allow_pickle=False))

    meta = next(item for item in ATTACHMENTS if item[0] == heat_index)
    _, filename, heat_id = meta
    frame = pd.read_excel(DATA_DIR / filename, engine="pyxlsb")
    columns = list(frame.columns)
    wavelength = np.asarray(columns[1:-3], dtype=np.float64)
    spectrum = frame.iloc[:, 1:-3].to_numpy(dtype=np.float32)
    oxygen = frame.iloc[:, -3].to_numpy(dtype=np.float64)
    co2 = frame.iloc[:, -2].to_numpy(dtype=np.float64)
    co = frame.iloc[:, -1].to_numpy(dtype=np.float64)
    sequence = frame.iloc[:, 0].to_numpy(dtype=np.float64)
    time = (sequence - sequence[0]) * DT
    payload = {
        "heat_index": np.int32(heat_index),
        "heat_id": np.array(heat_id),
        "sequence": sequence,
        "time": time,
        "wavelength": wavelength,
        "spectrum": spectrum,
        "oxygen": oxygen,
        "co2": co2,
        "co": co,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return payload


def audit_heat(heat: dict) -> dict:
    spectrum = heat["spectrum"]
    wavelength = heat["wavelength"]
    oxygen = heat["oxygen"]
    co2 = heat["co2"]
    co = heat["co"]
    sequence = heat["sequence"]
    time = heat["time"]
    d_lambda = np.diff(wavelength)
    d_oxygen = np.diff(oxygen)
    # Robust scale of temporal increments, used only as a data-quality descriptor.
    temporal_diff = np.diff(spectrum.astype(np.float64), axis=0)
    mad = np.median(np.abs(temporal_diff - np.median(temporal_diff, axis=0)), axis=0)
    sigma = 1.4826 * mad / np.sqrt(2.0)
    # A point is a spike candidate when it jumps far from both time neighbors.
    left = spectrum[1:-1] - spectrum[:-2]
    right = spectrum[1:-1] - spectrum[2:]
    spike = (np.abs(left) > 8.0 * sigma) & (np.abs(right) > 8.0 * sigma) & (np.sign(left) == np.sign(right))
    return {
        "heat_index": int(heat["heat_index"]),
        "heat_id": str(heat["heat_id"]),
        "n_time": int(spectrum.shape[0]),
        "n_wavelength": int(spectrum.shape[1]),
        "duration_s": float(time[-1] - time[0]),
        "sequence_start": float(sequence[0]),
        "sequence_end": float(sequence[-1]),
        "sequence_is_unit_step": bool(np.all(np.diff(sequence) == 1)),
        "wavelength_min": float(wavelength[0]),
        "wavelength_max": float(wavelength[-1]),
        "d_lambda_min": float(d_lambda.min()),
        "d_lambda_max": float(d_lambda.max()),
        "wavelength_strictly_increasing": bool(np.all(d_lambda > 0)),
        "spectrum_nan": int(np.isnan(spectrum).sum()),
        "spectrum_negative": int((spectrum < 0).sum()),
        "spectrum_min": float(np.min(spectrum)),
        "spectrum_max": float(np.max(spectrum)),
        "spectrum_median": float(np.median(spectrum)),
        "spike_candidate_count": int(spike.sum()),
        "spike_candidate_fraction": float(spike.mean()),
        "sigma_time_median": float(np.median(sigma)),
        "oxygen_min": float(np.min(oxygen)),
        "oxygen_max": float(np.max(oxygen)),
        "oxygen_negative_increments": int((d_oxygen < -1e-8).sum()),
        "oxygen_negative_increment_mass": float((-d_oxygen[d_oxygen < 0]).sum()) if np.any(d_oxygen < 0) else 0.0,
        "oxygen_zero_increments": int(np.sum(np.abs(d_oxygen) <= 1e-8)),
        "co2_min": float(np.min(co2)),
        "co2_max": float(np.max(co2)),
        "co2_negative": int(np.sum(co2 < 0)),
        "co_min": float(np.min(co)),
        "co_max": float(np.max(co)),
        "co_negative": int(np.sum(co < 0)),
        "co2_nan": int(np.isnan(co2).sum()),
        "co_nan": int(np.isnan(co).sum()),
        "oxygen_nan": int(np.isnan(oxygen).sum()),
    }


def main() -> None:
    rows = []
    for heat_index, _, _ in ATTACHMENTS:
        print(f"loading heat {heat_index}", flush=True)
        heat = load_heat(heat_index)
        summary = audit_heat(heat)
        rows.append(summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    out = ROOT / "management" / "data_audit.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
