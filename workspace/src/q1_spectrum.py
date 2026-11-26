"""Question 1: spike removal, saturation bound, tensor-product P-spline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import FIG, TAB
from load_data import ATTACHMENTS, load_heat
from pspline import robust_surface

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _draw(heat_id: str, time: np.ndarray, wavelength: np.ndarray, fitted: np.ndarray, out_dir: Path) -> None:
    step_t = max(1, time.size // 160)
    step_w = max(1, wavelength.size // 180)
    tt = time[::step_t]
    ww = wavelength[::step_w]
    zz = fitted[::step_t, ::step_w]
    grid_t, grid_w = np.meshgrid(tt, ww, indexing="ij")

    fig = plt.figure(figsize=(8.2, 6.2))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(grid_t, grid_w, zz, cmap="viridis", linewidth=0, antialiased=False, rcount=80, ccount=80)
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("波长 λ (nm)")
    ax.set_zlabel("强度 (W/cm²)")
    ax.set_title(f"炉次 {heat_id} 连续光谱")
    ax.view_init(elev=28, azim=-125)
    fig.tight_layout()
    fig.savefig(out_dir / f"{heat_id}_spectrum3d.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    image = ax.pcolormesh(ww, tt, zz, shading="auto", cmap="viridis")
    ax.set_xlabel("波长 λ (nm)")
    ax.set_ylabel("时间 t (s)")
    ax.set_title(f"炉次 {heat_id} 连续光谱")
    fig.colorbar(image, ax=ax, label="强度 (W/cm²)")
    fig.tight_layout()
    fig.savefig(out_dir / f"{heat_id}_spectrum2d.png", dpi=140)
    plt.close(fig)


def main() -> None:
    out_dir = FIG / "q1"
    out_dir.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    rows = []
    for heat_index, _, _ in ATTACHMENTS:
        heat = load_heat(heat_index)
        heat_id = str(heat["heat_id"])
        print(f"Q1 heat {heat_id}", flush=True)
        fit = robust_surface(
            np.asarray(heat["spectrum"], dtype=float),
            np.asarray(heat["time"], dtype=float),
            np.asarray(heat["wavelength"], dtype=float),
            n_basis_time=80,
            n_basis_wave=100,
        )
        n_obs = int(heat["spectrum"].size)
        rows.append(
            {
                "heat_index": heat_index,
                "heat_id": heat_id,
                "n_time": int(heat["spectrum"].shape[0]),
                "n_wavelength": int(heat["spectrum"].shape[1]),
                "n_spike": fit["n_spike"],
                "spike_fraction": fit["n_spike"] / n_obs,
                "n_censored": fit["n_censored"],
                "censored_fraction": fit["n_censored"] / n_obs,
                "edf": fit["edf"],
                "lambda_time": fit["lam_time"],
                "lambda_wavelength": fit["lam_wave"],
                "sigma_spatial": fit["sigma_spatial"],
                "sigma_residual": fit["sigma_residual"],
            }
        )
        _draw(heat_id, heat["time"], heat["wavelength"], fit["fitted"], out_dir)
        print(
            f"  spikes {fit['n_spike']} censored {fit['n_censored']} edf {fit['edf']:.1f}",
            flush=True,
        )
        del fit
    frame = pd.DataFrame(rows)
    frame.to_csv(TAB / "q1_spectrum_summary.csv", index=False)
    (TAB / "q1_spectrum_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
