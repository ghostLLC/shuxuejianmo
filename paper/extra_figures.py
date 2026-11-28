"""English spectra for all ten heats, and gas flow against cumulative oxygen."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"D:\Desktop\2026 APMCM Problems\数模")
sys.path.insert(0, str(ROOT / "workspace" / "src"))

from load_data import ATTACHMENTS, load_heat
from pspline import robust_surface

OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def gas_against_oxygen() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), sharex=True)
    for index in range(1, 11):
        signal = np.load(ROOT / "workspace" / "cache" / f"q2_signal_{index:02d}.npz")
        heat = str(np.load(ROOT / "workspace" / "cache" / f"heat_{index:02d}.npz")["heat_id"])
        oxygen = np.asarray(signal["oxygen"], dtype=float)
        axes[0].plot(oxygen, signal["co2"], lw=0.8, label=heat)
        axes[1].plot(oxygen, signal["co"], lw=0.8, label=heat)
    axes[0].set_title(r"$CO_2$ flow")
    axes[1].set_title("CO flow")
    for ax in axes:
        ax.set_xlabel("Cumulative oxygen (m³)")
        ax.set_ylabel("Flow (m³/s)")
        ax.grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle("Flue-gas flow against cumulative oxygen at the same time")
    fig.tight_layout()
    fig.savefig(OUT / "gas_vs_oxygen.png", dpi=140)
    plt.close(fig)


def spectra() -> None:
    for heat_index, _, _ in ATTACHMENTS:
        heat = load_heat(heat_index)
        heat_id = str(heat["heat_id"])
        print(f"spectrum {heat_id}", flush=True)
        fit = robust_surface(
            np.asarray(heat["spectrum"], dtype=float),
            np.asarray(heat["time"], dtype=float),
            np.asarray(heat["wavelength"], dtype=float),
            n_basis_time=80,
            n_basis_wave=100,
        )
        time = np.asarray(heat["time"], dtype=float)
        wavelength = np.asarray(heat["wavelength"], dtype=float)
        fitted = fit["fitted"]
        step_t = max(1, time.size // 120)
        step_w = max(1, wavelength.size // 120)
        tt = time[::step_t]
        ww = wavelength[::step_w]
        zz = fitted[::step_t, ::step_w]
        grid_t, grid_w = np.meshgrid(tt, ww, indexing="ij")
        fig = plt.figure(figsize=(6.4, 4.8))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(grid_t, grid_w, zz, cmap="viridis", linewidth=0, antialiased=False, rcount=60, ccount=60)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Wavelength (nm)")
        ax.set_zlabel("Intensity")
        ax.set_title(f"Heat {heat_id}")
        ax.view_init(elev=28, azim=-125)
        fig.tight_layout()
        fig.savefig(OUT / f"spectrum_{heat_id}.png", dpi=120)
        plt.close(fig)
        del fit


if __name__ == "__main__":
    gas_against_oxygen()
    print("gas figure", flush=True)
    spectra()
    print("spectra done", flush=True)
