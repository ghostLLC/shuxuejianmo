"""English figures for the contest paper. Does not overwrite deliverables/."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"D:\Desktop\2026 APMCM Problems\数模")
sys.path.insert(0, str(ROOT / "workspace" / "src"))

from load_data import load_heat
from pspline import robust_surface
from q3_predict import _attach_oxygen, _leave_one_heat, prepare

OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def delay_figure() -> None:
    table = pd.read_csv(ROOT / "deliverables" / "tables" / "q2_delay_by_flow.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    for ax, gas_name, title in zip(axes, ("CO2", "CO"), (r"$CO_2$", "CO")):
        part = table[table["gas"] == gas_name]
        labels = [f"{int(row.flow_low)}–{int(row.flow_high)}" for row in part.itertuples()]
        position = np.arange(len(part))
        low = part["delay_low_s"].to_numpy(dtype=float)
        high = part["delay_high_s"].to_numpy(dtype=float)
        point = part["delay_s"].to_numpy(dtype=float)
        known = np.isfinite(point)
        ax.bar(position[known], (high - low)[known], bottom=low[known], color="#bfd7ea", label="1% interval")
        ax.scatter(position[known], point[known], color="#1f4e79", zorder=3, label="minimum")
        for index in position[~known]:
            ax.text(index, 0.35, "too few\nheats", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(position)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Lance flow (m³/s)")
        ax.set_ylabel(r"Delay $\tau$ (s)")
        ax.set_title(title)
        ax.set_ylim(0, 8)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Flue-gas delay by lance flow at the generation time")
    fig.tight_layout()
    fig.savefig(OUT / "delay_vs_flow.png", dpi=150)
    plt.close(fig)


def signal_figure() -> None:
    signal = np.load(ROOT / "workspace" / "cache" / "q2_signal_08.npz")
    time = signal["time"]
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 8.2), sharex=True)
    series = [
        (axes[0, 0], signal["flow"], "Lance flow", "m³/s"),
        (axes[0, 1], signal["oxygen"], "Cumulative oxygen", "m³"),
        (axes[1, 0], signal["co2"], r"$CO_2$ flow", "m³/s"),
        (axes[1, 1], signal["co"], "CO flow", "m³/s"),
        (axes[2, 0], signal["co2_total"], r"Cumulative $CO_2$", "m³"),
        (axes[2, 1], signal["co_total"], "Cumulative CO", "m³"),
    ]
    for ax, values, title, unit in series:
        ax.plot(time, values, color="#1f4e79", lw=1.1)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(alpha=0.25)
    axes[2, 0].set_xlabel("Time (s)")
    axes[2, 1].set_xlabel("Time (s)")
    fig.suptitle("Heat 6C02060")
    fig.tight_layout()
    fig.savefig(OUT / "signals_6C02060.png", dpi=140)
    plt.close(fig)


def spectrum_figure() -> None:
    heat = load_heat(2)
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
    step_t = max(1, time.size // 160)
    step_w = max(1, wavelength.size // 180)
    tt = time[::step_t]
    ww = wavelength[::step_w]
    zz = fitted[::step_t, ::step_w]
    grid_t, grid_w = np.meshgrid(tt, ww, indexing="ij")
    fig = plt.figure(figsize=(8.2, 6.2))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(grid_t, grid_w, zz, cmap="viridis", linewidth=0, antialiased=False, rcount=80, ccount=80)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Wavelength (nm)")
    ax.set_zlabel("Intensity (W/cm²)")
    ax.set_title("Continuous spectrum, heat 6B03206")
    ax.view_init(elev=28, azim=-125)
    fig.tight_layout()
    fig.savefig(OUT / "spectrum_6B03206.png", dpi=140)
    plt.close(fig)


def prediction_figures() -> None:
    prepared = prepare()
    _attach_oxygen(prepared)
    collected, _ = _leave_one_heat(prepared, True)
    for column, title, filename, color in (
        (0, r"Leave-one-heat $CO_2$ flow", "loho_co2.png", "#b45309"),
        (1, "Leave-one-heat CO flow", "loho_co.png", "#1d4e89"),
    ):
        fig, axes = plt.subplots(2, 5, figsize=(14, 6.2))
        for ax, item in zip(axes.ravel(), collected):
            ax.plot(item["y"][:, column], color="#9ca3af", lw=1.0, label="measured")
            ax.plot(item["combined"][:, column], color=color, lw=1.0, label="predicted")
            ax.set_title(item["heat_id"])
            ax.grid(alpha=0.2)
        axes[0, 0].legend(frameon=False, fontsize=8)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(OUT / filename, dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    delay_figure()
    print("delay", flush=True)
    signal_figure()
    print("signals", flush=True)
    spectrum_figure()
    print("spectrum", flush=True)
    prediction_figures()
    print("predictions", flush=True)
