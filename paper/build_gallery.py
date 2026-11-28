"""Academic figures for the contest paper. Numbers come from the registered estimators."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(r"D:\Desktop\2026 APMCM Problems\数模")
sys.path.insert(0, str(ROOT / "workspace" / "src"))

from load_data import load_heat
from pspline import _fill_spikes, make_orth_basis, spatial_spike_mask, trapezoid_weights
from q2_process import _apply_mean, _fit_lookup, _generation_pairs
from q3_predict import _attach_oxygen, _leave_one_heat, _scores, prepare

OUT = ROOT / "paper" / "figures"
TAB = ROOT / "deliverables" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#1B4F72"
TEAL = "#0E6655"
RUST = "#A04000"
GOLD = "#9A7D0A"
SLATE = "#2C3E50"
PALE = "#EAF2F8"
SAND = "#FDF6E3"
MIST = "#E8F6F3"
COLORS = [
    "#1B4F72", "#148F77", "#B9770E", "#6C3483", "#922B21",
    "#1A5276", "#117A65", "#7D6608", "#4A235A", "#7B241C",
]


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#566573",
            "axes.linewidth": 0.6,
            "grid.color": "#D5D8DC",
            "grid.linewidth": 0.4,
        }
    )


def _save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(name, flush=True)


def _box(ax, x, y, w, h, text, face, edge=NAVY, size=7.4) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.08",
            facecolor=face,
            edgecolor=edge,
            linewidth=0.9,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=SLATE, linespacing=1.25)


def _arrow(ax, start, end) -> None:
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, linewidth=0.8, color=NAVY, shrinkA=2, shrinkB=2)
    )


def fig_mechanism() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.35))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    _box(ax, 0.3, 3.55, 3.3, 2.1, "Lance oxygen\n$V(t)$ cumulative\n$q(t)=V'(t)$ flow", PALE)
    _box(ax, 4.35, 3.55, 3.3, 2.1, "Mouth spectrum\n$Y(t,\\lambda)$\n2047 wavelengths", MIST)
    _box(ax, 8.4, 3.55, 3.3, 2.1, "Flue-gas analyzer\n$r_{\\mathrm{CO_2}}(t),\\ r_{\\mathrm{CO}}(t)$\nvolume flow", SAND)
    _box(ax, 2.3, 0.35, 7.4, 1.85, "Scored prediction at time $t$\nuses only frames already observed\nspike scale, penalty and similarity fixed on a prefix", "#F4F6F7", size=7.2)
    _arrow(ax, (1.95, 3.55), (4.6, 2.2))
    _arrow(ax, (6.0, 3.55), (6.0, 2.2))
    ax.annotate(
        "delay from lance flow $q(s)$ to gas $r(s+\\tau)$",
        xy=(8.55, 5.55),
        xytext=(1.9, 5.95),
        fontsize=7,
        color=RUST,
        arrowprops={"arrowstyle": "-|>", "color": RUST, "lw": 0.8, "connectionstyle": "arc3,rad=-0.15"},
        ha="left",
    )
    ax.set_title("Dual-modal acquisition and the delay that the prediction is allowed to use", color=SLATE, pad=6)
    _save(fig, "fig01_mechanism.png")


def fig_roadmap() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    _box(ax, 0.25, 3.7, 3.5, 2.2, "Question 1\nSpike rule and\ntensor-product P-spline\ncontinuous $I(t,\\lambda)$", PALE)
    _box(ax, 4.25, 3.7, 3.5, 2.2, "Question 2\nMonotone oxygen,\nHuber gas, three slopes\ndelay by $q(s)$", MIST)
    _box(ax, 8.25, 3.7, 3.5, 2.2, "Question 3\nCausal spectrum\nplus oxygen clock\nsimplex of three PLS", SAND)
    _arrow(ax, (3.75, 4.8), (4.25, 4.8))
    _arrow(ax, (7.75, 4.8), (8.25, 4.8))
    _box(
        ax,
        0.25,
        0.35,
        11.5,
        2.5,
        "Shared rules\nTen heats, $\\Delta t=0.5$ s. A score at time $t$ cannot use a later frame.\n"
        "Question 1 may use the whole heat because it is an offline surface.\n"
        "The delay intervals contain 0 s, so the oxygen covariate is $V(t)$, not $V(t-\\tau)$.",
        "#F4F6F7",
        size=7.2,
    )
    ax.set_title("Technical route from the three questions", color=SLATE, pad=6)
    _save(fig, "fig02_roadmap.png")


def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.6)
    ax.axis("off")
    _box(ax, 0.2, 4.55, 2.6, 1.6, "Causal spectrum\nshape and log mean\nprefix-fixed", PALE, size=7)
    _box(ax, 0.2, 2.45, 2.6, 1.6, "Oxygen clock\n$f(V(t))$ from\ntraining heats", MIST, size=7)
    _box(ax, 3.5, 4.7, 2.5, 1.35, "Global PLS\nall training heats", "#F5EEF8", size=7)
    _box(ax, 3.5, 3.05, 2.5, 1.35, "Group PLS\nheats 1--4 or 5--10", "#F5EEF8", size=7)
    _box(ax, 3.5, 1.4, 2.5, 1.35, "Similarity PLS\nearly-spectrum weights", "#F5EEF8", size=7)
    _box(ax, 6.7, 2.7, 2.3, 1.8, "Simplex\nweights $\\geq 0$\nsum to 1", SAND, size=7)
    _box(ax, 9.4, 2.7, 2.3, 1.8, "Nonnegative\n$\\widehat r(t)$\nleave-one-heat", PALE, size=7)
    for y0, y1 in ((5.35, 5.35), (5.2, 3.7), (5.05, 2.05), (3.35, 5.2), (3.25, 3.7), (3.15, 2.05)):
        _arrow(ax, (2.8, y0), (3.5, y1))
    _arrow(ax, (6.0, 5.35), (6.7, 3.95))
    _arrow(ax, (6.0, 3.7), (6.7, 3.6))
    _arrow(ax, (6.0, 2.05), (6.7, 3.25))
    _arrow(ax, (9.0, 3.6), (9.4, 3.6))
    ax.set_title("Leave-one-heat combination of three spectral models", color=SLATE, pad=6)
    _save(fig, "fig14_architecture.png")


def _signals() -> list[dict]:
    rows = []
    for index in range(1, 11):
        signal = np.load(ROOT / "workspace" / "cache" / f"q2_signal_{index:02d}.npz")
        heat = np.load(ROOT / "workspace" / "cache" / f"heat_{index:02d}.npz")
        rows.append(
            {
                "heat_id": str(heat["heat_id"]),
                "time": np.asarray(signal["time"], dtype=float),
                "flow": np.asarray(signal["flow"], dtype=float),
                "oxygen": np.asarray(signal["oxygen"], dtype=float),
                "oxygen_raw": np.asarray(signal["oxygen_raw"], dtype=float),
                "co2": np.asarray(signal["co2"], dtype=float),
                "co": np.asarray(signal["co"], dtype=float),
                "co2_raw": np.asarray(signal["co2_raw"], dtype=float),
                "co_raw": np.asarray(signal["co_raw"], dtype=float),
                "co2_total": np.asarray(signal["co2_total"], dtype=float),
                "co_total": np.asarray(signal["co_total"], dtype=float),
            }
        )
    return rows


def fig_raw(records: list[dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0), sharex=False)
    for record, color in zip(records, COLORS):
        heat = load_heat(int(np.where([r["heat_id"] == record["heat_id"] for r in records])[0][0]) + 1)
        time = np.asarray(heat["time"], dtype=float)
        axes[0, 0].plot(time, heat["oxygen"], color=color, lw=0.9, label=record["heat_id"])
        axes[0, 1].plot(time, heat["co2"], color=color, lw=0.8)
        axes[1, 0].plot(time, heat["co"], color=color, lw=0.8)
    frames = [len(load_heat(i)["time"]) for i in range(1, 11)]
    axes[1, 1].barh([r["heat_id"] for r in records][::-1], frames[::-1], color=COLORS[::-1], height=0.7)
    axes[0, 0].set_title("Cumulative oxygen")
    axes[0, 1].set_title(r"Raw $CO_2$ flow")
    axes[1, 0].set_title("Raw CO flow")
    axes[1, 1].set_title("Frames")
    for ax in axes.ravel()[:3]:
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.35)
    axes[0, 0].set_ylabel("m³")
    axes[0, 1].set_ylabel("m³/s")
    axes[1, 0].set_ylabel("m³/s")
    axes[1, 1].set_xlabel("Count")
    axes[0, 0].legend(frameon=False, ncol=2, fontsize=5.5, loc="upper left")
    fig.suptitle("Raw oxygen and flue gas, and the length of each heat", color=SLATE)
    fig.tight_layout()
    _save(fig, "fig03_raw.png")


def fig_spike() -> None:
    heat = load_heat(6)
    spectrum = np.asarray(heat["spectrum"], dtype=float)
    wave = np.asarray(heat["wavelength"], dtype=float)
    spike, _ = spatial_spike_mask(spectrum)
    filled = _fill_spikes(spectrum, spike)
    rows, cols = np.where(spike[:, 8:-8])
    row, col = int(rows[len(rows) // 3]), int(cols[len(cols) // 3])
    left, right = max(0, col - 18), min(wave.size, col + 19)
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.plot(wave[left:right], spectrum[row, left:right], color="#99A3A4", lw=1.3, label="recorded")
    ax.plot(wave[left:right], filled[row, left:right], color=NAVY, lw=1.4, label="chord fill at spikes")
    marked = spike[row, left:right]
    ax.scatter(wave[left:right][marked], spectrum[row, left:right][marked], s=18, color=RUST, zorder=3, label="spike")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Intensity")
    ax.set_title(f"Heat {heat['heat_id']}, frame {row}: isolated spikes against the wavelength chord")
    ax.grid(alpha=0.35)
    ax.legend(frameon=False)
    _save(fig, "fig04_spike.png")


def fig_gcv() -> None:
    heat = load_heat(3)
    spectrum = np.asarray(heat["spectrum"], dtype=float)
    wave = np.asarray(heat["wavelength"], dtype=float)
    spike, _ = spatial_spike_mask(spectrum)
    filled = _fill_spikes(spectrum, spike | (spectrum >= 65534.5))
    frame_index = int(np.argmin(spike.sum(axis=1)))
    frame = filled[frame_index]
    weights = trapezoid_weights(wave)
    basis = make_orth_basis(wave, 60, weights=weights)
    weighted = frame * np.sqrt(weights)
    rhs = weighted @ basis.orth
    y_norm = float(np.sum(weighted * weighted))
    scale = float(np.median(basis.nu[basis.nu > 1e-10]))
    lambdas, scores = [], []
    chosen = None
    for lam in np.logspace(-4.0, 6.0, 28) / scale:
        shrink = 1.0 / (1.0 + lam * basis.nu)
        alpha = rhs * shrink
        edf = float(np.sum(shrink))
        rss = max(y_norm - 2.0 * float(np.sum(rhs * alpha)) + float(np.sum(alpha * alpha)), 0.0)
        denom = 1.0 - edf / weighted.size
        if denom <= 0.05:
            continue
        gcv = rss / (weighted.size * denom * denom)
        lambdas.append(lam)
        scores.append(gcv)
        if chosen is None or gcv < chosen[0]:
            chosen = (gcv, lam, alpha)
    fitted = basis.curve(chosen[2])
    resid = frame - fitted
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.25))
    axes[0].plot(lambdas, scores, color=NAVY, lw=1.4)
    axes[0].axvline(chosen[1], color=RUST, lw=0.9, label="selected")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Penalty")
    axes[0].set_ylabel("GCV")
    axes[0].set_title("Wavelength P-spline")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.35)
    axes[1].plot(wave[::8], resid[::8], color=TEAL, lw=0.7)
    axes[1].axhline(0.0, color=SLATE, lw=0.6)
    axes[1].set_xlabel("Wavelength (nm)")
    axes[1].set_ylabel("Residual")
    axes[1].set_title(f"Heat {heat['heat_id']}, quiet frame {frame_index}")
    axes[1].grid(alpha=0.35)
    fig.suptitle("Penalty selection and the residual of the chosen fit", color=SLATE)
    fig.tight_layout()
    _save(fig, "fig05_gcv.png")
    return {"lambda": chosen[1], "gcv": chosen[0], "frame": frame_index, "heat": str(heat["heat_id"])}


def fig_signals(records: list[dict]) -> None:
    record = next(item for item in records if item["heat_id"] == "6C02060")
    panels = [
        ("Lance flow", record["time"], None, record["flow"], "m³/s"),
        ("Cumulative oxygen", record["time"], record["oxygen_raw"], record["oxygen"], "m³"),
        (r"$CO_2$ flow", record["time"], record["co2_raw"], record["co2"], "m³/s"),
        ("CO flow", record["time"], record["co_raw"], record["co"], "m³/s"),
        (r"Cumulative $CO_2$", record["time"], None, record["co2_total"], "m³"),
        ("Cumulative CO", record["time"], None, record["co_total"], "m³"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(7.4, 6.2), sharex=True)
    for ax, (title, time, raw, fit, unit) in zip(axes.ravel(), panels):
        if raw is not None:
            ax.plot(time, raw, color="#AEB6BF", lw=0.7, label="recorded")
        ax.plot(time, fit, color=NAVY, lw=1.15, label="reconstruction")
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(frameon=False, fontsize=6)
    axes[2, 0].set_xlabel("Time (s)")
    axes[2, 1].set_xlabel("Time (s)")
    fig.suptitle("Six continuous series for heat 6C02060", color=SLATE)
    fig.tight_layout()
    _save(fig, "fig08_signals.png")


def fig_relations(records: list[dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2), sharex=True)
    keys = [("co2", r"$CO_2$ flow (m³/s)"), ("co", "CO flow (m³/s)"), ("co2_total", r"Cumulative $CO_2$ (m³)"), ("co_total", "Cumulative CO (m³)")]
    for ax, (key, title) in zip(axes.ravel(), keys):
        for record, color in zip(records, COLORS):
            ax.plot(record["oxygen"], record[key], color=color, lw=0.75, label=record["heat_id"])
        ax.set_title(title)
        ax.set_xlabel("Cumulative oxygen (m³)")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(frameon=False, ncol=2, fontsize=5.2)
    fig.suptitle("Four flue-gas series against cumulative oxygen at the same time", color=SLATE)
    fig.tight_layout()
    _save(fig, "fig09_relations.png")


def fig_slopes() -> None:
    frame = pd.read_csv(TAB / "q2_stoichiometry.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=False)
    for ax, gas, title in zip(axes, ("CO2", "CO"), (r"$CO_2$", "CO")):
        part = frame[frame["gas"] == gas]
        heats = part["heat_id"].tolist()
        slopes = np.vstack([eval(text) for text in part["slopes_m3_per_m3"]])
        position = np.arange(len(heats))
        width = 0.24
        for offset, column, color, label in (
            (-width, 0, "#85929E", "early"),
            (0.0, 1, NAVY, "middle"),
            (width, 2, RUST, "late"),
        ):
            ax.bar(position + offset, slopes[:, column], width=width, color=color, label=label)
        ax.set_xticks(position)
        ax.set_xticklabels(heats, rotation=55, ha="right", fontsize=6)
        ax.set_ylabel("m³ per m³")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(frameon=False, ncol=3)
    fig.suptitle("Three stoichiometric segments on every heat", color=SLATE)
    fig.tight_layout()
    _save(fig, "fig10_slopes.png")


def delay_curves(records: list[dict]) -> dict:
    lags = np.arange(0.0, 31.0, 1.0)
    bins = ((0.0, 4.0), (4.0, 6.0), (6.0, 8.0), (8.0, 20.0))
    curves = {}
    for key in ("co2", "co"):
        for low, high in bins:
            per_heat = []
            for hold in records:
                train = [item for item in records if item is not hold]
                ratios = []
                base = None
                usable = True
                for lag in lags:
                    edges, mean = _fit_lookup(train, key, float(lag))
                    paired = _generation_pairs(hold, key, float(lag), low, high)
                    if paired is None:
                        usable = False
                        break
                    oxygen, gas = paired
                    error = gas - _apply_mean(edges, mean, oxygen)
                    mse = float(np.dot(error, error) / error.size)
                    if lag == 0.0:
                        base = mse
                    ratios.append(mse / base)
                if usable:
                    per_heat.append(np.asarray(ratios))
            label = f"{key}:{low:g}-{high:g}"
            curves[label] = {
                "n": len(per_heat),
                "ratio": np.mean(np.vstack(per_heat), axis=0) if len(per_heat) >= 4 else None,
            }
            print("delay", label, curves[label]["n"], flush=True)
    return {"lags": lags, "curves": curves}


def fig_delay_process(pack: dict) -> None:
    lags = pack["lags"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), sharey=True)
    for ax, key, title in zip(axes, ("co2", "co"), (r"$CO_2$", "CO")):
        for (low, high), color in zip(((0, 4), (4, 6), (6, 8)), (NAVY, TEAL, RUST)):
            item = pack["curves"][f"{key}:{low:g}-{high:g}"]
            if item["ratio"] is None:
                continue
            ax.plot(lags, item["ratio"], color=color, lw=1.3, label=f"{low}–{high} m³/s")
        ax.axhline(1.0, color="#AEB6BF", lw=0.6)
        ax.set_xlabel(r"Shift $\tau$ (s)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.set_xlim(0, 30)
    axes[0].set_ylabel("Mean relative squared error")
    axes[0].legend(frameon=False)
    fig.suptitle("Leave-one-heat relative error against the generation-time shift", color=SLATE)
    fig.tight_layout()
    _save(fig, "fig11_delay_process.png")


def fig_delay_result() -> None:
    table = pd.read_csv(TAB / "q2_delay_by_flow.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for ax, gas, title in zip(axes, ("CO2", "CO"), (r"$CO_2$", "CO")):
        part = table[table["gas"] == gas].reset_index(drop=True)
        position = np.arange(len(part))
        point = part["delay_s"].to_numpy(dtype=float)
        low = part["delay_low_s"].to_numpy(dtype=float)
        high = part["delay_high_s"].to_numpy(dtype=float)
        known = np.isfinite(point)
        ax.bar(position[known], (high - low)[known], bottom=low[known], color="#D4E6F1", width=0.55, label="1% band")
        ax.scatter(position[known], point[known], color=NAVY, s=22, zorder=3, label="minimum")
        for index in position[~known]:
            ax.text(index, 0.15, "n<4", ha="center", va="bottom", fontsize=7, color=RUST)
        ax.set_xticks(position)
        ax.set_xticklabels([f"{int(a)}–{int(b)}" for a, b in zip(part.flow_low, part.flow_high)])
        ax.set_xlabel("Lance flow (m³/s)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Delay (s)")
    axes[0].legend(frameon=False)
    fig.suptitle("Delay at the lance flow that generated the gas", color=SLATE)
    fig.tight_layout()
    _save(fig, "fig12_delay.png")


def fig_spike_and_delay_sensitivity(pack: dict) -> pd.DataFrame:
    rows = []
    for index in range(1, 11):
        heat = load_heat(index)
        spectrum = np.asarray(heat["spectrum"], dtype=float)
        for z_cut in (6.0, 8.0, 10.0):
            mask, _ = spatial_spike_mask(spectrum, z_cut=z_cut)
            rows.append({"heat_id": str(heat["heat_id"]), "z_cut": z_cut, "n_spike": int(mask.sum())})
    spike = pd.DataFrame(rows)
    spike.to_csv(TAB / "gallery_spike_sensitivity.csv", index=False)
    bands = []
    for label, item in pack["curves"].items():
        if item["ratio"] is None:
            continue
        ratio = item["ratio"]
        best = float(np.min(ratio))
        for tol in (0.005, 0.01, 0.02):
            tied = pack["lags"][ratio <= best * (1.0 + tol)]
            bands.append(
                {
                    "curve": label,
                    "tolerance": tol,
                    "minimum_s": float(pack["lags"][int(np.argmin(ratio))]),
                    "low_s": float(tied.min()),
                    "high_s": float(tied.max()),
                }
            )
    band = pd.DataFrame(bands)
    band.to_csv(TAB / "gallery_delay_sensitivity.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.45))
    heats = spike["heat_id"].unique()
    position = np.arange(len(heats))
    for offset, z_cut, color in ((-0.22, 6.0, "#85929E"), (0.0, 8.0, NAVY), (0.22, 10.0, RUST)):
        values = [int(spike[(spike.heat_id == heat) & (spike.z_cut == z_cut)]["n_spike"].iloc[0]) for heat in heats]
        axes[0].bar(position + offset, values, width=0.22, color=color, label=f"z={z_cut:g}")
    axes[0].set_xticks(position)
    axes[0].set_xticklabels(heats, rotation=55, ha="right", fontsize=6)
    axes[0].set_ylabel("Spike count")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].set_title("Spike rule")
    shown = band[np.isclose(band.tolerance, 0.01)]
    axes[1].hlines(np.arange(len(shown)), shown.low_s, shown.high_s, color="#AED6F1", lw=4)
    axes[1].scatter(shown.minimum_s, np.arange(len(shown)), color=NAVY, s=16, zorder=3)
    axes[1].set_yticks(np.arange(len(shown)))
    axes[1].set_yticklabels(shown.curve.str.replace("co2", "CO2").str.replace("co", "CO"), fontsize=6)
    axes[1].set_xlabel("Delay (s)")
    axes[1].set_title("1% band, minimum marked")
    axes[1].grid(axis="x", alpha=0.3)
    fig.suptitle("Spike threshold and the registered delay band", color=SLATE)
    fig.tight_layout()
    _save(fig, "fig18_robustness.png")
    return band


def fig_association() -> None:
    metrics = pd.read_csv(TAB / "q3_metrics.csv")
    spectral = pd.read_csv(TAB / "q3_spectral_only_metrics.csv")
    labels = ["Combined", "Oxygen only", "Spectrum only"]
    co2 = [
        float(metrics[(metrics.scope == "pooled") & (metrics.model == "combined")].r2_co2),
        float(metrics[(metrics.scope == "pooled") & (metrics.model == "oxygen")].r2_co2),
        float(spectral[(spectral.scope == "pooled") & (spectral.model == "combined")].r2_co2),
    ]
    co = [
        float(metrics[(metrics.scope == "pooled") & (metrics.model == "combined")].r2_co),
        float(metrics[(metrics.scope == "pooled") & (metrics.model == "oxygen")].r2_co),
        float(spectral[(spectral.scope == "pooled") & (spectral.model == "combined")].r2_co),
    ]
    fig, ax = plt.subplots(figsize=(7.1, 3.3))
    position = np.arange(3)
    ax.bar(position - 0.16, co2, width=0.32, color=NAVY, label=r"$CO_2$")
    ax.bar(position + 0.16, co, width=0.32, color=RUST, label="CO")
    ax.axhline(0.0, color=SLATE, lw=0.6)
    ax.set_xticks(position)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Pooled coefficient of determination")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("What each modality carries on the same 9518 rows")
    _save(fig, "fig13_association.png")


def fig_ablation() -> None:
    metrics = pd.read_csv(TAB / "q3_metrics.csv")
    spectral = pd.read_csv(TAB / "q3_spectral_only_metrics.csv")
    order = ["combined", "global", "group", "similarity", "oxygen"]
    names = ["Combined", "Global", "Group", "Similarity", "Oxygen only"]
    co2, co = [], []
    for name in order:
        row = metrics[(metrics.scope == "pooled") & (metrics.model == name)].iloc[0]
        co2.append(float(row.r2_co2))
        co.append(float(row.r2_co))
    spec = spectral[(spectral.scope == "pooled") & (spectral.model == "combined")].iloc[0]
    names.append("Spectrum only")
    co2.append(float(spec.r2_co2))
    co.append(float(spec.r2_co))
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    position = np.arange(len(names))
    ax.bar(position - 0.16, co2, width=0.32, color=NAVY, label=r"$CO_2$")
    ax.bar(position + 0.16, co, width=0.32, color=RUST, label="CO")
    ax.axhline(0.0, color=SLATE, lw=0.6)
    ax.set_xticks(position)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Pooled $R^2$")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Members of the combination and the two ablations")
    _save(fig, "fig17_ablation.png")


def _plot_loho(collected: list[dict]) -> None:
    for column, name, title, color in (
        (0, "fig15_co2.png", r"Leave-one-heat $CO_2$", NAVY),
        (1, "fig16_co.png", "Leave-one-heat CO", RUST),
    ):
        fig, axes = plt.subplots(2, 5, figsize=(7.6, 3.8), sharex=False)
        for ax, item in zip(axes.ravel(), collected):
            ax.plot(item["y"][:, column], color="#C5C9CE", lw=0.7)
            ax.plot(item["combined"][:, column], color=color, lw=0.8)
            ax.set_title(item["heat_id"], fontsize=7)
            ax.tick_params(labelsize=5)
            ax.grid(alpha=0.25)
        fig.suptitle(title + " after the calibration prefix", color=SLATE, fontsize=10)
        fig.tight_layout()
        _save(fig, name)


def prediction_sensitivity() -> pd.DataFrame:
    rows = []
    prepared = prepare()
    _attach_oxygen(prepared)
    started = time.perf_counter()
    heat = load_heat(8)
    from q3_predict import causal_spectra

    causal_spectra(np.asarray(heat["spectrum"], dtype=float), np.asarray(heat["wavelength"], dtype=float))
    elapsed = time.perf_counter() - started
    rows.append({"kind": "runtime", "setting": "causal_spectra_6C02060", "seconds": elapsed, "n": len(heat["time"]), "r2_co2": np.nan, "r2_co": np.nan})
    print(f"runtime {elapsed:.2f}s", flush=True)
    collected_main = None
    for components in (4, 8, 12):
        collected, _ = _leave_one_heat(prepared, True, n_components=components)
        y = np.vstack([item["y"] for item in collected])
        pred = np.vstack([item["combined"] for item in collected])
        score = _scores(y, pred)
        rows.append({"kind": "components", "setting": str(components), "seconds": np.nan, "n": score["n"], "r2_co2": score["r2_co2"], "r2_co": score["r2_co"]})
        print("components", components, score["r2_co2"], score["r2_co"], flush=True)
        if components == 8:
            collected_main = collected
    _plot_loho(collected_main)
    for fraction in (0.2, 0.4):
        alt = prepare(prefix_fraction=fraction)
        _attach_oxygen(alt)
        collected, _ = _leave_one_heat(alt, True, n_components=8)
        y = np.vstack([item["y"] for item in collected])
        pred = np.vstack([item["combined"] for item in collected])
        score = _scores(y, pred)
        rows.append({"kind": "prefix", "setting": f"{fraction:.1f}", "seconds": np.nan, "n": score["n"], "r2_co2": score["r2_co2"], "r2_co": score["r2_co"]})
        print("prefix", fraction, score["n"], score["r2_co2"], score["r2_co"], flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(TAB / "gallery_prediction_sensitivity.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.35))
    comp = frame[frame.kind == "components"]
    position = np.arange(len(comp))
    axes[0].bar(position - 0.16, comp.r2_co2, width=0.32, color=NAVY, label=r"$CO_2$")
    axes[0].bar(position + 0.16, comp.r2_co, width=0.32, color=RUST, label="CO")
    axes[0].set_xticks(position)
    axes[0].set_xticklabels([f"{int(float(v))} components" for v in comp.setting])
    axes[0].set_ylabel("Pooled $R^2$")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].set_title("PLS components")
    pref = frame[frame.kind == "prefix"]
    base = comp[comp.setting == "8"].iloc[0]
    labels = ["20%", "30%", "40%"]
    values_co2 = [float(pref[pref.setting == "0.2"].r2_co2.iloc[0]), float(base.r2_co2), float(pref[pref.setting == "0.4"].r2_co2.iloc[0])]
    values_co = [float(pref[pref.setting == "0.2"].r2_co.iloc[0]), float(base.r2_co), float(pref[pref.setting == "0.4"].r2_co.iloc[0])]
    position = np.arange(3)
    axes[1].bar(position - 0.16, values_co2, width=0.32, color=NAVY)
    axes[1].bar(position + 0.16, values_co, width=0.32, color=RUST)
    axes[1].set_xticks(position)
    axes[1].set_xticklabels(labels)
    axes[1].set_xlabel("Calibration prefix")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].set_title("Prefix length, 8 components")
    fig.suptitle("Prediction sensitivity. The registered choice is 8 components and a 30% prefix.", color=SLATE)
    fig.tight_layout()
    _save(fig, "fig19_sensitivity.png")
    return frame


def heat_table(records: list[dict]) -> None:
    rows = []
    for index, record in enumerate(records, start=1):
        heat = load_heat(index)
        wave = np.asarray(heat["wavelength"], dtype=float)
        rows.append(
            {
                "heat_id": record["heat_id"],
                "frames": int(len(heat["time"])),
                "duration_s": float(heat["time"][-1]),
                "wave_min": float(wave[0]),
                "wave_max": float(wave[-1]),
                "oxygen_end": float(np.asarray(heat["oxygen"])[-1]),
                "co2_mean": float(np.mean(heat["co2"])),
                "co_mean": float(np.mean(heat["co"])),
            }
        )
    pd.DataFrame(rows).to_csv(TAB / "gallery_heat_info.csv", index=False)


def main() -> None:
    _style()
    fig_mechanism()
    fig_roadmap()
    fig_architecture()
    records = _signals()
    heat_table(records)
    fig_raw(records)
    fig_spike()
    gcv = fig_gcv()
    pd.Series(gcv).to_json(TAB / "gallery_gcv.json")
    fig_signals(records)
    fig_relations(records)
    fig_slopes()
    pack = delay_curves(records)
    fig_delay_process(pack)
    fig_delay_result()
    fig_spike_and_delay_sensitivity(pack)
    fig_association()
    fig_ablation()
    prediction_sensitivity()
    print("gallery done", flush=True)


if __name__ == "__main__":
    main()
