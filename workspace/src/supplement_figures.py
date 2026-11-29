"""English supplement figures requested for the deliverable gallery.

The delay curve is the same leave-one-heat relative error as q2_process.
The spectrum panels are one frame of the Question 1 tensor-product surface.
No registered estimate is changed.
"""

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

from config import CACHE, FIG, TAB
from load_data import load_heat
from pspline import (
    SATURATION_LEVEL,
    _fill_spikes,
    long_saturation_mask,
    make_orth_basis,
    robust_surface,
    select_penalty_1d,
    spatial_spike_mask,
    trapezoid_weights,
)
from q2_process import _apply_mean, _fit_lookup, _generation_pairs, _piecewise_design, _slopes_from_coef

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

NAVY = "#1B4F72"
TEAL = "#148F77"
RUST = "#A04000"
SLATE = "#2C3E50"
GOLD = "#B7950B"


def _signals() -> list[dict]:
    rows = []
    for index in range(1, 11):
        signal = np.load(CACHE / f"q2_signal_{index:02d}.npz")
        heat = np.load(CACHE / f"heat_{index:02d}.npz")
        rows.append(
            {
                "heat_id": str(heat["heat_id"]),
                "time": np.asarray(signal["time"], dtype=float),
                "flow": np.asarray(signal["flow"], dtype=float),
                "oxygen": np.asarray(signal["oxygen"], dtype=float),
                "co2": np.asarray(signal["co2"], dtype=float),
                "co": np.asarray(signal["co"], dtype=float),
                "co2_total": np.asarray(signal["co2_total"], dtype=float),
                "co_total": np.asarray(signal["co_total"], dtype=float),
            }
        )
    return rows


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(path, flush=True)


def _heat_masks(heat_index: int) -> dict:
    heat = load_heat(heat_index)
    spectrum = np.asarray(heat["spectrum"], dtype=float)
    spike, _ = spatial_spike_mask(spectrum)
    censored = long_saturation_mask(spectrum)
    spike = spike & ~censored
    summary = pd.read_csv(TAB / "q1_spectrum_summary.csv")
    row = summary[summary.heat_id == str(heat["heat_id"])].iloc[0]
    if int(spike.sum()) != int(row.n_spike) or int(censored.sum()) != int(row.n_censored):
        raise RuntimeError(f"spike or censor mask drifted for {heat['heat_id']}")
    return {
        "heat_index": heat_index,
        "heat_id": str(heat["heat_id"]),
        "time": np.asarray(heat["time"], dtype=float),
        "wavelength": np.asarray(heat["wavelength"], dtype=float),
        "spectrum": spectrum,
        "spike": spike,
        "censored": censored,
    }


def _frame_curve(y: np.ndarray, wave: np.ndarray, missing: np.ndarray, censored: np.ndarray) -> np.ndarray:
    """Wavelength P-spline for one frame, using the Question 1 fill and ceiling rules."""
    weights = trapezoid_weights(wave)
    basis = make_orth_basis(wave, 100, weights=weights)
    work = _fill_spikes(y[None, :], missing[None, :])[0]
    fitted = work
    for _ in range(6):
        weighted = work * np.sqrt(weights)
        lam, alpha, _edf = select_penalty_1d(
            basis.orth.T @ weighted,
            float(np.dot(weighted, weighted)),
            basis.nu,
            y.size,
        )
        del lam
        fitted = basis.curve(alpha)
        work = np.array(y, dtype=float, copy=True)
        work[missing] = fitted[missing]
    reported = np.array(fitted, copy=True)
    reported[censored] = np.maximum(reported[censored], SATURATION_LEVEL)
    return reported


def _span_edges(wave: np.ndarray, start: int, end: int) -> tuple[float, float]:
    left = float(wave[start] if start == 0 else 0.5 * (wave[start - 1] + wave[start]))
    right = float(wave[end - 1] if end == wave.size else 0.5 * (wave[end - 1] + wave[end]))
    return left, right


def _window(center: int, n: int, half: int) -> tuple[int, int]:
    left = max(0, center - half)
    right = min(n, center + half + 1)
    if right - left < 2 * half:
        if left == 0:
            right = min(n, 2 * half + 1)
        else:
            left = max(0, right - (2 * half + 1))
    return left, right


def _best_spike_frame(pack: dict) -> dict | None:
    spectrum = pack["spectrum"]
    spike = pack["spike"]
    censored = pack["censored"]
    best = None
    for row in range(spectrum.shape[0]):
        if int(censored[row].sum()) > 0:
            continue
        cols = np.flatnonzero(spike[row])
        if cols.size < 2 or cols.size > 8:
            continue
        resid = spectrum[row, 1:-1] - 0.5 * (spectrum[row, :-2] + spectrum[row, 2:])
        peak = int(cols[np.argmax(np.abs(resid[cols - 1]))])
        score = float(np.abs(resid[peak - 1]))
        if best is None or score > best["score"]:
            best = {"row": row, "peak": peak, "score": score}
    return best


def _best_plateau_frame(pack: dict) -> dict | None:
    spectrum = pack["spectrum"]
    censored = pack["censored"]
    best = None
    for row in range(spectrum.shape[0]):
        sat = censored[row]
        if not np.any(sat):
            continue
        padded = np.diff(np.concatenate([[False], sat, [False]]).astype(np.int8))
        starts = np.flatnonzero(padded == 1)
        ends = np.flatnonzero(padded == -1)
        for start, end in zip(starts, ends):
            length = int(end - start)
            if length < 10 or length > 40:
                continue
            left = max(0, int(start) - 15)
            right = min(sat.size, int(end) + 15)
            context = np.concatenate([spectrum[row, left:start], spectrum[row, end:right]])
            if context.size < 8:
                continue
            contrast = float(np.median(spectrum[row, start:end]) - np.median(context))
            if contrast < 8000:
                continue
            score = contrast / (1.0 + abs(length - 18))
            if best is None or score > best["score"]:
                best = {"row": row, "start": int(start), "end": int(end), "length": length, "score": score}
    return best


def fig_spectrum_cleanup() -> dict:
    chosen = {}
    for kind, finder in (("spike", _best_spike_frame), ("plateau", _best_plateau_frame)):
        winner = None
        for index in range(1, 11):
            pack = _heat_masks(index)
            found = finder(pack)
            if found is None:
                continue
            found["pack"] = pack
            if winner is None or found["score"] > winner["score"]:
                winner = found
            print(f"scan {kind} {pack['heat_id']} {found['score']:.1f}", flush=True)
        if winner is None:
            raise RuntimeError(f"no {kind} frame")
        chosen[kind] = winner
        print(f"use {kind} {winner['pack']['heat_id']} row {winner['row']}", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5))
    notes = {}
    for ax, kind, title in (
        (axes[0], "spike", "Isolated spikes"),
        (axes[1], "plateau", "Saturation plateau"),
    ):
        item = chosen[kind]
        pack = item["pack"]
        wave = pack["wavelength"]
        row = item["row"]
        if kind == "spike":
            print(f"fit surface {pack['heat_id']}", flush=True)
            fit = robust_surface(pack["spectrum"], pack["time"], wave, n_basis_time=80, n_basis_wave=100)
            if int(fit["n_spike"]) != int(pack["spike"].sum()) or int(fit["n_censored"]) != int(pack["censored"].sum()):
                raise RuntimeError("surface counts drifted")
            curve = fit["fitted"][row]
            method = "tensor-product surface at this frame"
        else:
            missing = pack["spike"][row] | pack["censored"][row]
            curve = _frame_curve(pack["spectrum"][row], wave, missing, pack["censored"][row])
            method = "one-frame wavelength P-spline, six fills, ceiling on censored runs"
        if kind == "spike":
            left, right = _window(item["peak"], wave.size, 24)
        else:
            mid = (item["start"] + item["end"]) // 2
            left, right = _window(mid, wave.size, max(24, item["length"] // 2 + 18))
        xx = wave[left:right]
        recorded = pack["spectrum"][row, left:right]
        reconstructed = curve[left:right]
        spike = pack["spike"][row, left:right]
        censored = pack["censored"][row, left:right]
        kept = ~spike & ~censored
        if kept.any():
            rel = float(np.median(np.abs(recorded[kept] - reconstructed[kept])) / (np.median(recorded[kept]) + 1.0))
        else:
            rel = 1.0
        if kind == "plateau" and (not np.any(censored) or float(np.min(reconstructed[censored])) < SATURATION_LEVEL - 1e-6):
            raise RuntimeError("plateau reconstruction is below the ceiling")
        print(f"  {kind} shoulder relative error {rel:.4f}", flush=True)
        labeled = False
        if kind == "plateau":
            start = max(item["start"], left)
            end = min(item["end"], right)
            lo, hi = _span_edges(wave, start, end)
            ax.axvspan(lo, hi, color="#D5D8DC", zorder=0, label="Censored plateau")
            labeled = True
        ax.plot(xx, recorded, color="#95A5A6", lw=1.15, marker="o", ms=2.4, label="Recorded")
        ax.plot(xx, reconstructed, color=NAVY, lw=1.6, label="Reconstruction", zorder=3)
        if np.any(spike):
            ax.scatter(xx[spike], recorded[spike], s=28, color=RUST, zorder=4, label="Spike")
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Intensity (W/cm²)")
        ax.grid(alpha=0.3)
        clock = float(pack["time"][row])
        source = "Tensor-product surface" if kind == "spike" else "Frame wavelength P-spline"
        ax.set_title(f"{title}\n{source}, heat {pack['heat_id']}, t = {clock:.1f} s")
        notes[kind] = {
            "heat_id": pack["heat_id"],
            "time_s": clock,
            "frame": int(row),
            "wavelength_nm": [float(xx[0]), float(xx[-1])],
            "n_spike_in_window": int(spike.sum()),
            "n_censored_in_window": int(censored.sum()),
            "shoulder_relative_error": rel,
            "reconstruction": method,
            "shaded": labeled,
        }
    handles, labels = [], []
    for ax in axes:
        got_handles, got_labels = ax.get_legend_handles_labels()
        for handle, label in zip(got_handles, got_labels):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    fig.legend(handles, labels, frameon=False, ncol=4, loc="lower center")
    fig.suptitle(
        "Local spectra with the Question 1 masks. Left is the published surface. Right refits that frame only.",
        color=SLATE,
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.92))
    _save(fig, FIG / "q1" / "spectrum_cleanup_compare.png")
    return notes


def delay_curves(records: list[dict]) -> pd.DataFrame:
    lags = np.arange(0.0, 31.0, 1.0)
    bins = ((0.0, 4.0), (4.0, 6.0), (6.0, 8.0), (8.0, 20.0))
    published = pd.read_csv(TAB / "q2_delay_by_flow.csv")
    rows = []
    for key, gas_name in (("co2", "CO2"), ("co", "CO")):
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
            official = published[
                (published.gas == gas_name) & np.isclose(published.flow_low, low) & np.isclose(published.flow_high, high)
            ].iloc[0]
            if len(per_heat) < 4:
                if official.status != "too few heats" or int(official.n_heats) != len(per_heat):
                    raise RuntimeError(f"delay sample count drifted for {gas_name} {low}-{high}")
                print(f"delay {gas_name} {low:g}-{high:g} omitted, heats {len(per_heat)}", flush=True)
                continue
            ratio = np.mean(np.vstack(per_heat), axis=0)
            order = int(np.argmin(ratio))
            if not np.isclose(ratio[15], official.mse_ratio_15s) or not np.isclose(ratio[30], official.mse_ratio_30s):
                raise RuntimeError(f"delay curve does not match the registered table for {gas_name} {low}-{high}")
            if not np.isclose(lags[order], official.delay_s):
                raise RuntimeError(f"delay minimum moved for {gas_name} {low}-{high}")
            for tau, value in zip(lags, ratio):
                rows.append(
                    {
                        "gas": gas_name,
                        "flow_low": low,
                        "flow_high": high,
                        "n_heats": len(per_heat),
                        "tau_s": float(tau),
                        "mean_relative_mse": float(value),
                    }
                )
            print(f"delay {gas_name} {low:g}-{high:g} min {lags[order]:.0f}s heats {len(per_heat)}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(TAB / "q2_delay_loss_curve.csv", index=False)
    return frame


def fig_delay(frame: pd.DataFrame) -> None:
    colors = {(0.0, 4.0): NAVY, (4.0, 6.0): TEAL, (6.0, 8.0): RUST}
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.8), sharey=True)
    for ax, gas_name, title in zip(axes, ("CO2", "CO"), (r"$CO_2$", "CO")):
        part = frame[frame.gas == gas_name]
        notes = []
        for (low, high), color in colors.items():
            curve = part[np.isclose(part.flow_low, low) & np.isclose(part.flow_high, high)]
            if curve.empty:
                continue
            tau = curve.tau_s.to_numpy()
            loss = curve.mean_relative_mse.to_numpy()
            ax.plot(tau, loss, color=color, lw=1.6, label=f"{low:g}–{high:g} m³/s")
            order = int(np.argmin(loss))
            threshold = float(loss[order] * 1.01)
            inside = np.flatnonzero(loss <= threshold + 1e-12)
            band_low = float(tau[inside[0]])
            band_high = float(tau[inside[-1]])
            if band_high - band_low < 0.5:
                ax.plot([tau[order], min(30.0, tau[order] + 3.0)], [threshold, threshold], color=color, ls="--", lw=1.0)
            else:
                ax.plot([band_low, band_high], [threshold, threshold], color=color, ls="--", lw=1.3)
                ax.axvspan(band_low, band_high, color=color, alpha=0.08, lw=0)
            ax.scatter([tau[order]], [loss[order]], color=color, s=32, zorder=3)
            notes.append(f"{low:g}–{high:g}: min {tau[order]:.0f} s, 1% band {band_low:.0f}–{band_high:.0f} s")
        ax.set_xlim(0, 30)
        ax.set_ylim(0.92, None)
        ax.set_xlabel(r"Delay $\tau$ (s)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.text(
            0.03,
            0.97,
            "\n".join(notes),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.5,
            color=SLATE,
            bbox={"fc": "white", "ec": "none", "alpha": 0.9, "pad": 2},
        )
    axes[0].set_ylabel(r"Mean relative squared error $J(\tau)$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center", title="Lance flow at generation. Dashed segment: 1% above that minimum.")
    fig.suptitle("Leave-one-heat delay loss. The 8–20 m³/s bin has 2 heats and is omitted.", color=SLATE, fontsize=11)
    fig.tight_layout(rect=(0, 0.10, 1, 0.92))
    _save(fig, FIG / "q2" / "delay_loss_curves.png")


def fig_stoichiometry(records: list[dict]) -> None:
    table = pd.read_csv(TAB / "q2_stoichiometry.csv")
    record = next(item for item in records if item["heat_id"] == "6B03205")
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6))
    series = (
        ("CO2", "co2_total", r"Cumulative $CO_2$ (m³)"),
        ("CO", "co_total", "Cumulative CO (m³)"),
    )
    for ax, (gas_name, key, ylabel) in zip(axes, series):
        row = table[(table.heat_id == "6B03205") & (table.gas == gas_name)].iloc[0]
        breaks = json.loads(row.breaks_m3)
        published = json.loads(row.slopes_m3_per_m3)
        oxygen = record["oxygen"]
        emission = record[key]
        design = _piecewise_design(oxygen, breaks)
        coef, *_ = np.linalg.lstsq(design, emission, rcond=None)
        slopes = _slopes_from_coef(coef, breaks)
        if not np.allclose(slopes, published, rtol=0, atol=1e-8):
            raise RuntimeError(f"stoichiometry slopes drifted for {gas_name}")
        order = np.argsort(oxygen)
        ax.plot(oxygen[order], emission[order], color="#85929E", lw=1.5, label="Reconstruction")
        grid = np.linspace(float(oxygen.min()), float(oxygen.max()), 400)
        fitted = _piecewise_design(grid, breaks) @ coef
        ax.plot(grid, fitted, color=NAVY, lw=1.5, ls="--", label="BIC piecewise line")
        edges = [float(oxygen.min()), *[float(b) for b in breaks], float(oxygen.max())]
        ymin = float(min(emission.min(), fitted.min()))
        ymax = float(max(emission.max(), fitted.max()))
        pad = 0.08 * (ymax - ymin)
        ax.set_ylim(ymin - 0.02 * (ymax - ymin), ymax + pad)
        for break_m3 in breaks:
            ax.axvline(break_m3, color=RUST, lw=0.9, ls="--")
            ax.text(
                break_m3,
                0.98,
                f"{break_m3:.0f} m³",
                transform=ax.get_xaxis_transform(),
                color=RUST,
                fontsize=7.5,
                ha="left",
                va="top",
            )
        for index, (left, right, slope) in enumerate(zip(edges[:-1], edges[1:], slopes), start=1):
            mid = 0.5 * (left + right)
            height = float(np.asarray(_piecewise_design(np.array([mid]), breaks) @ coef).reshape(-1)[0])
            ax.text(
                mid,
                height + 0.03 * (ymax - ymin),
                rf"$a_{index}={slope:.2f}$",
                color=NAVY,
                fontsize=8,
                ha="center",
                va="bottom",
                bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 0.2},
            )
        ax.set_xlabel("Cumulative oxygen (m³)")
        ax.set_ylabel(ylabel)
        ax.set_title(gas_name if gas_name == "CO" else r"$CO_2$")
        ax.grid(alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="lower center")
    fig.suptitle("Heat 6B03205: cumulative emission against cumulative oxygen, three BIC segments", color=SLATE)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    _save(fig, FIG / "q2" / "stoichiometry_segments_6B03205.png")


def _pooled(metrics: pd.DataFrame, model: str) -> pd.Series:
    return metrics[(metrics.scope == "pooled") & (metrics.model == model)].iloc[0]


def fig_performance() -> None:
    metrics = pd.read_csv(TAB / "q3_metrics.csv")
    spectral = pd.read_csv(TAB / "q3_spectral_only_metrics.csv")
    weights = pd.read_csv(TAB / "q3_weights.csv")
    names = ["Combined", "Global", "Group", "Similarity", "Oxygen only", "Spectrum only"]
    keys = ["combined", "global", "group", "similarity", "oxygen", "spectrum"]
    rmse_co2, rmse_co, r2_co2, r2_co = [], [], [], []
    for key in keys:
        if key == "spectrum":
            row = _pooled(spectral, "combined")
        else:
            row = _pooled(metrics, key)
        rmse_co2.append(float(row.rmse_co2))
        rmse_co.append(float(row.rmse_co))
        r2_co2.append(float(row.r2_co2))
        r2_co.append(float(row.r2_co))
    fig = plt.figure(figsize=(12.6, 6.4))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.35], hspace=0.48, wspace=0.28)
    ax_rmse = fig.add_subplot(grid[0, 0])
    ax_r2 = fig.add_subplot(grid[1, 0])
    ax_w = fig.add_subplot(grid[:, 1])
    position = np.arange(len(names))
    for ax, co2, co, ylabel in (
        (ax_rmse, rmse_co2, rmse_co, "RMSE"),
        (ax_r2, r2_co2, r2_co, r"$R^2$"),
    ):
        ax.bar(position - 0.16, co2, width=0.32, color=NAVY, label=r"$CO_2$")
        ax.bar(position + 0.16, co, width=0.32, color=RUST, label="CO")
        ax.axhline(0.0, color=SLATE, lw=0.6)
        ax.set_xticks(position)
        ax.set_xticklabels(names, rotation=22, ha="right", fontsize=7.5)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
    ax_rmse.set_title("Pooled error, 9518 scored rows")
    ax_r2.set_title(r"Pooled $R^2$, same rows")
    ax_rmse.legend(frameon=False, ncol=2)
    heats = weights.heat_id.tolist()
    position = np.arange(len(heats))
    global_w = weights["global"].to_numpy()
    group_w = weights["group"].to_numpy()
    similar_w = weights["similarity"].to_numpy()
    if not np.allclose(global_w + group_w + similar_w, 1.0, atol=1e-8):
        raise RuntimeError("stacking weights do not sum to 1")
    ax_w.bar(position, global_w, color=NAVY, label="Global")
    ax_w.bar(position, group_w, bottom=global_w, color=TEAL, label="Group")
    ax_w.bar(position, similar_w, bottom=global_w + group_w, color=GOLD, label="Similarity")
    ax_w.set_xticks(position)
    ax_w.set_xticklabels(heats, rotation=40, ha="right", fontsize=7)
    for index, heat_id in enumerate(heats):
        row = metrics[(metrics.scope == heat_id) & (metrics.model == "combined")].iloc[0]
        ax_w.text(index, 1.03, f"{row.r2_co2:.2f}", color=NAVY, ha="center", va="bottom", fontsize=6)
        ax_w.text(index, 1.145, f"{row.r2_co:.2f}", color=RUST, ha="center", va="bottom", fontsize=6)
    ax_w.set_ylim(0, 1.28)
    ax_w.set_ylabel("Stacking weight")
    ax_w.set_xlabel(r"Heat. Numbers above the bars are combined $R^2$: blue $CO_2$, red CO")
    ax_w.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.02))
    ax_w.grid(axis="y", alpha=0.3)
    fig.suptitle("Leave-one-heat performance and the three stacking weights", color=SLATE)
    _save(fig, FIG / "q3" / "performance_weights.png")


def fig_sensitivity() -> None:
    spikes = pd.read_csv(TAB / "gallery_spike_sensitivity.csv")
    summary = pd.read_csv(TAB / "q1_spectrum_summary.csv")
    counts = spikes.merge(summary[["heat_id", "n_time", "n_wavelength", "n_spike"]], on="heat_id")
    counts["fraction"] = counts.n_spike_x / (counts.n_time * counts.n_wavelength)
    registered = counts[np.isclose(counts.z_cut, 8.0)]
    if not np.array_equal(registered.n_spike_x.to_numpy(), registered.n_spike_y.to_numpy()):
        raise RuntimeError("z=8 spike counts do not match the spectrum summary")
    prediction = pd.read_csv(TAB / "gallery_prediction_sensitivity.csv")
    metrics = pd.read_csv(TAB / "q3_metrics.csv")
    baseline = _pooled(metrics, "combined")
    fig = plt.figure(figsize=(12.4, 6.3))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.46, wspace=0.28)
    ax_spike = fig.add_subplot(grid[:, 0])
    ax_comp = fig.add_subplot(grid[0, 1])
    ax_prefix = fig.add_subplot(grid[1, 1])
    heats = summary.heat_id.tolist()
    position = np.arange(len(heats))
    for offset, z_cut, color, label in (
        (-0.24, 6.0, "#85929E", "z = 6"),
        (0.0, 8.0, NAVY, "z = 8, registered"),
        (0.24, 10.0, RUST, "z = 10"),
    ):
        values = []
        for heat_id in heats:
            part = counts[(counts.heat_id == heat_id) & np.isclose(counts.z_cut, z_cut)]
            values.append(100.0 * float(part.fraction.iloc[0]))
        edge = "black" if z_cut == 8.0 else color
        ax_spike.bar(position + offset, values, width=0.24, color=color, edgecolor=edge, linewidth=0.6, label=label)
    ax_spike.set_xticks(position)
    ax_spike.set_xticklabels(heats, rotation=40, ha="right", fontsize=7.5)
    ax_spike.set_ylabel("Spike pixels (%)")
    ax_spike.set_title("Spike fraction at three thresholds")
    ax_spike.legend(frameon=False, fontsize=8)
    ax_spike.grid(axis="y", alpha=0.3)
    components = prediction[prediction.kind == "components"].copy()
    position = np.arange(len(components))
    ax_comp.bar(position - 0.16, components.r2_co2, width=0.32, color=NAVY, label=r"$CO_2$")
    ax_comp.bar(position + 0.16, components.r2_co, width=0.32, color=RUST, label="CO")
    ax_comp.set_xticks(position)
    ax_comp.set_xticklabels([f"{int(float(v))}" for v in components.setting])
    ax_comp.set_xlabel("PLS components")
    ax_comp.set_ylabel(r"Pooled $R^2$")
    ax_comp.axhline(0.0, color=SLATE, lw=0.6)
    best = int(float(components.loc[components.r2_co2.idxmax(), "setting"]))
    ax_comp.set_title(f"8 is registered; best of {{4, 8, 12}} is {best}. n = 9518")
    ax_comp.legend(frameon=False, fontsize=8)
    ax_comp.grid(axis="y", alpha=0.3)
    prefix_rows = [
        ("20%", prediction[(prediction.kind == "prefix") & (prediction.setting == "0.2")].iloc[0]),
        ("30%", baseline),
        ("40%", prediction[(prediction.kind == "prefix") & (prediction.setting == "0.4")].iloc[0]),
    ]
    position = np.arange(3)
    ax_prefix.bar(position - 0.16, [float(row.r2_co2) for _, row in prefix_rows], width=0.32, color=NAVY, label=r"$CO_2$")
    ax_prefix.bar(position + 0.16, [float(row.r2_co) for _, row in prefix_rows], width=0.32, color=RUST, label="CO")
    ax_prefix.legend(frameon=False, fontsize=8)
    ax_prefix.set_xticks(position)
    ax_prefix.set_xticklabels(
        [f"{label}\nn = {int(row.n)}" for label, row in prefix_rows]
    )
    ax_prefix.set_xlabel("Calibration prefix")
    ax_prefix.set_ylabel(r"Pooled $R^2$")
    ax_prefix.axhline(0.0, color=SLATE, lw=0.6)
    ax_prefix.set_title("30% is the registered baseline. Scored rows differ.")
    ax_prefix.grid(axis="y", alpha=0.3)
    if not np.isclose(float(baseline.r2_co2), 0.5022277211892142):
        raise RuntimeError("30% baseline is not the registered pooled result")
    fig.suptitle("Sensitivity of the spike rule and of the real-time model", color=SLATE)
    _save(fig, FIG / "q3" / "parameter_sensitivity.png")


def main() -> None:
    notes = fig_spectrum_cleanup()
    (TAB / "q1_cleanup_frames.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    records = _signals()
    curves = delay_curves(records)
    fig_delay(curves)
    fig_stoichiometry(records)
    fig_performance()
    fig_sensitivity()


if __name__ == "__main__":
    main()
