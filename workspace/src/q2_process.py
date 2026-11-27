"""Question 2: continuous lance and flue-gas signals, delay and stoichiometry."""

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

from config import CACHE, DT, FIG, MISSING_FLUE_HEATS, TAB
from load_data import ATTACHMENTS, load_heat
from pspline import (
    fit_unconstrained_series,
    huber_refit_series,
    make_orth_basis,
    monotone_refit,
    series_derivative,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _fit_oxygen(time: np.ndarray, oxygen: np.ndarray) -> dict:
    n_basis = int(np.clip(round((time[-1] - time[0]) / 5.0), 40, 140))
    basis = make_orth_basis(time, n_basis)
    try:
        pilot = fit_unconstrained_series(oxygen, basis, require_positive_acf=True, dt=DT)
    except RuntimeError:
        pilot = fit_unconstrained_series(oxygen, basis, require_positive_acf=False, dt=DT)
    fit = huber_refit_series(oxygen, basis, pilot)
    derivative = series_derivative(basis, fit, time)
    if np.min(derivative) < -1e-4:
        fit = monotone_refit(oxygen, basis, fit)
        derivative = series_derivative(basis, fit, time)
    return {"basis": basis, "fit": fit, "flow": np.maximum(derivative, 0.0), "oxygen": fit["fitted"]}


def _fit_gas(time: np.ndarray, values: np.ndarray) -> dict:
    n_basis = int(np.clip(round((time[-1] - time[0]) / 5.0), 40, 140))
    basis = make_orth_basis(time, n_basis)
    try:
        pilot = fit_unconstrained_series(values, basis, require_positive_acf=True, dt=DT)
    except RuntimeError:
        pilot = fit_unconstrained_series(values, basis, require_positive_acf=False, dt=DT)
    fit = huber_refit_series(values, basis, pilot)
    curve = fit["fitted"]
    negative = np.minimum(curve, 0.0)
    positive_mass = float(np.trapezoid(np.maximum(curve, 0.0), time))
    negative_mass = float(np.trapezoid(negative, time))
    reported = np.maximum(curve, 0.0)
    return {
        "fit": fit,
        "rate": reported,
        "negative_fraction": abs(negative_mass) / max(positive_mass, 1e-8),
    }


def _piecewise_design(x: np.ndarray, breaks: list[float]) -> np.ndarray:
    columns = [np.ones_like(x), x]
    for br in breaks:
        columns.append(np.maximum(x - br, 0.0))
    return np.column_stack(columns)


def _best_segmentation(x: np.ndarray, y: np.ndarray) -> dict:
    order = np.argsort(x)
    x = np.asarray(x, dtype=float)[order]
    y = np.asarray(y, dtype=float)[order]
    n = x.size
    quantiles = np.quantile(x, np.linspace(0.2, 0.8, 13))
    best = None
    for n_seg in (1, 2, 3):
        if n_seg == 1:
            candidates = [()]
        elif n_seg == 2:
            candidates = [(b,) for b in quantiles]
        else:
            candidates = [(a, b) for i, a in enumerate(quantiles) for b in quantiles[i + 1 :]]
        for breaks in candidates:
            design = _piecewise_design(x, list(breaks))
            coef, *_ = np.linalg.lstsq(design, y, rcond=None)
            resid = y - design @ coef
            rss = float(np.dot(resid, resid))
            n_param = design.shape[1] + (n_seg - 1)
            bic = n * np.log(rss / n + 1e-18) + n_param * np.log(n)
            if best is None or bic < best["bic"]:
                best = {
                    "bic": float(bic),
                    "rss": rss,
                    "breaks": [float(b) for b in breaks],
                    "coef": coef,
                    "n_segments": n_seg,
                    "r2": float(1.0 - rss / np.sum((y - y.mean()) ** 2)),
                }
    return best


def _slopes_from_coef(coef: np.ndarray, breaks: list[float]) -> list[float]:
    slopes = []
    level = float(coef[1])
    slopes.append(level)
    for extra in coef[2:]:
        level += float(extra)
        slopes.append(level)
    return slopes


def main() -> None:
    fig_dir = FIG / "q2"
    fig_dir.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    signals = {}
    for heat_index, _, _ in ATTACHMENTS:
        heat = load_heat(heat_index)
        heat_id = str(heat["heat_id"])
        time = np.asarray(heat["time"], dtype=float)
        print(f"Q2 signals {heat_id}", flush=True)
        oxygen = _fit_oxygen(time, np.asarray(heat["oxygen"], dtype=float))
        record = {
            "time": time,
            "flow": oxygen["flow"],
            "oxygen": oxygen["oxygen"],
            "oxygen_raw": np.asarray(heat["oxygen"], dtype=float),
        }
        if heat_index not in MISSING_FLUE_HEATS:
            co2 = _fit_gas(time, np.asarray(heat["co2"], dtype=float))
            co = _fit_gas(time, np.asarray(heat["co"], dtype=float))
            record.update(
                {
                    "co2_raw": np.asarray(heat["co2"], dtype=float),
                    "co_raw": np.asarray(heat["co"], dtype=float),
                    "co2": co2["rate"],
                    "co": co["rate"],
                    "co2_total": np.concatenate([[0.0], np.cumsum(0.5 * (co2["rate"][1:] + co2["rate"][:-1]) * np.diff(time))]),
                    "co_total": np.concatenate([[0.0], np.cumsum(0.5 * (co["rate"][1:] + co["rate"][:-1]) * np.diff(time))]),
                    "co2_negative_fraction": co2["negative_fraction"],
                    "co_negative_fraction": co["negative_fraction"],
                }
            )
            print(f"  negative fractions {co2['negative_fraction']:.4f} {co['negative_fraction']:.4f}", flush=True)
        else:
            print("  flue gas missing", flush=True)
        signals[heat_index] = record
        _plot_heat(heat_id, record, fig_dir)

    for obsolete in (
        TAB / "q2_delay_curve.csv",
        TAB / "q2_delay_events.csv",
        TAB / "q2_stoichiometry_shifted.csv",
    ):
        if obsolete.exists():
            obsolete.unlink()
    delay_table, summary = _delay_by_flow(signals)
    delay_table.to_csv(TAB / "q2_delay_by_flow.csv", index=False)
    (TAB / "q2_delay_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot_delay_loss(delay_table, fig_dir)

    relation_rows = []
    for heat_index, record in signals.items():
        if "co2" not in record:
            continue
        for name, total_key in (("CO2", "co2_total"), ("CO", "co_total")):
            fit = _best_segmentation(record["oxygen"], record[total_key])
            slopes = _slopes_from_coef(fit["coef"], fit["breaks"])
            relation_rows.append(
                {
                    "heat_index": heat_index,
                    "heat_id": str(load_heat(heat_index)["heat_id"]),
                    "gas": name,
                    "n_segments": fit["n_segments"],
                    "breaks_m3": json.dumps(fit["breaks"]),
                    "slopes_m3_per_m3": json.dumps(slopes),
                    "r2": fit["r2"],
                    "bic": fit["bic"],
                }
            )
    pd.DataFrame(relation_rows).to_csv(TAB / "q2_stoichiometry.csv", index=False)
    for heat_index, record in signals.items():
        payload = {key: value for key, value in record.items() if isinstance(value, np.ndarray)}
        np.savez(CACHE / f"q2_signal_{heat_index:02d}.npz", **payload)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def _plot_heat(heat_id: str, record: dict, out_dir: Path) -> None:
    time = record["time"]
    missing = "co2" not in record
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 8.2), sharex=True)
    series = [
        (axes[0, 0], record["flow"], "Lance flow", "m³/s"),
        (axes[0, 1], record["oxygen"], "Cumulative oxygen", "m³"),
    ]
    if missing:
        for ax, title in (
            (axes[1, 0], r"$CO_2$ flow"),
            (axes[1, 1], "CO flow"),
            (axes[2, 0], r"Cumulative $CO_2$"),
            (axes[2, 1], "Cumulative CO"),
        ):
            ax.text(0.5, 0.5, "Flue-gas columns are identically zero and are treated as missing", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            ax.set_axis_off()
    else:
        series.extend(
            [
                (axes[1, 0], record["co2"], r"$CO_2$ flow", "m³/s"),
                (axes[1, 1], record["co"], "CO flow", "m³/s"),
                (axes[2, 0], record["co2_total"], r"Cumulative $CO_2$", "m³"),
                (axes[2, 1], record["co_total"], "Cumulative CO", "m³"),
            ]
        )
    for ax, values, title, unit in series:
        ax.plot(time, values, color="#1f4e79", lw=1.2)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(alpha=0.25)
    axes[2, 0].set_xlabel("Time (s)")
    axes[2, 1].set_xlabel("Time (s)")
    fig.suptitle(f"Heat {heat_id}")
    fig.tight_layout()
    fig.savefig(out_dir / f"{heat_id}_signals.png", dpi=140)
    plt.close(fig)


def _apply_mean(edges: np.ndarray, mean: np.ndarray, oxygen: np.ndarray) -> np.ndarray:
    bins = np.clip(np.digitize(oxygen, edges) - 1, 0, len(mean) - 1)
    return mean[bins]


def _generation_pairs(record: dict, key: str, lag: float, low: float, high: float):
    """Samples whose gas was generated while the lance flow was inside the bin.

    The cause time s must leave 30 s of record ahead, so every candidate lag
    uses the same s. The observed gas is r(s+lag), and the oxygen is V(s).
    """
    time = record["time"]
    usable = time + 30.0 <= time[-1]
    inside = usable & (record["flow"] >= low) & (record["flow"] < high)
    if int(inside.sum()) < 30:
        return None
    oxygen = record["oxygen"][inside]
    gas = np.interp(time[inside] + lag, time, record[key])
    return oxygen, gas


def _fit_lookup(train: list[dict], key: str, lag: float) -> tuple[np.ndarray, np.ndarray]:
    oxygen = []
    gas = []
    for record in train:
        time = record["time"]
        usable = time + 30.0 <= time[-1]
        oxygen.append(record["oxygen"][usable])
        gas.append(np.interp(time[usable] + lag, time, record[key]))
    return _clock_mean_from_pairs(np.concatenate(oxygen), np.concatenate(gas))


def _clock_mean_from_pairs(oxygen: np.ndarray, gas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edges = np.linspace(0.0, 4000.0, 81)
    bins = np.clip(np.digitize(oxygen, edges) - 1, 0, len(edges) - 2)
    total = np.zeros(len(edges) - 1)
    count = np.zeros(len(edges) - 1)
    for bin_id in range(len(count)):
        mask = bins == bin_id
        if np.any(mask):
            total[bin_id] = gas[mask].sum()
            count[bin_id] = mask.sum()
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    known = np.flatnonzero(count > 0)
    missing = np.flatnonzero(count == 0)
    if known.size and missing.size:
        mean[missing] = np.interp(missing, known, mean[known])
    return edges, mean


def _delay_by_flow(signals: dict) -> tuple[pd.DataFrame, dict]:
    """Delay at the lance flow that generated the gas.

    r(s+tau) is compared with the leave-one-heat bin mean of gas at oxygen V(s).
    Each heat is scaled by its own zero-lag error before averaging, so one heat
    with a large gas variance cannot choose the lag.
    """
    records = [record for record in signals.values() if "co2" in record]
    lags = np.arange(0.0, 31.0, 1.0)
    bins = ((0.0, 4.0), (4.0, 6.0), (6.0, 8.0), (8.0, 20.0))
    rows = []
    for key, gas_name in (("co2", "CO2"), ("co", "CO")):
        for low, high in bins:
            per_heat = []
            for hold in records:
                train = [item for item in records if item is not hold]
                ratios = []
                base = None
                for lag in lags:
                    edges, mean = _fit_lookup(train, key, float(lag))
                    paired = _generation_pairs(hold, key, float(lag), low, high)
                    if paired is None:
                        ratios = []
                        break
                    oxygen, gas = paired
                    error = gas - _apply_mean(edges, mean, oxygen)
                    mse = float(np.dot(error, error) / error.size)
                    if lag == 0.0:
                        base = mse
                    ratios.append(mse / base)
                if ratios:
                    per_heat.append(np.asarray(ratios))
            if len(per_heat) < 4:
                rows.append(
                    {
                        "gas": gas_name,
                        "flow_low": low,
                        "flow_high": high,
                        "n_heats": len(per_heat),
                        "delay_s": None,
                        "delay_low_s": None,
                        "delay_high_s": None,
                        "mse_ratio_15s": None,
                        "mse_ratio_30s": None,
                        "status": "too few heats",
                    }
                )
                continue
            mean_ratio = np.mean(np.vstack(per_heat), axis=0)
            order = int(np.argmin(mean_ratio))
            best = float(mean_ratio[order])
            tied = [float(lag) for lag, value in zip(lags, mean_ratio) if value <= best * 1.01]
            rows.append(
                {
                    "gas": gas_name,
                    "flow_low": low,
                    "flow_high": high,
                    "n_heats": len(per_heat),
                    "delay_s": float(lags[order]),
                    "delay_low_s": min(tied),
                    "delay_high_s": max(tied),
                    "mse_ratio_15s": float(mean_ratio[15]),
                    "mse_ratio_30s": float(mean_ratio[30]),
                    "status": "estimated",
                }
            )
    table = pd.DataFrame(rows)
    summary = {
        "estimand": "bin by generation-time flow q(s); compare r(s+tau) with leave-one-heat f(V(s))",
        "aggregation": "divide each heat by its own tau=0 mean squared error, then average",
        "equivalence": "shifts within 1 percent of the minimum average relative error are not distinguished",
        "minimum_heats": 4,
        "by_flow": rows,
    }
    return table, summary


def _plot_delay_loss(table: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=False)
    for ax, gas_name in zip(axes, ("CO2", "CO")):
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
            ax.text(index, 0.3, "too few heats", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(position)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Lance flow (m³/s)")
        ax.set_ylabel(r"Delay $\tau$ (s)")
        ax.set_title(r"$CO_2$" if gas_name == "CO2" else "CO")
        ax.set_ylim(0, 8)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Flue-gas delay by lance flow at the generation time")
    fig.tight_layout()
    fig.savefig(out_dir / "delay_vs_flow.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
