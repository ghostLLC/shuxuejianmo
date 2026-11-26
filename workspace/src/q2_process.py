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
from delay_model import (
    bootstrap_curve,
    delay_events,
    delay_function,
    select_curve,
)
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


def _cause_time(time: np.ndarray, flow: np.ndarray, delay) -> np.ndarray:
    tau = np.asarray(delay(flow), dtype=float)
    psi = time + tau
    if np.all(np.diff(psi) > 1e-6):
        # Invert t = t* + tau(q(t*)).
        return np.interp(time, psi, time, left=np.nan, right=np.nan)
    return time - tau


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
    events_by_heat = []
    delay_sources = []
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
            events, source = delay_events(time, oxygen["flow"], np.column_stack([co2["rate"], co["rate"]]), DT)
            record["delay_source"] = source
            for event in events:
                event["heat_id"] = heat_id
                event["heat_index"] = heat_index
            events_by_heat.append(events)
            delay_sources.append(source)
            print(f"  events {len(events)} negative fractions {co2['negative_fraction']:.4f} {co['negative_fraction']:.4f}", flush=True)
        else:
            events_by_heat.append([])
            print("  flue gas missing", flush=True)
        signals[heat_index] = record
        _plot_heat(heat_id, record, fig_dir)

    selected = select_curve([events for events in events_by_heat if events])
    winner = selected["winner"]
    theta = selected["fits"][winner]["theta"]
    delay = delay_function(winner, theta)
    flow_grid = np.linspace(2.0, 12.0, 21)
    band = bootstrap_curve([events for events in events_by_heat if events], winner, flow_grid)
    event_rows = [row for events in events_by_heat for row in events]
    pd.DataFrame(event_rows).to_csv(TAB / "q2_delay_events.csv", index=False)
    curve_table = pd.DataFrame(
        {
            "flow_m3_s": flow_grid,
            "delay_s": delay(flow_grid),
            "delay_p2.5": band["low"],
            "delay_p97.5": band["high"],
        }
    )
    curve_table.to_csv(TAB / "q2_delay_curve.csv", index=False)
    _plot_delay(event_rows, flow_grid, delay(flow_grid), band, winner, fig_dir)

    relation_rows = []
    for heat_index, record in signals.items():
        if "co2" not in record:
            continue
        cause = _cause_time(record["time"], record["flow"], delay)
        valid = np.isfinite(cause)
        oxygen_cause = np.interp(cause[valid], record["time"], record["oxygen"])
        for name, total_key in (("CO2", "co2_total"), ("CO", "co_total")):
            total = record[total_key][valid]
            fit = _best_segmentation(oxygen_cause, total)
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
    summary = {
        "winner": winner,
        "boundary_fallback": bool(selected.get("boundary_fallback", False)),
        "theta": theta.tolist(),
        "models": {
            name: {"theta": fit["theta"].tolist(), "sse": fit["sse"], "loho": fit.get("loho")}
            for name, fit in selected["fits"].items()
        },
        "n_events": len(event_rows),
        "delay_source": sorted(set(delay_sources)),
        "delay_at_flow": {
            str(level): float(np.asarray(delay(np.array([level]))).reshape(-1)[0])
            for level in (2.5, 5.0, 8.0, 11.0)
        },
    }
    (TAB / "q2_delay_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez(CACHE / "q2_delay_model.npz", winner=np.array(winner), theta=theta)
    for heat_index, record in signals.items():
        payload = {key: value for key, value in record.items() if isinstance(value, np.ndarray)}
        np.savez(CACHE / f"q2_signal_{heat_index:02d}.npz", **payload)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def _plot_heat(heat_id: str, record: dict, out_dir: Path) -> None:
    time = record["time"]
    missing = "co2" not in record
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 8.2), sharex=True)
    series = [
        (axes[0, 0], record["flow"], "氧枪流量", "m³/s"),
        (axes[0, 1], record["oxygen"], "累计耗氧", "m³"),
    ]
    if missing:
        for ax, title in (
            (axes[1, 0], r"$CO_2$ 流量"),
            (axes[1, 1], "CO 流量"),
            (axes[2, 0], r"$CO_2$ 累计排放"),
            (axes[2, 1], "CO 累计排放"),
        ):
            ax.text(0.5, 0.5, "附件中该烟气通道全为 0，按缺失处理", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            ax.set_axis_off()
    else:
        series.extend(
            [
                (axes[1, 0], record["co2"], r"$CO_2$ 流量", "m³/s"),
                (axes[1, 1], record["co"], "CO 流量", "m³/s"),
                (axes[2, 0], record["co2_total"], r"$CO_2$ 累计排放", "m³"),
                (axes[2, 1], record["co_total"], "CO 累计排放", "m³"),
            ]
        )
    for ax, values, title, unit in series:
        ax.plot(time, values, color="#1f4e79", lw=1.2)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(alpha=0.25)
    axes[2, 0].set_xlabel("时间 t (s)")
    axes[2, 1].set_xlabel("时间 t (s)")
    fig.suptitle(f"炉次 {heat_id}")
    fig.tight_layout()
    fig.savefig(out_dir / f"{heat_id}_signals.png", dpi=140)
    plt.close(fig)


def _plot_delay(events, flow_grid, curve, band, winner, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    if events:
        flow = np.array([row["flow"] for row in events])
        delay = np.array([row["delay"] for row in events])
        gas = np.array([row["gas"] for row in events])
        ax.scatter(flow[gas == 0], delay[gas == 0], s=28, label=r"$CO_2$", color="#b45309")
        ax.scatter(flow[gas == 1], delay[gas == 1], s=28, label="CO", color="#1d4e89")
    ax.set_xlabel("氧枪流量 q (m³/s)")
    ax.set_ylabel("导数互相关峰值 (s)")
    ax.set_title("这些峰值没有识别出运输时延")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "delay_vs_flow.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
