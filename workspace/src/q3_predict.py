"""Question 3: causal spectral prediction of flue gas, combined across heats."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.cross_decomposition import PLSRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CACHE, FIG, MISSING_FLUE_HEATS, TAB
from load_data import ATTACHMENTS, load_heat
from pspline import (
    _fill_spikes,
    long_saturation_mask,
    make_orth_basis,
    spatial_spike_mask,
    trapezoid_weights,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COMMON_GRID = np.arange(341.0, 1023.0 + 1e-9, 2.0)


def causal_spectra(spectrum: np.ndarray, wavelength: np.ndarray, prefix_fraction: float = 0.3) -> np.ndarray:
    """Wavelength-only robust P-spline.

    The spike scale and the penalty both use only the first 30 percent of
    frames, and at least the first 30 frames. Frames after that prefix do not
    enter either choice.
    """
    spectrum = np.asarray(spectrum, dtype=float)
    weights = trapezoid_weights(wavelength)
    sqrt_w = np.sqrt(weights)
    n_train = max(30, int(prefix_fraction * spectrum.shape[0]))
    _, sigma = spatial_spike_mask(spectrum[:n_train])
    spike, _ = spatial_spike_mask(spectrum, sigma=sigma)
    censored = long_saturation_mask(spectrum)
    filled = _fill_spikes(spectrum, spike | censored)
    basis = make_orth_basis(wavelength, 80, weights=weights)
    weighted = filled * sqrt_w
    rhs = weighted @ basis.orth
    lam = _pooled_lambda(rhs[:n_train], weighted[:n_train], basis.nu)
    shrink = 1.0 / (1.0 + lam * basis.nu)
    alpha = rhs * shrink
    raw_coef = alpha @ basis.transform.T
    from scipy.interpolate import BSpline

    grid_basis = BSpline.design_matrix(COMMON_GRID, basis.knots, basis.degree, extrapolate=True).toarray()
    values = np.maximum(raw_coef @ grid_basis.T, 0.0)
    return values.astype(np.float32)


def _pooled_lambda(rhs: np.ndarray, weighted: np.ndarray, nu: np.ndarray) -> float:
    y_norm = float(np.sum(weighted * weighted))
    n_obs = int(weighted.size)
    positive = nu[nu > 1e-10]
    scale = float(np.median(positive)) if positive.size else 1.0
    best = None
    for lam in np.logspace(-3.0, 5.0, 21) / scale:
        shrink = 1.0 / (1.0 + lam * nu)
        alpha = rhs * shrink
        rss = y_norm - 2.0 * float(np.sum(rhs * alpha)) + float(np.sum(alpha * alpha))
        edf = float(np.sum(shrink) * rhs.shape[0])
        denom = 1.0 - edf / n_obs
        if denom <= 0.05 or rss < 0:
            continue
        gcv = rss / (n_obs * denom * denom)
        if best is None or gcv < best[0]:
            best = (gcv, float(lam))
    if best is None:
        raise RuntimeError("no spectral smoothing parameter met the GCV constraint")
    return best[1]


def ewma(values: np.ndarray, rho: float) -> np.ndarray:
    if rho >= 1.0:
        return values
    out = np.empty_like(values)
    state = values[0].astype(float)
    out[0] = state
    one_minus = 1.0 - rho
    for index in range(1, values.shape[0]):
        state = one_minus * state + rho * values[index]
        out[index] = state
    return out


def prepare(prefix_fraction: float = 0.3) -> dict:
    prepared = {}
    for heat_index, _, _ in ATTACHMENTS:
        if heat_index in MISSING_FLUE_HEATS:
            continue
        heat = load_heat(heat_index)
        signal = np.load(CACHE / f"q2_signal_{heat_index:02d}.npz")
        print(f"Q3 features {heat['heat_id']}", flush=True)
        spectra = causal_spectra(
            np.asarray(heat["spectrum"], dtype=float),
            np.asarray(heat["wavelength"], dtype=float),
            prefix_fraction=prefix_fraction,
        )
        smoothed = ewma(spectra.astype(float), 0.1)
        scale = np.maximum(smoothed.mean(axis=1, keepdims=True), 1e-8)
        prepared[heat_index] = {
            "heat_id": str(heat["heat_id"]),
            "group": "B" if heat_index <= 4 else "C",
            "gas": np.column_stack([signal["co2_raw"], signal["co_raw"]]),
            "absolute": smoothed,
            "shape": np.column_stack([smoothed / scale, np.log(scale.ravel())]),
            "prefix": max(30, int(prefix_fraction * len(smoothed))),
        }
    return prepared


def _clip(pred: np.ndarray) -> np.ndarray:
    return np.maximum(pred, 0.0)


def _pls(x_train, y_train, x_test, n_components: int) -> np.ndarray:
    n_components = int(min(n_components, x_train.shape[0] - 1, x_train.shape[1], y_train.shape[0] - 1))
    n_components = max(n_components, 1)
    model = PLSRegression(n_components=n_components, scale=True)
    model.fit(x_train, y_train)
    return _clip(model.predict(x_test))


def _simplex(predictions: dict, y_true: np.ndarray) -> tuple[list[str], np.ndarray]:
    names = list(predictions)
    scale = np.maximum(y_true.std(axis=0), 1e-6)
    target = y_true / scale
    tensor = np.stack([predictions[name] for name in names], axis=1)
    tensor = tensor / scale

    def objective(weights):
        pred = np.tensordot(weights, tensor, axes=(0, 1))
        resid = target - pred
        return float(np.sum(resid ** 2))

    start = np.full(len(names), 1.0 / len(names))
    result = minimize(
        objective,
        start,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(names),
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    weights = result.x if result.success else start
    return names, weights




def _scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    n = min(y_true.shape[0], y_pred.shape[0])
    y_true = y_true[:n]
    y_pred = y_pred[:n]
    out = {"n": int(n)}
    for index, gas in enumerate(("co2", "co")):
        resid = y_pred[:, index] - y_true[:, index]
        ss_tot = float(np.sum((y_true[:, index] - y_true[:, index].mean()) ** 2))
        out[f"rmse_{gas}"] = float(np.sqrt(np.mean(resid ** 2)))
        out[f"mae_{gas}"] = float(np.mean(np.abs(resid)))
        out[f"r2_{gas}"] = float(1.0 - np.sum(resid ** 2) / ss_tot) if ss_tot > 0 else np.nan
    return out


def _clock_table(prepared: dict, train_ids: list[int]):
    oxygen = np.concatenate([prepared[i]["oxygen"] for i in train_ids])
    gas = np.vstack([prepared[i]["gas"] for i in train_ids])
    edges = np.linspace(0.0, 4000.0, 61)
    centers = np.clip(np.digitize(oxygen, edges) - 1, 0, len(edges) - 2)
    acc = np.zeros((len(edges) - 1, 2))
    count = np.zeros(len(edges) - 1)
    for bin_id in range(len(count)):
        mask = centers == bin_id
        if np.any(mask):
            acc[bin_id] = gas[mask].sum(axis=0)
            count[bin_id] = mask.sum()
    mean = np.zeros_like(acc)
    good = count > 0
    mean[good] = acc[good] / count[good, None]
    known = np.flatnonzero(good)
    for gas_id in range(2):
        mean[~good, gas_id] = np.interp(np.flatnonzero(~good), known, mean[good, gas_id])
    return edges, mean


def _apply_clock(edges, mean, oxygen: np.ndarray) -> np.ndarray:
    bins = np.clip(np.digitize(oxygen, edges) - 1, 0, mean.shape[0] - 1)
    return mean[bins]


def _attach_oxygen(prepared: dict) -> None:
    """Meter reading of cumulative oxygen at each sample.

    The Question 2 spline is fit to the whole heat, so its value at time t
    depends on later oxygen readings. The real-time covariate is the raw
    cumulative reading, which is known at t.
    """
    for heat_id in prepared:
        signal = np.load(CACHE / f"q2_signal_{heat_id:02d}.npz")
        prepared[heat_id]["oxygen"] = np.asarray(signal["oxygen_raw"], dtype=float)


def _plot_primary(collected, fig_dir: Path) -> None:
    for key, title, filename in (
        ("combined", r"Leave-one-heat $CO_2$ flow", "loho_co2.png"),
        ("combined", "Leave-one-heat CO flow", "loho_co.png"),
    ):
        column = 0 if "CO_2" in title else 1
        fig, axes = plt.subplots(2, 5, figsize=(14, 6.2))
        for ax, item in zip(axes.ravel(), collected):
            ax.plot(item["y"][:, column], color="#9ca3af", lw=1.0, label="measured")
            ax.plot(item["combined"][:, column], color="#b45309" if column == 0 else "#1d4e89", lw=1.0, label="predicted")
            ax.set_title(item["heat_id"])
            ax.grid(alpha=0.2)
        axes[0, 0].legend(frameon=False, fontsize=8)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(fig_dir / filename, dpi=140)
        plt.close(fig)


def _early_spectrum(record: dict) -> np.ndarray:
    values = record["absolute"]
    count = int(record["prefix"])
    return values[:count].mean(axis=0)


def _similarity_weights(prepared: dict, target: int, train_ids: list[int]) -> np.ndarray:
    target_mean = _early_spectrum(prepared[target])
    distances = np.array([np.linalg.norm(target_mean - _early_spectrum(prepared[i])) for i in train_ids])
    positive = distances[distances > 0]
    scale = float(np.median(positive)) if positive.size else 1.0
    weights = np.exp(-(distances ** 2) / (2.0 * scale ** 2))
    return weights / weights.sum()


def _design(record: dict, clock: np.ndarray | None) -> np.ndarray:
    shape = np.asarray(record["shape"], dtype=float)
    if clock is None:
        return shape
    return np.column_stack([shape, clock])


def _member_predictions(prepared, train_ids, target_ids, edges, mean, include_clock: bool, n_components: int = 8):
    def pack(heat_ids):
        xs, ys, owners = [], [], []
        for heat_id in heat_ids:
            clock = None
            if include_clock:
                clock = _apply_clock(edges, mean, prepared[heat_id]["oxygen"])
            features = _design(prepared[heat_id], clock)
            start = int(prepared[heat_id]["prefix"])
            features = features[start:]
            xs.append(features)
            ys.append(prepared[heat_id]["gas"][start:])
            owners.append(np.full(len(features), heat_id))
        return np.vstack(xs), np.vstack(ys), np.concatenate(owners)

    x_train, y_train, owner_train = pack(train_ids)
    x_test, y_test, owner_test = pack(target_ids)
    out = {"y": y_test, "owner": owner_test}
    out["global"] = _pls(x_train, y_train, x_test, n_components)
    grouped = np.zeros_like(y_test)
    for name in ("B", "C"):
        train_rows = np.array([prepared[int(h)]["group"] == name for h in owner_train])
        test_rows = np.array([prepared[int(h)]["group"] == name for h in owner_test])
        if train_rows.sum() < 40 or not np.any(test_rows):
            grouped[test_rows] = out["global"][test_rows]
            continue
        grouped[test_rows] = _pls(x_train[train_rows], y_train[train_rows], x_test[test_rows], n_components)
    out["group"] = grouped
    per_heat = {}
    for heat_id in train_ids:
        rows = owner_train == heat_id
        if rows.sum() < 40:
            continue
        model = PLSRegression(n_components=min(n_components, max(1, int(rows.sum()) // 15)), scale=True)
        model.fit(x_train[rows], y_train[rows])
        per_heat[heat_id] = model
    similar = np.zeros_like(y_test)
    for heat_id in np.unique(owner_test):
        rows = np.flatnonzero(owner_test == heat_id)
        weights = _similarity_weights(prepared, int(heat_id), list(per_heat))
        forecasts = [_clip(per_heat[other].predict(x_test[rows])) for other in per_heat]
        similar[rows] = np.tensordot(weights, np.stack(forecasts, axis=0), axes=(0, 0))
    out["similarity"] = similar
    if include_clock:
        oxygen = np.concatenate([prepared[i]["oxygen"][int(prepared[i]["prefix"]):] for i in target_ids])
        out["oxygen"] = _clip(_apply_clock(edges, mean, oxygen))
    return out


def _leave_one_heat(prepared: dict, include_clock: bool, n_components: int = 8) -> tuple[list[dict], list[dict]]:
    labeled = list(prepared)
    names = ["global", "group", "similarity"]
    collected = []
    weight_rows = []
    for test in labeled:
        train = [heat_id for heat_id in labeled if heat_id != test]
        oof_pred = []
        oof_y = []
        for hold in train:
            inner = [heat_id for heat_id in train if heat_id != hold]
            edges, mean = _clock_table(prepared, inner) if include_clock else (None, None)
            fold = _member_predictions(prepared, inner, [hold], edges, mean, include_clock, n_components)
            oof_pred.append(fold)
            oof_y.append(fold["y"])
        merged = {name: np.vstack([fold[name] for fold in oof_pred]) for name in names}
        order, weights = _simplex(merged, np.vstack(oof_y))
        edges, mean = _clock_table(prepared, train) if include_clock else (None, None)
        final = _member_predictions(prepared, train, [test], edges, mean, include_clock, n_components)
        combined = sum(weight * final[name] for weight, name in zip(weights, order))
        row = {
            "heat_id": prepared[test]["heat_id"],
            "y": final["y"],
            "combined": combined,
            **{name: final[name] for name in names},
        }
        if include_clock:
            row["oxygen"] = final["oxygen"]
        collected.append(row)
        weight_rows.append({"heat_id": prepared[test]["heat_id"], **dict(zip(order, weights))})
        print(prepared[test]["heat_id"], dict(zip(order, np.round(weights, 3))), _scores(final["y"], combined), flush=True)
    return collected, weight_rows


def _metric_frame(collected: list[dict], names: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    y_all = np.vstack([item["y"] for item in collected])
    for name in names:
        pred = np.vstack([item[name] for item in collected])
        rows.append({"scope": "pooled", "model": name, **_scores(y_all, pred)})
    for item in collected:
        for name in names:
            rows.append({"scope": item["heat_id"], "model": name, **_scores(item["y"], item[name])})
    return pd.DataFrame(rows)


def run_final() -> None:
    """Combine per-heat spectral models. Cumulative oxygen is a covariate, not a substitute."""
    prepared = prepare()
    _attach_oxygen(prepared)
    collected, weight_rows = _leave_one_heat(prepared, True)
    frame = _metric_frame(collected, ("combined", "global", "group", "similarity", "oxygen"))
    frame.to_csv(TAB / "q3_metrics.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(TAB / "q3_weights.csv", index=False)
    json_path = TAB / "q3_metrics.json"
    if json_path.exists():
        json_path.unlink()
    _plot_primary(
        [{"heat_id": item["heat_id"], "y": item["y"], "combined": item["combined"]} for item in collected],
        FIG / "q3",
    )
    print(frame[frame["scope"] == "pooled"].to_string(index=False), flush=True)
    spectral, _ = _leave_one_heat(prepared, False)
    spectral_frame = _metric_frame(spectral, ("combined", "global", "group", "similarity"))
    spectral_frame.to_csv(TAB / "q3_spectral_only_metrics.csv", index=False)
    print(spectral_frame[spectral_frame["scope"] == "pooled"].to_string(index=False), flush=True)


if __name__ == "__main__":
    run_final()
