"""Question 3: causal spectral prediction of flue gas, combined across heats."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CACHE, DT, FIG, MISSING_FLUE_HEATS, TAB
from delay_model import delay_events, delay_function, select_curve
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
HYPERS = []
for representation in ("absolute", "shape"):
    for rho in (1.0, 0.1):
        for n_components in (6, 12):
            for use_delay in (False, True):
                HYPERS.append(
                    {
                        "representation": representation,
                        "rho": rho,
                        "n_components": n_components,
                        "use_delay": use_delay,
                    }
                )


def causal_spectra(spectrum: np.ndarray, wavelength: np.ndarray) -> np.ndarray:
    """Wavelength-only robust P-spline. Lambda is chosen on the first 30% of frames."""
    spectrum = np.asarray(spectrum, dtype=float)
    weights = trapezoid_weights(wavelength)
    sqrt_w = np.sqrt(weights)
    spike, _ = spatial_spike_mask(spectrum)
    censored = long_saturation_mask(spectrum)
    filled = _fill_spikes(spectrum, spike | censored)
    basis = make_orth_basis(wavelength, 80, weights=weights)
    weighted = filled * sqrt_w
    rhs = weighted @ basis.orth
    n_train = max(30, int(0.3 * spectrum.shape[0]))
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


def _grid_censored_columns(wavelength: np.ndarray, censored: np.ndarray) -> np.ndarray:
    """Columns of the common grid are not hard-censored; keep the hook for clarity."""
    return np.zeros(COMMON_GRID.size, dtype=bool)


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


def physical_features(spectra: np.ndarray) -> np.ndarray:
    grid = COMMON_GRID
    dlam = np.gradient(grid)
    total = spectra @ dlam
    centroid = (spectra * grid) @ dlam / np.maximum(total, 1e-8)
    columns = [np.log(np.maximum(total, 1e-8)), centroid]
    edges = np.arange(341.0, 1023.0, 50.0)
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (grid >= left) & (grid < right)
        columns.append(spectra[:, mask].mean(axis=1))

    def delta(series: np.ndarray) -> np.ndarray:
        out = np.zeros_like(series)
        shift = int(round(10.0 / DT))
        out[shift:] = series[shift:] - series[:-shift]
        return out

    columns.append(delta(columns[0]))
    columns.append(delta(centroid))
    return np.column_stack(columns)


def prepare() -> dict:
    prepared = {}
    for heat_index, _, _ in ATTACHMENTS:
        if heat_index in MISSING_FLUE_HEATS:
            continue
        heat = load_heat(heat_index)
        signal = np.load(CACHE / f"q2_signal_{heat_index:02d}.npz")
        print(f"Q3 features {heat['heat_id']}", flush=True)
        spectra = causal_spectra(np.asarray(heat["spectrum"], dtype=float), np.asarray(heat["wavelength"], dtype=float))
        absolute = {rho: ewma(spectra.astype(float), rho) for rho in (1.0, 0.1)}
        shape = {}
        for rho, values in absolute.items():
            scale = np.maximum(values.mean(axis=1, keepdims=True), 1e-8)
            shape[rho] = np.column_stack([values / scale, np.log(scale.ravel())])
        events, _ = delay_events(
            signal["time"],
            signal["flow"],
            np.column_stack([signal["co2"], signal["co"]]),
            DT,
        )
        prepared[heat_index] = {
            "heat_id": str(heat["heat_id"]),
            "group": "B" if heat_index <= 4 else "C",
            "time": signal["time"],
            "flow": signal["flow"],
            "gas": np.column_stack([signal["co2_raw"], signal["co_raw"]]),
            "events": events,
            "absolute": absolute,
            "shape": shape,
            "physical": {rho: physical_features(absolute[rho]) for rho in (1.0, 0.1)},
            "mean_spectrum": spectra.astype(float).mean(axis=0),
        }
    return prepared


def _curve_from(prepared: dict, heat_ids: list[int]):
    grouped = [prepared[heat_id]["events"] for heat_id in heat_ids]
    if sum(len(events) for events in grouped) < 3:
        delays = [row["delay"] for events in grouped for row in events]
        fallback = float(np.median(delays)) if delays else 0.0
        return delay_function("constant", np.array([fallback])), "constant"
    selected = select_curve(grouped)
    kind = selected["winner"]
    return delay_function(kind, selected["fits"][kind]["theta"]), kind


def _targets(record: dict, delay_fn, use_delay: bool) -> tuple[np.ndarray, np.ndarray]:
    time = record["time"]
    if use_delay:
        query = time + np.asarray(delay_fn(record["flow"]), dtype=float)
    else:
        query = time
    valid = (query >= time[0]) & (query <= time[-1])
    target = np.column_stack([np.interp(query, time, record["gas"][:, k]) for k in (0, 1)])
    return target, valid


def _matrix(record: dict, hyper: dict, valid: np.ndarray) -> np.ndarray:
    source = record[hyper["representation"]][hyper["rho"]]
    return np.asarray(source[valid], dtype=float)


def _clip(pred: np.ndarray) -> np.ndarray:
    return np.maximum(pred, 0.0)


def _pls(x_train, y_train, x_test, n_components: int) -> np.ndarray:
    n_components = int(min(n_components, x_train.shape[0] - 1, x_train.shape[1], y_train.shape[0] - 1))
    n_components = max(n_components, 1)
    model = PLSRegression(n_components=n_components, scale=True)
    model.fit(x_train, y_train)
    return _clip(model.predict(x_test))


def _standardized_sse(y_true: np.ndarray, y_pred: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> float:
    resid = (y_true - y_pred) / scale
    return float(np.sum(resid ** 2))


def select_hyper(prepared: dict, train: list[int]) -> dict:
    best = None
    for hyper in HYPERS:
        total = 0.0
        count = 0
        for hold in train:
            inner = [heat_id for heat_id in train if heat_id != hold]
            delay_fn, _ = _curve_from(prepared, inner)
            blocks_x = []
            blocks_y = []
            for heat_id in inner:
                target, valid = _targets(prepared[heat_id], delay_fn, hyper["use_delay"])
                if hyper["use_delay"]:
                    pass
                else:
                    delayed, delayed_valid = _targets(prepared[heat_id], delay_fn, True)
                    valid = valid & delayed_valid
                if valid.sum() < 30:
                    continue
                blocks_x.append(_matrix(prepared[heat_id], hyper, valid))
                blocks_y.append(target[valid])
            target_h, valid_h = _targets(prepared[hold], delay_fn, hyper["use_delay"])
            if not hyper["use_delay"]:
                _, delayed_valid = _targets(prepared[hold], delay_fn, True)
                valid_h = valid_h & delayed_valid
            if not blocks_x or valid_h.sum() < 30:
                continue
            x_train = np.vstack(blocks_x)
            y_train = np.vstack(blocks_y)
            scale = np.maximum(y_train.std(axis=0), 1e-6)
            mean = y_train.mean(axis=0)
            pred = _pls(x_train, y_train, _matrix(prepared[hold], hyper, valid_h), hyper["n_components"])
            total += _standardized_sse(target_h[valid_h], pred, mean, scale)
            count += int(valid_h.sum())
        if count == 0:
            continue
        score = total / count
        print(f"  hyper {hyper} score {score:.4f}", flush=True)
        if best is None or score < best[0]:
            best = (score, hyper)
    if best is None:
        raise RuntimeError("hyperparameter search produced no valid fold")
    return best[1]


def _fit_predict_members(prepared, train, test, hyper, delay_fn):
    """Return member predictions on each test heat and the training matrices."""

    def pack(heat_ids):
        xs, ys, groups, ids = [], [], [], []
        for heat_id in heat_ids:
            target, valid = _targets(prepared[heat_id], delay_fn, hyper["use_delay"])
            if not hyper["use_delay"]:
                _, delayed_valid = _targets(prepared[heat_id], delay_fn, True)
                valid = valid & delayed_valid
            if valid.sum() < 30:
                continue
            xs.append(_matrix(prepared[heat_id], hyper, valid))
            ys.append(target[valid])
            groups.append(np.full(valid.sum(), heat_id))
            ids.append(heat_id)
        return np.vstack(xs), np.vstack(ys), np.concatenate(groups), ids

    x_train, y_train, group_train, _ = pack(train)
    x_test, y_test, group_test, _ = pack(test)
    n_components = hyper["n_components"]
    members = {}
    members["global"] = _pls(x_train, y_train, x_test, n_components)
    # Group models.
    group_pred = np.zeros_like(y_test)
    for name in ("B", "C"):
        train_rows = np.array([prepared[int(h)]["group"] == name for h in group_train])
        test_rows = np.array([prepared[int(h)]["group"] == name for h in group_test])
        if train_rows.sum() < 40 or test_rows.sum() == 0:
            continue
        group_pred[test_rows] = _pls(x_train[train_rows], y_train[train_rows], x_test[test_rows], n_components)
    members["group"] = group_pred
    # Similarity ensemble of per-heat models.
    distance_scale = _similarity_scale(prepared, train)
    per_heat_models = {}
    for heat_id in train:
        rows = group_train == heat_id
        if rows.sum() < 40:
            continue
        model = PLSRegression(n_components=max(1, min(n_components, int(rows.sum()) // 10, x_train.shape[1])), scale=True)
        model.fit(x_train[rows], y_train[rows])
        per_heat_models[heat_id] = model
    sim = np.zeros_like(y_test)
    for heat_id in np.unique(group_test):
        rows = np.flatnonzero(group_test == heat_id)
        weighted = []
        forecasts = []
        for other, model in per_heat_models.items():
            distance = np.linalg.norm(prepared[int(heat_id)]["mean_spectrum"] - prepared[other]["mean_spectrum"])
            weighted.append(np.exp(-(distance ** 2) / (2.0 * distance_scale ** 2)))
            forecasts.append(_clip(model.predict(x_test[rows])))
        weighted = np.asarray(weighted)
        weighted = weighted / weighted.sum()
        sim[rows] = np.tensordot(weighted, np.stack(forecasts, axis=0), axes=(0, 0))
    members["similarity"] = sim
    # Physical ridge, using the physical matrix aligned to the same valid rows.
    phys_train, phys_test = _physical_pack(prepared, train, test, delay_fn, hyper)
    scaler = StandardScaler().fit(phys_train)
    ridge = RidgeCV(alphas=np.logspace(-2, 3, 8)).fit(scaler.transform(phys_train), y_train)
    members["physical"] = _clip(ridge.predict(scaler.transform(phys_test)))
    # Gradient boosting on global PLS scores.
    score_model = PLSRegression(n_components=max(1, min(n_components, x_train.shape[0] // 5)), scale=True)
    score_model.fit(x_train, y_train)
    train_scores = score_model.transform(x_train)
    test_scores = score_model.transform(x_test)
    booster = MultiOutputRegressor(
        HistGradientBoostingRegressor(max_depth=3, max_iter=120, learning_rate=0.08, random_state=2026)
    )
    booster.fit(train_scores, y_train)
    members["boosting"] = _clip(booster.predict(test_scores))
    return members, y_test, group_test


def _similarity_scale(prepared, train) -> float:
    means = [prepared[heat_id]["mean_spectrum"] for heat_id in train]
    distances = []
    for i in range(len(means)):
        for j in range(i + 1, len(means)):
            distances.append(np.linalg.norm(means[i] - means[j]))
    return float(np.median(distances)) if distances else 1.0


def _physical_pack(prepared, train, test, delay_fn, hyper):
    def take(heat_ids):
        blocks = []
        for heat_id in heat_ids:
            _, valid = _targets(prepared[heat_id], delay_fn, hyper["use_delay"])
            if not hyper["use_delay"]:
                _, delayed_valid = _targets(prepared[heat_id], delay_fn, True)
                valid = valid & delayed_valid
            blocks.append(prepared[heat_id]["physical"][hyper["rho"]][valid])
        return np.vstack(blocks)

    return take(train), take(test)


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


def run() -> None:
    prepared = prepare()
    labeled = list(prepared)
    fig_dir = FIG / "q3"
    fig_dir.mkdir(parents=True, exist_ok=True)
    collected = []
    weight_rows = []
    for test in labeled:
        train = [heat_id for heat_id in labeled if heat_id != test]
        print(f"Q3 test {prepared[test]['heat_id']}", flush=True)
        hyper = select_hyper(prepared, train)
        delay_fn, delay_kind = _curve_from(prepared, train)
        # Out-of-fold member predictions on the training heats.
        oof = []
        oof_y = []
        for hold in train:
            inner = [heat_id for heat_id in train if heat_id != hold]
            inner_delay, _ = _curve_from(prepared, inner)
            members, y_hold, _ = _fit_predict_members(prepared, inner, [hold], hyper, inner_delay)
            oof.append(members)
            oof_y.append(y_hold)
        names = list(oof[0])
        merged_pred = {name: np.vstack([fold[name] for fold in oof]) for name in names}
        merged_y = np.vstack(oof_y)
        names, weights = _simplex(merged_pred, merged_y)
        members, y_test, groups = _fit_predict_members(prepared, train, [test], hyper, delay_fn)
        combined = sum(weight * members[name] for weight, name in zip(weights, names))
        global_only = members["global"]
        # Same stack hyperparameters with delay turned off.
        off = dict(hyper)
        off["use_delay"] = False
        off_delay, _ = _curve_from(prepared, train)
        off_members, y_off, _ = _fit_predict_members(prepared, train, [test], off, off_delay)
        no_delay = sum(weight * off_members[name] for weight, name in zip(weights, names))
        intensity, y_intensity = _intensity_baseline(prepared, train, [test], delay_fn, hyper)
        train_gas = np.vstack([prepared[heat_id]["gas"] for heat_id in train])
        mean_base = np.repeat(train_gas.mean(axis=0)[None, :], y_test.shape[0], axis=0)
        collected.append(
            {
                "heat_index": test,
                "heat_id": prepared[test]["heat_id"],
                "y": y_test,
                "combined": combined,
                "global": global_only,
                "no_delay": no_delay,
                "y_no_delay": y_off,
                "intensity": intensity,
                "y_intensity": y_intensity,
                "mean": mean_base,
                "hyper": hyper,
                "delay_kind": delay_kind,
            }
        )
        weight_rows.append({"heat_id": prepared[test]["heat_id"], **hyper, "delay_kind": delay_kind, **dict(zip(names, weights))})
        print(f"  weights {dict(zip(names, np.round(weights, 3)))}", flush=True)
    _write_metrics(collected, weight_rows, fig_dir)


def _match_rows(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    if pred.shape[0] == target.shape[0]:
        return pred
    # Different validity masks should not happen for the reported comparison.
    n = min(pred.shape[0], target.shape[0])
    return pred[:n]


def _intensity_baseline(prepared, train, test, delay_fn, hyper):
    def column(heat_ids):
        blocks_x, blocks_y = [], []
        for heat_id in heat_ids:
            target, valid = _targets(prepared[heat_id], delay_fn, True)
            intensity = prepared[heat_id]["physical"][1.0][valid, 0:1]
            blocks_x.append(intensity)
            blocks_y.append(target[valid])
        return np.vstack(blocks_x), np.vstack(blocks_y)

    x_train, y_train = column(train)
    x_test, y_test = column(test)
    scaler = StandardScaler().fit(x_train)
    model = RidgeCV(alphas=np.logspace(-2, 3, 8)).fit(scaler.transform(x_train), y_train)
    return _clip(model.predict(scaler.transform(x_test))), y_test


def _write_metrics(collected, weight_rows, fig_dir: Path) -> None:
    rows = []
    pairs = {
        "combined": ("y", "combined"),
        "global_pls": ("y", "global"),
        "no_delay": ("y_no_delay", "no_delay"),
        "intensity": ("y_intensity", "intensity"),
        "mean": ("y", "mean"),
    }
    for name, (y_key, p_key) in pairs.items():
        y_true = np.vstack([item[y_key] for item in collected])
        y_pred = np.vstack([item[p_key] for item in collected])
        rows.append({"scope": "pooled", "model": name, **_scores(y_true, y_pred)})
    for item in collected:
        for name, (y_key, p_key) in pairs.items():
            rows.append({"scope": item["heat_id"], "model": name, **_scores(item[y_key], item[p_key])})
    frame = pd.DataFrame(rows)
    frame.to_csv(TAB / "q3_metrics.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(TAB / "q3_weights.csv", index=False)
    (TAB / "q3_metrics.json").write_text(frame.to_json(orient="records", force_ascii=False, indent=2), encoding="utf-8")
    _plot(collected, fig_dir)
    print(frame[frame["scope"] == "pooled"].to_string(index=False), flush=True)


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


def _plot(collected, fig_dir: Path) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharex=False)
    for ax, item in zip(axes.ravel(), collected):
        ax.plot(item["y"][:, 0], color="#9ca3af", lw=1, label="实测 CO₂")
        ax.plot(item["combined"][:, 0], color="#b45309", lw=1, label="预测 CO₂")
        ax.set_title(item["heat_id"])
        ax.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("留一炉：CO₂ 流量")
    fig.tight_layout()
    fig.savefig(fig_dir / "loho_co2.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(3, 3, figsize=(11, 8))
    for ax, item in zip(axes.ravel(), collected):
        ax.plot(item["y"][:, 1], color="#9ca3af", lw=1)
        ax.plot(item["combined"][:, 1], color="#1d4e89", lw=1)
        ax.set_title(item["heat_id"])
        ax.grid(alpha=0.2)
    fig.suptitle("留一炉：CO 流量")
    fig.tight_layout()
    fig.savefig(fig_dir / "loho_co.png", dpi=140)
    plt.close(fig)


def _cause_oxygen(record: dict, delay: float) -> np.ndarray:
    if delay <= 0:
        return np.asarray(record["oxygen"], dtype=float)
    return np.interp(record["time"] - delay, record["time"], record["oxygen"], left=float(record["oxygen"][0]))


def _clock_table(prepared: dict, train_ids: list[int], delay: float):
    oxygen = np.concatenate([_cause_oxygen(prepared[i], delay) for i in train_ids])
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
    for heat_id in prepared:
        signal = np.load(CACHE / f"q2_signal_{heat_id:02d}.npz")
        prepared[heat_id]["oxygen"] = np.asarray(signal["oxygen"], dtype=float)


def _score_pair(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    scale = np.maximum(y_true.std(axis=0), 1e-6)
    resid = (y_true - y_pred) / scale
    return float(np.mean(np.sum(resid ** 2, axis=1)))


def run_primary() -> None:
    """Real-time oxygen clock plus a spectral residual, validated leave-one-heat-out.

    Cumulative oxygen is known at the lance without waiting for the flue gas.
    A spectral-only model cannot see this blowing schedule and fails on heats
    whose flame brightness differs from the training majority. The residual
    term is kept only when inner validation says it reduces error.
    """
    prepared = prepare()
    _attach_oxygen(prepared)
    labeled = list(prepared)
    fig_dir = FIG / "q3"
    fig_dir.mkdir(parents=True, exist_ok=True)
    collected = []
    for test in labeled:
        train = [heat_id for heat_id in labeled if heat_id != test]
        best = None
        for delay in (0.0, 15.0, 30.0, 45.0):
            for n_components in (0, 6, 12):
                scores = []
                for hold in train:
                    inner = [heat_id for heat_id in train if heat_id != hold]
                    edges, mean = _clock_table(prepared, inner, delay)
                    if n_components:
                        x_blocks, r_blocks = [], []
                        for heat_id in inner:
                            base = _apply_clock(edges, mean, _cause_oxygen(prepared[heat_id], delay))
                            x_blocks.append(prepared[heat_id]["shape"][0.1])
                            r_blocks.append(prepared[heat_id]["gas"] - base)
                        model = PLSRegression(n_components=n_components, scale=True)
                        model.fit(np.vstack(x_blocks), np.vstack(r_blocks))
                    else:
                        model = None
                    base = _apply_clock(edges, mean, _cause_oxygen(prepared[hold], delay))
                    pred = base if model is None else base + model.predict(prepared[hold]["shape"][0.1])
                    pred = _clip(pred)
                    scores.append(_score_pair(prepared[hold]["gas"], pred))
                score = float(np.mean(scores))
                if best is None or score < best[0]:
                    best = (score, delay, n_components)
        _, delay, n_components = best
        edges, mean = _clock_table(prepared, train, delay)
        base = _apply_clock(edges, mean, _cause_oxygen(prepared[test], delay))
        if n_components:
            x_blocks, r_blocks = [], []
            for heat_id in train:
                fitted = _apply_clock(edges, mean, _cause_oxygen(prepared[heat_id], delay))
                x_blocks.append(prepared[heat_id]["shape"][0.1])
                r_blocks.append(prepared[heat_id]["gas"] - fitted)
            model = PLSRegression(n_components=n_components, scale=True)
            model.fit(np.vstack(x_blocks), np.vstack(r_blocks))
            full = _clip(base + model.predict(prepared[test]["shape"][0.1]))
        else:
            full = _clip(base)
        clock_only = _clip(base)
        y_true = prepared[test]["gas"]
        collected.append(
            {
                "heat_id": prepared[test]["heat_id"],
                "y": y_true,
                "combined": full,
                "global": clock_only,
                "delay": delay,
                "n_components": n_components,
            }
        )
        print(
            f"Q3 {prepared[test]['heat_id']} delay {delay:.0f}s components {n_components} "
            f"clock {_scores(y_true, clock_only)} full {_scores(y_true, full)}",
            flush=True,
        )
    rows = []
    for name, key in (("oxygen_clock", "global"), ("oxygen_plus_spectrum", "combined")):
        y_true = np.vstack([item["y"] for item in collected])
        y_pred = np.vstack([item[key] for item in collected])
        rows.append({"scope": "pooled", "model": name, **_scores(y_true, y_pred)})
    for item in collected:
        for name, key in (("oxygen_clock", "global"), ("oxygen_plus_spectrum", "combined")):
            rows.append({"scope": item["heat_id"], "model": name, **_scores(item["y"], item[key])})
    frame = pd.DataFrame(rows)
    frame.to_csv(TAB / "q3_metrics.csv", index=False)
    pd.DataFrame(
        [{"heat_id": item["heat_id"], "delay_s": item["delay"], "spectral_components": item["n_components"]} for item in collected]
    ).to_csv(TAB / "q3_weights.csv", index=False)
    _plot_primary(collected, fig_dir)
    print(frame[frame["scope"] == "pooled"].to_string(index=False), flush=True)


def _plot_primary(collected, fig_dir: Path) -> None:
    for key, title, filename in (
        ("combined", r"留一炉：$CO_2$ 流量", "loho_co2.png"),
        ("combined", "留一炉：CO 流量", "loho_co.png"),
    ):
        column = 0 if "CO_2" in title else 1
        fig, axes = plt.subplots(3, 3, figsize=(11, 8))
        for ax, item in zip(axes.ravel(), collected):
            ax.plot(item["y"][:, column], color="#9ca3af", lw=1.0, label="实测")
            ax.plot(item["combined"][:, column], color="#b45309" if column == 0 else "#1d4e89", lw=1.0, label="预测")
            ax.set_title(item["heat_id"])
            ax.grid(alpha=0.2)
        axes[0, 0].legend(frameon=False, fontsize=8)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(fig_dir / filename, dpi=140)
        plt.close(fig)


def _early_spectrum(record: dict) -> np.ndarray:
    values = record["absolute"][0.1]
    count = max(30, int(0.3 * len(values)))
    return values[:count].mean(axis=0)


def _similarity_weights(prepared: dict, target: int, train_ids: list[int]) -> np.ndarray:
    target_mean = _early_spectrum(prepared[target])
    distances = np.array([np.linalg.norm(target_mean - _early_spectrum(prepared[i])) for i in train_ids])
    positive = distances[distances > 0]
    scale = float(np.median(positive)) if positive.size else 1.0
    weights = np.exp(-(distances ** 2) / (2.0 * scale ** 2))
    return weights / weights.sum()


def _design(record: dict, clock: np.ndarray) -> np.ndarray:
    return np.column_stack([record["shape"][0.1], clock])


def _member_predictions(prepared, train_ids, target_ids, edges, mean):
    def pack(heat_ids):
        xs, ys, owners = [], [], []
        for heat_id in heat_ids:
            clock = _apply_clock(edges, mean, _cause_oxygen(prepared[heat_id], 0.0))
            xs.append(_design(prepared[heat_id], clock))
            ys.append(prepared[heat_id]["gas"])
            owners.append(np.full(len(clock), heat_id))
        return np.vstack(xs), np.vstack(ys), np.concatenate(owners)

    x_train, y_train, owner_train = pack(train_ids)
    x_test, y_test, owner_test = pack(target_ids)
    n_components = 8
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
    out["oxygen"] = _clip(_apply_clock(edges, mean, np.concatenate([_cause_oxygen(prepared[i], 0.0) for i in target_ids])))
    return out


def run_final() -> None:
    """Combine per-heat spectral models. Cumulative oxygen is a covariate, not a substitute."""
    prepared = prepare()
    _attach_oxygen(prepared)
    labeled = list(prepared)
    collected = []
    weight_rows = []
    for test in labeled:
        train = [heat_id for heat_id in labeled if heat_id != test]
        oof_pred = []
        oof_y = []
        for hold in train:
            inner = [heat_id for heat_id in train if heat_id != hold]
            edges, mean = _clock_table(prepared, inner, 0.0)
            fold = _member_predictions(prepared, inner, [hold], edges, mean)
            oof_pred.append(fold)
            oof_y.append(fold["y"])
        names = ["global", "group", "similarity"]
        merged = {name: np.vstack([fold[name] for fold in oof_pred]) for name in names}
        merged_y = np.vstack(oof_y)
        order, weights = _simplex(merged, merged_y)
        edges, mean = _clock_table(prepared, train, 0.0)
        final = _member_predictions(prepared, train, [test], edges, mean)
        combined = sum(weight * final[name] for weight, name in zip(weights, order))
        collected.append(
            {
                "heat_id": prepared[test]["heat_id"],
                "y": final["y"],
                "combined": combined,
                "oxygen": final["oxygen"],
                **{name: final[name] for name in names},
            }
        )
        weight_rows.append({"heat_id": prepared[test]["heat_id"], **dict(zip(order, weights))})
        print(prepared[test]["heat_id"], dict(zip(order, np.round(weights, 3))), _scores(final["y"], combined), flush=True)
    rows = []
    y_all = np.vstack([item["y"] for item in collected])
    for name in ("combined", "global", "group", "similarity", "oxygen"):
        pred = np.vstack([item[name] for item in collected])
        rows.append({"scope": "pooled", "model": name, **_scores(y_all, pred)})
    for item in collected:
        for name in ("combined", "global", "group", "similarity", "oxygen"):
            rows.append({"scope": item["heat_id"], "model": name, **_scores(item["y"], item[name])})
    frame = pd.DataFrame(rows)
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


if __name__ == "__main__":
    run_final()
