"""Flow-dependent flue-gas delay estimated at lance-flow changes.

A whole-series regression of gas flow on delayed lance flow cannot see the
delay while the lance flow is nearly constant, because q(t-tau) does not
depend on tau. The timing information is the shift between a change in lance
flow and the same change in the flue gas. Slow chemical trends are not used
as the clock: only the derivative shapes inside a short window around each
lance-flow change are aligned.
"""

from __future__ import annotations

import numpy as np


def moving_average(values: np.ndarray, samples: int) -> np.ndarray:
    samples = int(samples) | 1
    pad = samples // 2
    kernel = np.ones(samples) / samples
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: values.size]


def flow_events(time: np.ndarray, flow: np.ndarray, dt: float) -> np.ndarray:
    smooth = moving_average(flow, max(3, int(round(6.0 / dt))))
    derivative = np.gradient(smooth, dt)
    scale = 1.4826 * np.median(np.abs(derivative - np.median(derivative)))
    threshold = max(6.0 * scale, 1e-4)
    peaks = []
    for index in range(1, derivative.size - 1):
        left, value, right = derivative[index - 1], derivative[index], derivative[index + 1]
        is_peak = (value > left and value >= right and value > threshold) or (
            value < left and value <= right and value < -threshold
        )
        if is_peak:
            peaks.append(index)
    peaks = sorted(peaks, key=lambda i: abs(derivative[i]), reverse=True)
    kept = []
    for index in peaks:
        if all(abs(time[index] - time[other]) >= 25.0 for other in kept):
            kept.append(index)
    return np.array(sorted(kept), dtype=int)


def _best_lag(
    flow_derivative: np.ndarray,
    gas_derivative: np.ndarray,
    center: int,
    dt: float,
    max_lag: float = 40.0,
) -> tuple[float, float]:
    half_pre = int(round(25.0 / dt))
    half_post = int(round(15.0 / dt))
    max_shift = int(round(max_lag / dt))
    start = center - half_pre
    stop = center + half_post
    if start < 0 or stop + max_shift >= flow_derivative.size:
        return np.nan, -np.inf
    segment = flow_derivative[start:stop]
    segment = segment - segment.mean()
    best_lag, best_corr = np.nan, -np.inf
    for shift in range(0, max_shift + 1):
        moved = gas_derivative[start + shift : stop + shift]
        moved = moved - moved.mean()
        denom = np.sqrt(np.dot(segment, segment) * np.dot(moved, moved))
        corr = float(np.dot(segment, moved) / denom) if denom > 0 else -np.inf
        if corr > best_corr:
            best_corr = corr
            best_lag = shift * dt
    return best_lag, best_corr


def series_delay(flow: np.ndarray, gas: np.ndarray, dt: float, max_lag: float = 60.0) -> tuple[float, float]:
    """Lag that maximises the correlation of smoothed derivatives."""
    window = max(3, int(round(8.0 / dt)))
    flow_derivative = np.gradient(moving_average(flow, window), dt)
    gas_derivative = np.gradient(moving_average(gas, window), dt)
    best_lag, best_corr = 0.0, -np.inf
    for lag_s in np.arange(0.0, max_lag + 1e-9, dt):
        shift = int(round(lag_s / dt))
        left = flow_derivative if shift == 0 else flow_derivative[:-shift]
        right = gas_derivative if shift == 0 else gas_derivative[shift:]
        left = left - left.mean()
        right = right - right.mean()
        denom = np.sqrt(np.dot(left, left) * np.dot(right, right))
        corr = float(np.dot(left, right) / denom) if denom > 0 else -np.inf
        if corr > best_corr:
            best_lag, best_corr = float(lag_s), corr
    return best_lag, best_corr


def delay_events(time: np.ndarray, flow: np.ndarray, gases: np.ndarray, dt: float) -> tuple[list[dict], str]:
    """Local change alignment when it is identifiable, otherwise one lag per gas.

    A 6-MAD threshold on the flow derivative assumes the derivative is sparse.
    On these heats the lance flow keeps moving, so that threshold sits above the
    real peaks. The heat-level derivative correlation then uses every change in
    the heat instead of discarding them.
    """
    local = collect_events(time, flow, gases, dt)
    if len(local) >= 3:
        return local, "local_changes"
    gases = np.asarray(gases, dtype=float)
    if gases.ndim == 1:
        gases = gases[:, None]
    flow_level = float(np.median(flow))
    events = []
    for gas_index in range(gases.shape[1]):
        lag, corr = series_delay(flow, gases[:, gas_index], dt)
        events.append(
            {
                "time": float(time[0]),
                "flow": flow_level,
                "delay": float(lag),
                "correlation": float(max(corr, 0.0)),
                "gas": int(gas_index),
                "raw_correlation": float(corr),
            }
        )
    return events, "heat_derivative"


def collect_events(
    time: np.ndarray,
    flow: np.ndarray,
    gases: np.ndarray,
    dt: float,
    min_corr: float = 0.6,
) -> list[dict]:
    gases = np.asarray(gases, dtype=float)
    if gases.ndim == 1:
        gases = gases[:, None]
    smooth_n = max(3, int(round(6.0 / dt)))
    flow_derivative = np.gradient(moving_average(flow, smooth_n), dt)
    centers = flow_events(time, flow, dt)
    events = []
    for center in centers:
        # The lag is the delay of this change, so the flow label is the lance
        # flow at the change itself, not the flow after the change has finished.
        flow_level = float(flow[center])
        for gas_index in range(gases.shape[1]):
            gas_derivative = np.gradient(moving_average(gases[:, gas_index], smooth_n), dt)
            lag, corr = _best_lag(flow_derivative, gas_derivative, int(center), dt)
            if np.isfinite(lag) and corr >= min_corr:
                events.append(
                    {
                        "time": float(time[center]),
                        "flow": flow_level,
                        "delay": float(lag),
                        "correlation": float(corr),
                        "gas": int(gas_index),
                    }
                )
    return events


def _curve(kind: str, theta: np.ndarray, flow: np.ndarray) -> np.ndarray:
    if kind == "constant":
        return np.full(flow.shape, float(theta[0]))
    if kind == "linear":
        return theta[0] + theta[1] * flow
    if kind == "hyperbolic":
        return theta[0] / (flow + theta[1])
    raise ValueError(kind)


def _fit_kind(kind: str, flow: np.ndarray, delay: np.ndarray, weight: np.ndarray) -> dict:
    if kind == "constant":
        theta = np.array([np.average(delay, weights=weight)])
    elif kind == "linear":
        design = np.column_stack([np.ones(flow.size), flow])
        theta = np.linalg.lstsq(design * np.sqrt(weight)[:, None], delay * np.sqrt(weight), rcond=None)[0]
    else:
        best = None
        for alpha in np.linspace(-20.0, 120.0, 57):
            for beta in np.linspace(0.3, 12.0, 40):
                pred = alpha / (flow + beta)
                sse = float(np.sum(weight * (delay - pred) ** 2))
                if best is None or sse < best[0]:
                    best = (sse, np.array([alpha, beta]))
        alpha, beta = best[1]
        refined = None
        for alpha2 in np.linspace(alpha - 4.0, alpha + 4.0, 17):
            for beta2 in np.linspace(max(0.15, beta - 0.8), beta + 0.8, 17):
                pred = alpha2 / (flow + beta2)
                sse = float(np.sum(weight * (delay - pred) ** 2))
                if refined is None or sse < refined[0]:
                    refined = (sse, np.array([alpha2, beta2]))
        theta = refined[1]
    pred = _curve(kind, theta, flow)
    sse = float(np.sum(weight * (delay - pred) ** 2))
    return {"kind": kind, "theta": theta, "sse": sse}


def fit_curves(events: list[dict]) -> dict:
    flow = np.array([row["flow"] for row in events], dtype=float)
    delay = np.array([row["delay"] for row in events], dtype=float)
    weight = np.array([row["correlation"] for row in events], dtype=float) ** 2
    fits = {kind: _fit_kind(kind, flow, delay, weight) for kind in ("constant", "linear", "hyperbolic")}
    return fits


def _decreasing(kind: str, theta: np.ndarray) -> bool:
    probe = np.array([2.5, 10.0])
    values = _curve(kind, theta, probe)
    return bool(values[-1] < values[0] - 0.5)


def select_curve(events_by_heat: list[list[dict]]) -> dict:
    usable = [events for events in events_by_heat if len(events) >= 1]
    if sum(len(events) for events in usable) < 3:
        raise RuntimeError("fewer than 3 identifiable flow-change events")
    if len(usable) < 2:
        fits = fit_curves(usable[0])
        ranking = sorted(fits, key=lambda name: fits[name]["sse"])
    else:
        scores = {kind: [] for kind in ("constant", "linear", "hyperbolic")}
        for hold in range(len(usable)):
            train = [row for i, events in enumerate(usable) if i != hold for row in events]
            if len(train) < 3:
                continue
            fits = fit_curves(train)
            test_flow = np.array([row["flow"] for row in usable[hold]])
            test_delay = np.array([row["delay"] for row in usable[hold]])
            test_weight = np.array([row["correlation"] for row in usable[hold]]) ** 2
            for kind, fit in fits.items():
                pred = _curve(kind, fit["theta"], test_flow)
                scores[kind].append(float(np.sum(test_weight * (test_delay - pred) ** 2) / np.sum(test_weight)))
        fits = fit_curves([row for events in usable for row in events])
        ranking = sorted(scores, key=lambda name: float(np.mean(scores[name])))
        for kind in fits:
            fits[kind]["loho"] = float(np.mean(scores[kind])) if scores[kind] else np.inf
    winner = ranking[0]
    if len(ranking) > 1:
        best = fits[ranking[0]]["sse"]
        second = fits[ranking[1]]["sse"]
        if second <= best * 1.01:
            for name in ranking[:2]:
                if _decreasing(name, fits[name]["theta"]):
                    winner = name
                    break
    # A hyperbolic optimum on the edge of the search is not an interior delay law.
    theta = fits[winner]["theta"]
    boundary = winner == "hyperbolic" and (float(theta[1]) <= 0.25 or abs(float(theta[0])) >= 118.0)
    if boundary:
        fits["hyperbolic"]["boundary"] = True
        winner = "constant"
    return {"winner": winner, "fits": fits, "boundary_fallback": boundary}


def bootstrap_curve(
    events_by_heat: list[list[dict]],
    kind: str,
    flow_grid: np.ndarray,
    n_boot: int = 400,
    seed: int = 2026,
) -> dict:
    usable = [events for events in events_by_heat if events]
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        draw = rng.integers(0, len(usable), len(usable))
        pooled = [row for index in draw for row in usable[index]]
        if len(pooled) < 3:
            continue
        fit = _fit_kind(kind, 
            np.array([row["flow"] for row in pooled]),
            np.array([row["delay"] for row in pooled]),
            np.array([row["correlation"] for row in pooled]) ** 2,
        )
        samples.append(_curve(kind, fit["theta"], flow_grid))
    stack = np.vstack(samples)
    return {
        "low": np.quantile(stack, 0.025, axis=0),
        "high": np.quantile(stack, 0.975, axis=0),
        "median": np.median(stack, axis=0),
    }


def delay_function(kind: str, theta: np.ndarray):
    def evaluate(flow):
        flow = np.asarray(flow, dtype=float)
        return _curve(kind, np.asarray(theta, dtype=float), flow)

    return evaluate
