"""Synthetic checks that the estimators implement the registered definitions."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from delay_model import collect_events, delay_function, select_curve, series_delay
from pspline import (
    fit_unconstrained_series,
    make_orth_basis,
    monotone_refit,
    robust_surface,
    series_derivative,
)


def test_orthonormal_recovery():
    time = np.linspace(0.0, 20.0, 240)
    basis = make_orth_basis(time, 16)
    gram = basis.orth.T @ basis.orth
    assert np.allclose(gram, np.eye(gram.shape[0]), atol=1e-8)
    alpha = np.zeros(basis.orth.shape[1])
    alpha[0] = 1.2
    alpha[3] = -0.4
    y = basis.curve(alpha)
    fit = fit_unconstrained_series(y, basis)
    assert np.max(np.abs(fit["fitted"] - y)) < 1e-5


def test_derivative_of_a_line():
    time = np.linspace(0.0, 30.0, 300)
    basis = make_orth_basis(time, 18)
    fit = fit_unconstrained_series(time.copy(), basis)
    derivative = series_derivative(basis, fit, time)
    assert np.max(np.abs(derivative - 1.0)) < 1e-4


def test_monotone_coefficients_ignore_a_negative_spike():
    time = np.linspace(0.0, 40.0, 200)
    y = 0.15 * time + 2.0
    y[80] -= 25.0
    basis = make_orth_basis(time, 20)
    pilot = fit_unconstrained_series(y, basis)
    pilot = {
        "alpha": pilot["alpha"],
        "fitted": pilot["fitted"],
        "lambda": pilot["lambda"],
        "edf": pilot["edf"],
        "sigma": pilot["sigma"],
    }
    fit = monotone_refit(y, basis, pilot)
    assert np.min(np.diff(fit["fitted"])) >= -1e-8


def test_surface_spike_recovery():
    rng = np.random.default_rng(7)
    time = np.linspace(0.0, 40.0, 80)
    wave = np.linspace(400.0, 700.0, 55)
    tt, ww = np.meshgrid(time, wave, indexing="ij")
    truth = 1000.0 + 180.0 * np.sin(2 * np.pi * tt / 40.0)
    truth += 700.0 * np.exp(-0.5 * ((ww - 560.0) / 28.0) ** 2)
    noise = rng.normal(0.0, 12.0, size=truth.shape)
    observed = truth + noise
    spikes = np.zeros(truth.shape, dtype=bool)
    spikes[rng.integers(0, 80, 20), rng.integers(20, 53, 20)] = True
    observed[spikes] += 4000.0
    observed[:, 8:12] = 65535.0
    observed[10, 48:52] = truth[10, 48:52] + noise[10, 48:52]
    observed[10, 50] = 65535.0
    fit = robust_surface(observed, time, wave, n_basis_time=18, n_basis_wave=16)
    recall = float(np.mean(fit["spike"][spikes]))
    comparable = ~spikes & ~fit["censored"] & (np.arange(wave.size)[None, :] >= 20)
    rmse = float(np.sqrt(np.mean((fit["fitted"][comparable] - truth[comparable]) ** 2)))
    assert fit["censored"][:, 8:12].all()
    assert fit["spike"][10, 50]
    assert np.min(fit["fitted"][fit["censored"]]) >= 65535.0 - 1e-6
    assert recall >= 0.8
    assert rmse < 12.0, rmse


def test_delay_recovery():
    dt = 0.5
    time = np.arange(0.0, 700.0, dt)
    flow = np.full(time.shape, 2.4)

    def ramp(t0, t1, start, end):
        region = (time >= t0) & (time < t1)
        flow[region] = start + (end - start) * (time[region] - t0) / (t1 - t0)
        flow[time >= t1] = end

    ramp(80.0, 95.0, 2.4, 5.0)
    ramp(300.0, 315.0, 5.0, 9.0)
    ramp(480.0, 495.0, 9.0, 5.0)
    alpha, beta = 70.0, 1.5
    tau = alpha / (flow + beta)
    assert np.min(np.diff(time + tau)) > 0
    cause = np.interp(time, time + tau, time, left=np.nan, right=np.nan)
    caused_flow = flow.copy()
    good = np.isfinite(cause)
    caused_flow[good] = np.interp(cause[good], time, flow)
    rng = np.random.default_rng(3)
    chemistry = 12.0 / (1.0 + np.exp(-(time - 230.0) / 40.0))
    gases = np.column_stack(
        [
            chemistry + 0.8 * caused_flow + rng.normal(0.0, 0.12, time.size),
            3.0 + 0.4 * caused_flow + rng.normal(0.0, 0.12, time.size),
        ]
    )
    events = collect_events(time, flow, gases, dt)
    assert len(events) >= 4
    selected = select_curve([events])
    estimate = delay_function(selected["winner"], selected["fits"][selected["winner"]]["theta"])
    for level in (4.0, 6.0, 8.0):
        got = float(np.asarray(estimate(np.array([level]))).reshape(-1)[0])
        truth = alpha / (level + beta)
        assert abs(got - truth) < 3.0, (selected["winner"], level, got, truth)


def test_series_delay_recovers_a_constant_shift():
    dt = 0.5
    time = np.arange(0.0, 500.0, dt)
    # Period 80 s is longer than the 60 s search, so the lag is not aliased.
    flow = 4.0 + 0.01 * time + np.sin(2 * np.pi * time / 80.0)
    flow = flow + 1.5 * np.exp(-0.5 * ((time - 180.0) / 15.0) ** 2)
    gas = np.interp(time - 8.0, time, flow)
    gas = gas + np.random.default_rng(4).normal(0.0, 0.05, flow.size)
    lag, corr = series_delay(flow, gas, dt)
    assert abs(lag - 8.0) <= 1.0
    assert corr > 0.8


if __name__ == "__main__":
    test_orthonormal_recovery()
    print("recovery ok")
    test_derivative_of_a_line()
    print("derivative ok")
    test_monotone_coefficients_ignore_a_negative_spike()
    print("monotone ok")
    test_surface_spike_recovery()
    print("surface ok")
    test_delay_recovery()
    print("delay ok")
    test_series_delay_recovers_a_constant_shift()
    print("series delay ok")
