"""Synthetic checks that the estimators implement the registered definitions."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pspline import (
    fit_unconstrained_series,
    make_orth_basis,
    monotone_refit,
    robust_surface,
    series_derivative,
    spatial_spike_mask,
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
    max_abs = float(np.max(np.abs(fit["fitted"] - y)))
    print(f"orthonormal_max_abs_error {max_abs:.6e}")
    assert max_abs < 1e-5


def test_derivative_of_a_line():
    time = np.linspace(0.0, 30.0, 300)
    basis = make_orth_basis(time, 18)
    fit = fit_unconstrained_series(time.copy(), basis)
    derivative = series_derivative(basis, fit, time)
    max_abs = float(np.max(np.abs(derivative - 1.0)))
    print(f"derivative_max_abs_error {max_abs:.6e}")
    assert max_abs < 1e-4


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
    min_step = float(np.min(np.diff(fit["fitted"])))
    print(f"monotone_min_step {min_step:.6e}")
    assert min_step >= -1e-8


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
    censored_min = float(np.min(fit["fitted"][fit["censored"]]))
    print(f"surface_spike_recall {recall:.6f}")
    print(f"surface_rmse {rmse:.6f}")
    print(f"surface_censored_min {censored_min:.6f}")
    print(f"surface_isolated_ceiling_is_spike {bool(fit['spike'][10, 50])}")
    assert fit["censored"][:, 8:12].all()
    assert fit["spike"][10, 50]
    assert censored_min >= 65535.0 - 1e-6
    assert recall >= 0.8
    assert rmse < 12.0, rmse


def test_spike_scale_from_a_prefix_ignores_later_frames():
    rng = np.random.default_rng(3)
    prefix = 1000.0 + rng.normal(0.0, 2.0, size=(40, 50))
    prefix[0, 20] += 50.0
    later = 1000.0 + rng.normal(0.0, 40.0, size=(80, 50))
    whole = np.vstack([prefix, later])
    mask_prefix, sigma_prefix = spatial_spike_mask(prefix)
    mask_whole, sigma_whole = spatial_spike_mask(whole)
    mask_frozen, sigma_used = spatial_spike_mask(whole, sigma=sigma_prefix)
    ratio = float(sigma_whole / sigma_prefix)
    scale_gap = abs(float(sigma_used) - float(sigma_prefix))
    print(f"prefix_sigma {float(sigma_prefix):.6f}")
    print(f"whole_sigma {float(sigma_whole):.6f}")
    print(f"sigma_ratio {ratio:.6f}")
    print(f"frozen_sigma_gap {scale_gap:.6e}")
    assert ratio > 5.0
    assert scale_gap < 1e-12
    assert np.array_equal(mask_frozen[:40], mask_prefix)
    assert not np.array_equal(mask_whole[:40], mask_prefix)


if __name__ == "__main__":
    test_orthonormal_recovery()
    print("recovery ok")
    test_derivative_of_a_line()
    print("derivative ok")
    test_monotone_coefficients_ignore_a_negative_spike()
    print("monotone ok")
    test_surface_spike_recovery()
    print("surface ok")
    test_spike_scale_from_a_prefix_ignores_later_frames()
    print("prefix scale ok")
