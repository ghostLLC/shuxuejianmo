"""Orthonormal cubic P-splines.

The basis is built so that the penalised normal equation is diagonal.
For observations on a tensor grid the coefficient of the tensor product
surface satisfies

    alpha_kl * (1 + lam_t * nu_t[k] + lam_l * nu_l[l]) = RHS_kl

and the trace of the hat matrix is the sum of the reciprocal factors.
That identity is the generalised cross-validation formula used below.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline
from scipy.stats import norm


@dataclass
class OrthBasis:
    knots: np.ndarray
    degree: int
    # Raw B-spline design on the fitting grid, shape (n, n_raw).
    raw: np.ndarray
    # Orthonormal design, shape (n, n_orth). Columns satisfy B.T @ B = I
    # in the (possibly weighted) inner product used to build it.
    orth: np.ndarray
    # raw @ transform = orth. transform shape (n_raw, n_orth).
    transform: np.ndarray
    # Nonnegative penalty eigenvalues in the orthonormal coordinates.
    nu: np.ndarray
    # sqrt(weights) if the orthonormality is weighted, else None.
    sqrt_w: np.ndarray | None

    def curve(self, alpha: np.ndarray) -> np.ndarray:
        fitted = self.orth @ alpha
        if self.sqrt_w is not None:
            fitted = fitted / self.sqrt_w
        return fitted

    def raw_coefficients(self, alpha: np.ndarray) -> np.ndarray:
        return self.transform @ alpha

    def derivative_values(self, alpha: np.ndarray, x: np.ndarray, order: int = 1) -> np.ndarray:
        coef = self.raw_coefficients(alpha)
        spline = BSpline(self.knots, coef, self.degree, extrapolate=True)
        return spline.derivative(order)(x)


def bspline_design(x: np.ndarray, n_basis: int, degree: int = 3) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    if n_basis < degree + 1:
        raise ValueError("n_basis is smaller than the polynomial null space")
    n_interior = n_basis - degree - 1
    lo = float(np.min(x))
    hi = float(np.max(x))
    if not np.isfinite(lo) or hi <= lo:
        raise ValueError("x must have a positive range")
    if n_interior > 0:
        inner = np.linspace(lo, hi, n_interior + 2)[1:-1]
    else:
        inner = np.array([], dtype=float)
    knots = np.concatenate(
        [np.repeat(lo, degree + 1), inner, np.repeat(hi, degree + 1)]
    )
    design = BSpline.design_matrix(x, knots, degree, extrapolate=True).toarray()
    return design, knots


def difference_penalty(n_coef: int, order: int = 2) -> np.ndarray:
    eye = np.eye(n_coef)
    diff = np.diff(eye, n=order, axis=0)
    return diff.T @ diff


def make_orth_basis(
    x: np.ndarray,
    n_basis: int,
    degree: int = 3,
    weights: np.ndarray | None = None,
    penalty_order: int = 2,
) -> OrthBasis:
    raw, knots = bspline_design(x, n_basis, degree)
    sqrt_w = None
    if weights is None:
        weighted = raw
    else:
        sqrt_w = np.sqrt(np.asarray(weights, dtype=float))
        weighted = raw * sqrt_w[:, None]
    gram = weighted.T @ weighted
    evals, evecs = np.linalg.eigh(gram)
    keep = evals > 1e-8 * float(np.max(evals))
    evecs = evecs[:, keep]
    evals = evals[keep]
    whitening = evecs * (1.0 / np.sqrt(evals))
    penalty = difference_penalty(raw.shape[1], penalty_order)
    reduced = whitening.T @ penalty @ whitening
    nu, rotation = np.linalg.eigh(reduced)
    nu = np.clip(nu, 0.0, None)
    transform = whitening @ rotation
    orth = weighted @ transform
    return OrthBasis(knots, degree, raw, orth, transform, nu, sqrt_w)


def trapezoid_weights(wavelength: np.ndarray) -> np.ndarray:
    wavelength = np.asarray(wavelength, dtype=float)
    w = np.empty_like(wavelength)
    w[0] = wavelength[1] - wavelength[0]
    w[-1] = wavelength[-1] - wavelength[-2]
    w[1:-1] = 0.5 * (wavelength[2:] - wavelength[:-2])
    if np.any(w <= 0):
        raise ValueError("wavelength weights must be positive")
    return w


def gcv_scores(
    rhs: np.ndarray,
    y_norm: float,
    nu_row: np.ndarray,
    nu_col: np.ndarray,
    lam_row: np.ndarray,
    lam_col: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return GCV, alpha and edf for one pair of penalties.

    rhs has shape (n_row, n_col). y_norm is ||Y||^2 in the same inner product.
    """
    penalty = lam_row * nu_row[:, None] + lam_col * nu_col[None, :]
    shrink = 1.0 / (1.0 + penalty)
    alpha = rhs * shrink
    edf = float(np.sum(shrink))
    rss = y_norm - 2.0 * float(np.sum(rhs * alpha)) + float(np.sum(alpha * alpha))
    rss = max(rss, 0.0)
    n = rhs.size and None
    return rss, alpha, edf


def select_penalty_2d(
    rhs: np.ndarray,
    y_norm: float,
    nu_row: np.ndarray,
    nu_col: np.ndarray,
    n_obs: int,
) -> tuple[float, float, np.ndarray, float, float]:
    def grid_for(nu: np.ndarray) -> np.ndarray:
        positive = nu[nu > 1e-10]
        scale = float(np.median(positive)) if positive.size else 1.0
        return np.logspace(-4.0, 6.0, 21) / scale

    best = None
    for lam_row in grid_for(nu_row):
        for lam_col in grid_for(nu_col):
            penalty = lam_row * nu_row[:, None] + lam_col * nu_col[None, :]
            shrink = 1.0 / (1.0 + penalty)
            alpha = rhs * shrink
            edf = float(np.sum(shrink))
            rss = y_norm - 2.0 * float(np.sum(rhs * alpha)) + float(np.sum(alpha * alpha))
            rss = max(rss, 0.0)
            denom = 1.0 - edf / n_obs
            if denom <= 0.05:
                continue
            gcv = rss / (n_obs * denom * denom)
            if best is None or gcv < best[0]:
                best = (gcv, float(lam_row), float(lam_col), alpha, edf, rss)
    if best is None:
        raise RuntimeError("GCV rejected every penalty; the basis is too rich for the sample")
    _, lam_row, lam_col, alpha, edf, rss = best
    return lam_row, lam_col, alpha, edf, rss


def select_penalty_1d(
    rhs: np.ndarray,
    y_norm: float,
    nu: np.ndarray,
    n_obs: int,
    fitted_ok=None,
) -> tuple[float, np.ndarray, float]:
    positive = nu[nu > 1e-10]
    scale = float(np.median(positive)) if positive.size else 1.0
    best = None
    for lam in np.logspace(-4.0, 6.0, 28) / scale:
        shrink = 1.0 / (1.0 + lam * nu)
        alpha = rhs * shrink
        edf = float(np.sum(shrink))
        rss = y_norm - 2.0 * float(np.sum(rhs * alpha)) + float(np.sum(alpha * alpha))
        rss = max(rss, 0.0)
        denom = 1.0 - edf / n_obs
        if denom <= 0.05:
            continue
        if fitted_ok is not None and not fitted_ok(alpha):
            continue
        gcv = rss / (n_obs * denom * denom)
        if best is None or gcv < best[0]:
            best = (gcv, float(lam), alpha, edf)
    if best is None:
        raise RuntimeError("no 1D penalty satisfied the selection constraints")
    _, lam, alpha, edf = best
    return lam, alpha, edf


def long_saturation_mask(y: np.ndarray, min_run: int = 3) -> np.ndarray:
    """True where a wavelength run of at least min_run samples sits on the ceiling."""
    sat = np.asarray(y) >= SATURATION_LEVEL - 0.5
    mask = np.zeros(sat.shape, dtype=bool)
    for i, row in enumerate(sat):
        if not np.any(row):
            continue
        padded = np.diff(np.concatenate([[False], row, [False]]).astype(np.int8))
        starts = np.flatnonzero(padded == 1)
        ends = np.flatnonzero(padded == -1)
        for start, end in zip(starts, ends):
            if end - start >= min_run:
                mask[i, start:end] = True
    return mask


def spatial_spike_mask(
    y: np.ndarray, z_cut: float = 8.0, sigma: float | None = None
) -> tuple[np.ndarray, float]:
    """Isolated one-pixel spikes.

    The residual is the deviation from the chord of the two wavelength neighbours.
    The point must also be a strict local extremum, so the two neighbours of a
    spike are not themselves deleted. A running median is not used: on a steep
    monotone slope that median is the centre sample and the residual collapses.
    When sigma is omitted, it is the robust scale of every residual in y.
    Question 3 supplies the scale from the calibration prefix, so later frames
    cannot move the threshold.
    """
    vector = y.ndim == 1
    data = np.asarray(y, dtype=float)[None, :] if vector else np.asarray(y, dtype=float)
    resid = data[:, 1:-1] - 0.5 * (data[:, :-2] + data[:, 2:])
    if sigma is None:
        centre = float(np.median(resid))
        sigma = 1.4826 * float(np.median(np.abs(resid - centre)))
    sigma = max(float(sigma), 1e-8)
    extremum = (data[:, 1:-1] - data[:, :-2]) * (data[:, 1:-1] - data[:, 2:]) > 0
    mask = np.zeros(data.shape, dtype=bool)
    mask[:, 1:-1] = extremum & (np.abs(resid) > z_cut * sigma)
    # A saturated plateau is censoring, not a spike. Isolated ceiling pixels are.
    if data.ndim == 2:
        mask &= ~long_saturation_mask(data)
    return (mask[0] if vector else mask), sigma


def _fill_spikes(y: np.ndarray, spike: np.ndarray) -> np.ndarray:
    filled = np.array(y, dtype=float, copy=True)
    filled[spike] = np.nan
    index = np.arange(filled.shape[1])
    for i in range(filled.shape[0]):
        good = np.isfinite(filled[i])
        if good.all() or not good.any():
            continue
        filled[i] = np.interp(index, index[good], filled[i, good])
    return filled


def _mills(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    high = z > 30.0
    low = z < -30.0
    out[high] = z[high]
    out[low] = 0.0
    mid = ~high & ~low
    out[mid] = np.exp(norm.logpdf(z[mid]) - norm.logsf(z[mid]))
    return out


SATURATION_LEVEL = 65535.0


def robust_surface(
    y: np.ndarray,
    time: np.ndarray,
    wavelength: np.ndarray,
    n_basis_time: int = 100,
    n_basis_wave: int = 120,
    _expanded: bool = False,
) -> dict:
    """Remove isolated spikes, treat saturation as right censoring, fit the surface."""
    y = np.asarray(y, dtype=float)
    weights = trapezoid_weights(wavelength)
    sqrt_w = np.sqrt(weights)
    spike, sigma_spatial = spatial_spike_mask(y)
    censored = long_saturation_mask(y)
    spike = spike & ~censored

    basis_t = make_orth_basis(time, n_basis_time)
    raw_w, knots_w = bspline_design(wavelength, n_basis_wave)
    weighted_raw = raw_w * sqrt_w[:, None]
    # Build the wavelength basis in the weighted inner product, but keep the
    # unweighted raw design for evaluation on the original intensity scale.
    gram = weighted_raw.T @ weighted_raw
    evals, evecs = np.linalg.eigh(gram)
    keep = evals > 1e-8 * float(np.max(evals))
    whitening = evecs[:, keep] * (1.0 / np.sqrt(evals[keep]))
    penalty = difference_penalty(raw_w.shape[1], 2)
    nu_w, rotation = np.linalg.eigh(whitening.T @ penalty @ whitening)
    nu_w = np.clip(nu_w, 0.0, None)
    transform_w = whitening @ rotation
    orth_w = weighted_raw @ transform_w

    # Saturated runs are missing during the fit. Putting the ceiling value into
    # least squares makes a few censored pixels dominate the square loss and
    # the spline rings. The bound is applied after the fit.
    missing = spike | censored
    y_work = _fill_spikes(y, missing)
    alpha = None
    lam_t = lam_w = edf = None
    sigma = sigma_spatial
    fitted = y_work
    for _ in range(6):
        y_w = y_work * sqrt_w
        rhs = basis_t.orth.T @ y_w @ orth_w
        y_norm = float(np.sum(y_w * y_w))
        lam_t, lam_w, alpha, edf, _ = select_penalty_2d(
            rhs, y_norm, basis_t.nu, nu_w, y.size
        )
        fitted_w = (basis_t.orth @ alpha) @ orth_w.T
        fitted = fitted_w / sqrt_w
        y_work = np.array(y, dtype=float, copy=True)
        y_work[missing] = fitted[missing]
        clean = ~missing
        resid = y[clean] - fitted[clean]
        sigma = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
        sigma = max(sigma, 1e-6)
    n_coef = basis_t.nu.size * nu_w.size
    fitted = np.array(fitted, copy=True)
    fitted[censored] = np.maximum(fitted[censored], SATURATION_LEVEL)
    if edf > 0.85 * n_coef and not _expanded:
        return robust_surface(
            y,
            time,
            wavelength,
            n_basis_time=int(round(n_basis_time * 1.5)),
            n_basis_wave=n_basis_wave,
            _expanded=True,
        )
    return {
        "fitted": fitted,
        "alpha": alpha,
        "lam_time": lam_t,
        "lam_wave": lam_w,
        "edf": edf,
        "spike": spike,
        "censored": censored,
        "sigma_spatial": sigma_spatial,
        "sigma_residual": sigma,
        "basis_time": basis_t,
        "wave_knots": knots_w,
        "wave_transform": transform_w,
        "wave_nu": nu_w,
        "n_spike": int(spike.sum()),
        "n_censored": int(censored.sum()),
    }


def fit_unconstrained_series(
    y: np.ndarray,
    basis: OrthBasis,
    require_positive_acf: bool = False,
    dt: float = 0.5,
) -> dict:
    y = np.asarray(y, dtype=float)
    rhs = basis.orth.T @ y
    y_norm = float(np.dot(y, y))

    def acf_ok(alpha: np.ndarray) -> bool:
        if not require_positive_acf:
            return True
        fitted = basis.curve(alpha)
        flow = np.diff(fitted) / dt
        flow = flow - flow.mean()
        denom = float(np.dot(flow, flow))
        # A nearly constant flow has no one-sample alternation to reject.
        if denom <= 1e-8 * flow.size:
            return True
        acf = float(np.dot(flow[:-1], flow[1:]) / denom)
        return acf > 0.8

    lam, alpha, edf = select_penalty_1d(rhs, y_norm, basis.nu, y.size, acf_ok)
    fitted = basis.curve(alpha)
    resid = y - fitted
    sigma = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
    return {"alpha": alpha, "fitted": fitted, "lambda": lam, "edf": edf, "sigma": max(sigma, 1e-8)}


def huber_refit_series(y: np.ndarray, basis: OrthBasis, pilot: dict, c: float = 1.345) -> dict:
    """One-step Huber pseudo-observation refit at the pilot penalty."""
    sigma = pilot["sigma"]
    fitted = pilot["fitted"]
    resid = y - fitted
    psi = np.clip(resid, -c * sigma, c * sigma)
    pseudo = fitted + psi
    rhs = basis.orth.T @ pseudo
    shrink = 1.0 / (1.0 + pilot["lambda"] * basis.nu)
    alpha = rhs * shrink
    new_fitted = basis.curve(alpha)
    return {
        "alpha": alpha,
        "fitted": new_fitted,
        "lambda": pilot["lambda"],
        "edf": float(np.sum(shrink)),
        "sigma": sigma,
    }


def monotone_refit(
    y: np.ndarray,
    basis: OrthBasis,
    pilot: dict,
    c: float = 1.345,
) -> dict:
    """Refit with nondecreasing raw B-spline coefficients.

    Uniform knots make nondecreasing coefficients a sufficient condition for
    a nonnegative derivative of a cubic B-spline.
    """
    from scipy.optimize import minimize

    sigma = max(pilot["sigma"], 1e-8)
    delta = c * sigma
    penalty = pilot["lambda"] * difference_penalty(basis.raw.shape[1], 2)
    raw = basis.raw

    def beta_of(u: np.ndarray) -> np.ndarray:
        beta = np.empty_like(u)
        beta[0] = u[0]
        if u.size > 1:
            positive = np.where(u[1:] > 30.0, u[1:], np.log1p(np.exp(np.clip(u[1:], -40.0, 30.0))))
            beta[1:] = beta[0] + np.cumsum(positive)
        return beta

    def objective(u: np.ndarray) -> tuple[float, np.ndarray]:
        beta = beta_of(u)
        resid = y - raw @ beta
        abs_r = np.abs(resid)
        quad = abs_r <= delta
        loss = 0.5 * np.sum(resid[quad] ** 2)
        loss += np.sum(delta * (abs_r[~quad] - 0.5 * delta))
        loss += float(beta @ penalty @ beta)
        grad_beta = -raw.T @ np.clip(resid, -delta, delta) + 2.0 * penalty @ beta
        sigmoid = 1.0 / (1.0 + np.exp(-np.clip(u[1:], -40.0, 40.0))) if u.size > 1 else np.array([])
        grad_u = np.empty_like(u)
        tail = np.cumsum(grad_beta[::-1])[::-1]
        grad_u[0] = tail[0]
        if u.size > 1:
            grad_u[1:] = sigmoid * tail[1:]
        return float(loss), grad_u

    start_beta = basis.raw_coefficients(pilot["alpha"])
    increments = np.diff(start_beta)
    u0 = np.empty_like(start_beta)
    u0[0] = start_beta[0]
    safe = np.maximum(increments, 1e-6)
    # Inverse of the softplus used in beta_of.
    u0[1:] = np.where(safe < 20.0, np.log(np.expm1(safe)), safe)

    result = minimize(lambda u: objective(u)[0], u0, jac=lambda u: objective(u)[1], method="L-BFGS-B")
    beta = beta_of(result.x)
    fitted = raw @ beta
    # Express beta in the orthonormal coordinates for derivative helpers.
    # Least squares is unnecessary: store raw coefficients directly.
    return {
        "alpha": pilot["alpha"],
        "raw_coef": beta,
        "fitted": fitted,
        "lambda": pilot["lambda"],
        "edf": pilot["edf"],
        "sigma": sigma,
        "success": bool(result.success),
        "monotone": True,
    }


def series_derivative(basis: OrthBasis, fit: dict, x: np.ndarray) -> np.ndarray:
    if "raw_coef" in fit:
        spline = BSpline(basis.knots, fit["raw_coef"], basis.degree, extrapolate=True)
        return spline.derivative()(x)
    return basis.derivative_values(fit["alpha"], x, order=1)
