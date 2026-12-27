"""Plain NumPy/SciPy versions of the C++ kernels: an independent check in the tests and the baseline in
the benchmark. They minimise the same functions from the same starting points."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.special import ndtr

Array = NDArray[np.float64]
RHO_MAX = 0.999
ETA_FLOOR = 1e-4
REACH = 25.0
HUBER = 0.01


def inverse_price(forward: Array, strike: Array, t: Array, sigma: Array, is_call: NDArray[np.bool_]) -> Array:
    """Coin price of an inverse option, vectorised."""
    s = sigma * np.sqrt(t)
    d1 = np.log(forward / strike) / s + 0.5 * s
    w = np.where(is_call, 1.0, -1.0)
    return w * (ndtr(w * d1) - strike / forward * ndtr(w * (d1 - s)))


def implied_vol(price: Array, forward: Array, strike: Array, t: Array, is_call: NDArray[np.bool_]) -> Array:
    """Vectorised Newton iteration from the inflection point; points that have converged drop out."""
    m = strike / forward
    otm = price - np.maximum(np.where(is_call, 1.0 - m, m - 1.0), 0.0)
    x = np.abs(np.log(m))
    s = np.maximum(np.sqrt(2.0 * x), 1e-3)
    low, high = np.zeros_like(s), np.full_like(s, 20.0)
    left = np.flatnonzero((otm > 0) & (otm < np.minimum(1.0, m)))
    out = np.full_like(s, np.nan)
    for _ in range(100):
        # out-of-the-money coin price in the total volatility s: a call for m > 1, a put otherwise
        mm, si = m[left], s[left]
        w = np.where(mm > 1.0, 1.0, -1.0)
        d1 = -np.log(mm) / si + 0.5 * si
        f = w * (ndtr(w * d1) - mm * ndtr(w * (d1 - si))) - otm[left]
        vega = np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi)
        high[left] = np.where(f > 0, si, high[left])
        low[left] = np.where(f > 0, low[left], si)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            new = si - f / vega
        bad = ~((new > low[left]) & (new < high[left]))
        new[bad] = 0.5 * (low[left] + high[left])[bad]
        s[left] = new
        done = np.abs(new - si) <= 1e-10 * new
        out[left[done]] = new[done]
        left = left[~done]
        if left.size == 0:
            break
    return out / np.sqrt(t)


def _robust(error: Array, weight: Array) -> tuple[Array, Array]:
    """Residual whose half square is the pseudo-Huber loss, and its derivative with respect to ``error``."""
    u = error / HUBER
    q = np.hypot(1.0, u)
    factor = np.sqrt(2.0 / (q + 1.0))
    root = np.sqrt(weight)
    return root * u * factor, root / (q * factor) / HUBER


def _expit(x: Array | float) -> Array:
    return np.asarray(1.0 / (1.0 + np.exp(-x)))


def svi_decode(p: Array, theta: float) -> Array:
    root = np.sqrt(theta)
    b, rho = np.exp(p[1]), RHO_MAX * np.tanh(p[2])
    s = 0.01 * root + (REACH - 0.01) * root * _expit(p[4])
    return np.array([np.exp(p[0]) - b * s * np.sqrt(1 - rho * rho), b, rho, REACH * root * np.tanh(p[3]), s])


def svi_encode(v: Array, theta: float) -> Array:
    a, b, rho, m, s = v
    root = np.sqrt(theta)
    rho = np.clip(rho, -0.99, 0.99)
    u = np.clip((s - 0.01 * root) / ((REACH - 0.01) * root), 1e-4, 0.9)
    return np.array(
        [
            np.log(max(a + b * s * np.sqrt(1 - rho * rho), 1e-12)),
            np.log(max(b, 1e-10)),
            np.arctanh(rho / RHO_MAX),
            np.arctanh(np.clip(m / (REACH * root), -0.9, 0.9)),
            np.log(u / (1 - u)),
        ]
    )


def svi_residuals(p: Array, theta: float, t: float, k: Array, vol: Array, weight: Array) -> tuple[Array, Array]:
    a, b, rho, m, s = svi_decode(p, theta)
    root = np.sqrt(theta)
    u = k - m
    q = np.hypot(u, s)
    c = np.sqrt(1 - rho * rho)
    model = np.sqrt(np.maximum(a + b * (rho * u + q), 1e-14) / t)
    r, slope = _robust(model - vol, weight)
    s0, reach = 0.01 * root, REACH * root
    jac = np.column_stack(
        [
            np.full_like(k, np.exp(p[0])),
            b * (rho * u + q - s * c),
            b * (u + s * rho / c) * RHO_MAX * (1 - (rho / RHO_MAX) ** 2),
            -b * (rho + u / q) * reach * (1 - (m / reach) ** 2),
            b * (s / q - c) * (s - s0) * (reach - s) / (reach - s0),
        ]
    )
    return r, jac * (slope / (2 * model * t))[:, None]


def fit_svi(t: float, k: Array, vol: Array, weight: Array, start: Array, theta: float) -> tuple[Array, float]:
    """Raw SVI (a, b, rho, m, s) and its cost, from the same three starting points as the C++ fit."""
    root, c = np.sqrt(theta), np.sqrt(1 - 0.16)
    starts = [start, *(np.array([0.5 * theta, 0.5 * root, r, 0.0, root * c]) for r in (-0.4, 0.4))]
    args = (theta, t, k, vol, weight)
    fits = [
        least_squares(
            lambda p: svi_residuals(p, *args)[0],
            svi_encode(s, theta),
            jac=lambda p: svi_residuals(p, *args)[1],
            method="lm" if len(k) >= 5 else "trf",
            ftol=1e-8,
            xtol=1e-10,
            gtol=1e-15,
            max_nfev=200,
        )
        for s in starts
    ]
    best = min(fits, key=lambda f: f.cost)
    return svi_decode(best.x, theta), float(best.cost)


def ssvi_decode(p: Array) -> tuple[float, float, float, Array]:
    rho = RHO_MAX * np.tanh(p[0])
    x = ETA_FLOOR + (1 - ETA_FLOOR) * _expit(p[1])
    return rho, float(2 * x / (1 + abs(rho))), float(0.5 * _expit(p[2])), np.cumsum(np.exp(p[3:]))


def ssvi_residuals(
    p: Array, owner: NDArray[np.int64], t: Array, k: Array, vol: Array, weight: Array
) -> tuple[Array, Array]:
    rho, eta, gamma, thetas = ssvi_decode(p)
    th = thetas[owner]
    phi = eta * th**-gamma * (1 + th) ** (gamma - 1)
    y = phi * k
    q = np.sqrt((y + rho) ** 2 + 1 - rho * rho)
    w = 0.5 * th * (1 + rho * y + q)
    model = np.sqrt(np.maximum(w, 1e-14) / t)
    r, slope = _robust(model - vol, weight)
    w_phi = 0.5 * th * k * (rho + (y + rho) / q)
    u = _expit(p[1])
    x = ETA_FLOOR + (1 - ETA_FLOOR) * u
    d_rho = 0.5 * th * y * (1 + 1 / q) - w_phi * phi * (1.0 if rho >= 0 else -1.0) / (1 + abs(rho))
    d_theta = w / th + w_phi * phi * (-gamma / th + (gamma - 1) / (1 + th))
    step = np.exp(p[3:])
    jac = np.column_stack(
        [
            d_rho * RHO_MAX * (1 - (rho / RHO_MAX) ** 2),
            w_phi * phi * (1 - ETA_FLOOR) * u * (1 - u) / x,
            w_phi * phi * (np.log1p(th) - np.log(th)) * gamma * (1 - 2 * gamma),
            np.where(np.arange(len(step)) <= owner[:, None], d_theta[:, None] * step, 0.0),
        ]
    )
    return r, jac * (slope / (2 * model * t))[:, None]


def fit_ssvi(owner: NDArray[np.int64], t: Array, k: Array, vol: Array, weight: Array) -> tuple[Array, float]:
    """Parameters (coordinates of :func:`ssvi_decode`) and cost, from the same two starting points."""
    steps, previous = [], 0.0
    for i in range(owner[-1] + 1):
        sel = owner == i
        atm = float(np.interp(0.0, k[sel], vol[sel]))
        target = max(atm * atm * float(t[sel][0]), previous * 1.0001)
        steps.append(np.log(max(target - previous, 1e-10)))
        previous = target
    args = (owner, t, k, vol, weight)
    fits = [
        least_squares(
            lambda p: ssvi_residuals(p, *args)[0],
            np.array([np.arctanh(r / RHO_MAX), 0.5, 1.0, *steps]),
            jac=lambda p: ssvi_residuals(p, *args)[1],
            method="lm",
            ftol=1e-8,
            xtol=1e-10,
            gtol=1e-15,
            max_nfev=200,
        )
        for r in (-0.3, 0.3)
    ]
    best = min(fits, key=lambda f: f.cost)
    return best.x, float(best.cost)


def ssvi_slice(p: Array, i: int) -> tuple[Array, float]:
    """Expiry ``i`` of an SSVI fit written as raw SVI, and its at-the-money total variance."""
    rho, eta, gamma, thetas = ssvi_decode(p)
    th = float(thetas[i])
    phi = eta * th**-gamma * (1 + th) ** (gamma - 1)
    c = np.sqrt(1 - rho * rho)
    return np.array([0.5 * th * c * c, 0.5 * th * phi, rho, -rho / phi, c / phi]), th
