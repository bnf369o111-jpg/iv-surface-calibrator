"""Static-arbitrage diagnostics and risk-neutral densities.

* Butterfly (strike) arbitrage: Durrleman's condition g(k) >= 0 on each SVI slice,
  plus a model-free convexity check on market call prices.
* Calendar arbitrage: total implied variance w(k, T) must be non-decreasing in T
  at every fixed log-moneyness k (fitted slices and raw market quotes).
* Breeden-Litzenberger: q(K) = exp(rT) d^2C/dK^2, both in closed form from SVI
  (Gatheral's formula via g(k)) and by finite differences on model call prices.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .black_scholes import black76_price
from .svi import SVISlice, SVISurface, durrleman_g_from_params

TOL = 1e-7  # total-variance / g(k) tolerance for numerical noise


def durrleman_g(s: SVISlice, k) -> np.ndarray:
    return durrleman_g_from_params(s.params, k)


def default_k_grid(surface: SVISurface, n: int = 241, extension: float = 0.5) -> np.ndarray:
    lo = min(s.k_min for s in surface.slices)
    hi = max(s.k_max for s in surface.slices)
    span = hi - lo
    return np.linspace(lo - extension * span, hi + extension * span, n)


def _violation_ranges(k: np.ndarray, bad: np.ndarray) -> str:
    if not bad.any():
        return ""
    ranges, start = [], None
    for i, b in enumerate(bad):
        if b and start is None:
            start = i
        if (not b or i == len(bad) - 1) and start is not None:
            end = i if b else i - 1
            ranges.append(f"[{k[start]:+.3f}, {k[end]:+.3f}]")
            start = None
    return ", ".join(ranges)


# --------------------------------------------------------------------------- #
# Butterfly
# --------------------------------------------------------------------------- #
def butterfly_check(surface: SVISurface, k_grid: np.ndarray | None = None, per_slice_grid: bool = True,
                    extension: float = 0.5, n: int = 241) -> pd.DataFrame:
    """Durrleman g(k) per slice. By default each slice is tested on its own data
    range extended by `extension` x range on each side (the region the slice is
    used for); pass `k_grid` to test all slices on one common grid."""
    rows = []
    for s in surface.slices:
        if k_grid is None or per_slice_grid:
            span = s.k_max - s.k_min
            kg = np.linspace(s.k_min - extension * span, s.k_max + extension * span, n)
        else:
            kg = k_grid
        g = durrleman_g(s, kg)
        bad = g < -TOL
        i = int(np.argmin(g))
        rows.append(dict(expiry=s.expiry, T=s.T, min_g=float(g[i]), k_at_min_g=float(kg[i]),
                         n_violations=int(bad.sum()), violation_ranges=_violation_ranges(kg, bad),
                         arbitrage_free=not bad.any()))
    return pd.DataFrame(rows)


def market_butterfly_check(chain: pd.DataFrame) -> pd.DataFrame:
    """Model-free, *tradeable* static-arbitrage check on market quotes.

    Puts are converted to calls by parity (C = P + DF (F - K)). For each strike
    triplet K1 < K2 < K3 a butterfly long lam*C(K1) + (1-lam)*C(K3), short C(K2),
    lam = (K3-K2)/(K3-K1), has non-negative payoff, so it must cost >= 0. We flag it
    only when it can be *bought for a credit* (wings at ask, body at bid), i.e. a real
    arbitrage, not just noise in mids. Same for call spreads (monotonicity in K).
    """
    cols = ["expiry", "strike", "type", "arb_credit"]
    rows = []
    for expiry, g in chain.groupby("expiry"):
        g = g.sort_values("strike").drop_duplicates("strike")
        if len(g) < 3:
            continue
        F, DF = float(g["forward"].iloc[0]), float(g["DF"].iloc[0])
        K = g["strike"].to_numpy()
        adj = np.where(g["is_call"], 0.0, DF * (F - K))
        bid, ask = g["bid"].to_numpy() + adj, g["ask"].to_numpy() + adj
        for i in range(1, len(K) - 1):
            lam = (K[i + 1] - K[i]) / (K[i + 1] - K[i - 1])
            cost = lam * ask[i - 1] + (1 - lam) * ask[i + 1] - bid[i]
            if cost < -1e-9:
                rows.append(dict(expiry=expiry, strike=K[i], type="butterfly (convexity)", arb_credit=-cost))
        for i in range(len(K) - 1):
            # Bull call spread long C(K_i) short C(K_i+1) pays >= 0: must cost >= 0 ...
            cost = ask[i] - bid[i + 1]
            if cost < -1e-9:
                rows.append(dict(expiry=expiry, strike=K[i], type="call spread (monotonicity)", arb_credit=-cost))
            # ... and pays <= DF*(K_i+1 - K_i): must cost <= that.
            credit = bid[i] - ask[i + 1] - DF * (K[i + 1] - K[i])
            if credit > 1e-9:
                rows.append(dict(expiry=expiry, strike=K[i], type="call spread (slope > -1)", arb_credit=credit))
    return pd.DataFrame(rows, columns=cols)


# --------------------------------------------------------------------------- #
# Calendar
# --------------------------------------------------------------------------- #
def calendar_check(surface: SVISurface, k_grid: np.ndarray | None = None) -> pd.DataFrame:
    """For consecutive slices, w_{i+1}(k) - w_i(k) must be >= 0 on the grid."""
    k_grid = default_k_grid(surface) if k_grid is None else k_grid
    rows = []
    for s0, s1 in zip(surface.slices[:-1], surface.slices[1:]):
        diff = s1.total_variance(k_grid) - s0.total_variance(k_grid)
        bad = diff < -TOL
        i = int(np.argmin(diff))
        rows.append(dict(expiry_near=s0.expiry, expiry_far=s1.expiry, T_near=s0.T, T_far=s1.T,
                         min_w_diff=float(diff[i]), k_at_min=float(k_grid[i]),
                         n_violations=int(bad.sum()), violation_ranges=_violation_ranges(k_grid, bad),
                         arbitrage_free=not bad.any()))
    return pd.DataFrame(rows)


def market_calendar_check(chain: pd.DataFrame, n: int = 101) -> pd.DataFrame:
    """Calendar check on raw market total variance, interpolated linearly in k over
    the overlapping k-range of consecutive expiries."""
    exps = chain.groupby("expiry")["T"].median().sort_values()
    rows = []
    for e0, e1 in zip(exps.index[:-1], exps.index[1:]):
        g0 = chain[chain["expiry"] == e0].sort_values("k")
        g1 = chain[chain["expiry"] == e1].sort_values("k")
        lo, hi = max(g0["k"].min(), g1["k"].min()), min(g0["k"].max(), g1["k"].max())
        if hi <= lo:
            continue
        kg = np.linspace(lo, hi, n)
        w0 = np.interp(kg, g0["k"], g0["total_var"])
        w1 = np.interp(kg, g1["k"], g1["total_var"])
        diff = w1 - w0
        bad = diff < -TOL
        rows.append(dict(expiry_near=e0, expiry_far=e1, min_w_diff=float(diff.min()),
                         k_at_min=float(kg[int(np.argmin(diff))]), n_violations=int(bad.sum()),
                         violation_ranges=_violation_ranges(kg, bad), arbitrage_free=not bad.any()))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Breeden-Litzenberger density
# --------------------------------------------------------------------------- #
def risk_neutral_density(s: SVISlice, n: int = 401, n_sd: float = 5.0) -> pd.DataFrame:
    """Risk-neutral density of S_T for one slice.

    analytic: p(k) = g(k) / sqrt(2 pi w) * exp(-d2^2 / 2), d2 = -k/sqrt(w) - sqrt(w)/2,
              and q(K) = p(k) / K  (Gatheral & Jacquier 2014).
    numeric:  Breeden-Litzenberger q(K) = exp(rT) d^2 C / dK^2 by central differences
              on SVI-implied Black-76 call prices.
    """
    w_atm = max(float(s.total_variance(0.0)), 1e-8)
    sd = np.sqrt(w_atm)
    k = np.linspace(-n_sd * sd * 1.3, n_sd * sd, n)  # extra room on the (fat) left tail
    K = s.forward * np.exp(k)

    w = np.maximum(s.total_variance(k), 1e-12)
    sw = np.sqrt(w)
    d2 = -k / sw - sw / 2.0
    g = durrleman_g(s, k)
    p_k = g / np.sqrt(2 * np.pi * w) * np.exp(-0.5 * d2**2)
    q_analytic = p_k / K

    # Finite-difference Breeden-Litzenberger on a uniform strike grid.
    Ku = np.linspace(K.min(), K.max(), n)
    h = Ku[1] - Ku[0]
    ku = np.log(Ku / s.forward)
    vol = np.sqrt(np.maximum(s.total_variance(ku), 1e-12) / s.T)
    C = black76_price(s.forward, Ku, s.T, s.DF, vol, True)
    q_num = np.full_like(Ku, np.nan)
    q_num[1:-1] = (C[2:] - 2 * C[1:-1] + C[:-2]) / h**2 / s.DF
    q_num_on_K = np.interp(K, Ku, q_num)

    return pd.DataFrame(dict(expiry=s.expiry, T=s.T, k=k, strike=K, g=g,
                             density_analytic=q_analytic, density_bl=q_num_on_K))


@dataclass
class DensityStats:
    expiry: str
    integral: float
    mean: float
    forward: float
    min_density: float
    negative_mass: float


def density_stats(dens: pd.DataFrame, forward: float) -> DensityStats:
    K = dens["strike"].to_numpy()
    q = dens["density_analytic"].to_numpy()
    integral = float(np.trapezoid(q, K))
    mean = float(np.trapezoid(q * K, K) / integral) if integral > 0 else float("nan")
    neg = float(np.trapezoid(np.minimum(q, 0), K))
    return DensityStats(expiry=str(dens["expiry"].iloc[0]), integral=integral, mean=mean,
                        forward=forward, min_density=float(q.min()), negative_mass=neg)


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
def arbitrage_report(surface: SVISurface, chain: pd.DataFrame | None = None) -> dict:
    fly = butterfly_check(surface)
    cal = calendar_check(surface)
    report = dict(butterfly=fly, calendar=cal,
                  surface_arbitrage_free=bool(fly["arbitrage_free"].all() and
                                              (cal.empty or cal["arbitrage_free"].all())))
    if chain is not None:
        report["market_butterfly"] = market_butterfly_check(chain)
        report["market_calendar"] = market_calendar_check(chain)
    return report
