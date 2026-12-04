"""Black-Scholes / Black-76 pricing, Greeks and a robust Brent implied-vol solver.

All core functions are written in *forward* terms (Black-76):

    C = DF * (F N(d1) - K N(d2)),   P = DF * (K N(-d2) - F N(-d1))
    d1 = (ln(F/K) + 0.5 sigma^2 T) / (sigma sqrt(T)),  d2 = d1 - sigma sqrt(T)

with F the forward for the expiry and DF = exp(-r T) the discount factor.
Spot-based Black-Scholes-Merton is the special case F = S exp((r - q) T).
Working with the forward lets the engine use a parity-implied forward, which
absorbs discrete dividends / index carry that a flat `q` gets wrong.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

SQRT_2PI = math.sqrt(2.0 * math.pi)
IV_LOWER = 1e-4
IV_UPPER = 5.0


# --------------------------------------------------------------------------- #
# Vectorised pricing & Greeks
# --------------------------------------------------------------------------- #
def _d1_d2(F, K, T, sigma):
    F, K, T, sigma = (np.asarray(x, dtype=float) for x in (F, K, T, sigma))
    vsqrt = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * vsqrt**2) / vsqrt
    return d1, d1 - vsqrt


def black76_price(F, K, T, DF, sigma, is_call):
    """Vectorised Black-76 price. `is_call` is a bool or bool array."""
    F, K, T, DF, sigma = (np.asarray(x, dtype=float) for x in (F, K, T, DF, sigma))
    is_call = np.asarray(is_call, dtype=bool)
    d1, d2 = _d1_d2(F, K, T, sigma)
    call = DF * (F * norm.cdf(d1) - K * norm.cdf(d2))
    put = DF * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
    price = np.where(is_call, call, put)
    # Zero vol / zero time -> discounted intrinsic.
    intrinsic = DF * np.where(is_call, np.maximum(F - K, 0.0), np.maximum(K - F, 0.0))
    degenerate = ~np.isfinite(d1) | (sigma * np.sqrt(T) <= 0)
    return np.where(degenerate, intrinsic, price)


def bs_price(S, K, T, r, q, sigma, is_call):
    """Spot-based Black-Scholes-Merton price with continuous yield q."""
    T = np.asarray(T, dtype=float)
    F = np.asarray(S, dtype=float) * np.exp((r - q) * T)
    return black76_price(F, K, T, np.exp(-r * T), sigma, is_call)


def black76_vega(F, K, T, DF, sigma):
    """dPrice/dSigma (per 1.00 vol, i.e. per 100 vol points)."""
    d1, _ = _d1_d2(F, K, T, sigma)
    return np.asarray(DF) * np.asarray(F) * norm.pdf(d1) * np.sqrt(np.asarray(T, dtype=float))


def black76_delta(F, K, T, DF, sigma, is_call):
    """Forward delta, discounted (dPrice/dF * DF-adjusted to spot via caller if needed)."""
    d1, _ = _d1_d2(F, K, T, sigma)
    return np.asarray(DF) * np.where(np.asarray(is_call, bool), norm.cdf(d1), norm.cdf(d1) - 1.0)


def black76_gamma(F, K, T, DF, sigma):
    d1, _ = _d1_d2(F, K, T, sigma)
    return np.asarray(DF) * norm.pdf(d1) / (np.asarray(F) * np.asarray(sigma) * np.sqrt(np.asarray(T, dtype=float)))


# --------------------------------------------------------------------------- #
# Scalar pricer used inside the root finder (math module is ~50x faster
# than numpy on scalars, and Brent calls it ~10-40 times per option).
# --------------------------------------------------------------------------- #
def _ncdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _black76_scalar(F: float, K: float, T: float, DF: float, sigma: float, is_call: bool) -> float:
    vsqrt = sigma * math.sqrt(T)
    if vsqrt <= 0.0:
        return DF * (max(F - K, 0.0) if is_call else max(K - F, 0.0))
    d1 = (math.log(F / K) + 0.5 * vsqrt * vsqrt) / vsqrt
    d2 = d1 - vsqrt
    if is_call:
        return DF * (F * _ncdf(d1) - K * _ncdf(d2))
    return DF * (K * _ncdf(-d2) - F * _ncdf(-d1))


def no_arbitrage_bounds(F: float, K: float, DF: float, is_call: bool) -> tuple[float, float]:
    """Model-free price bounds: discounted intrinsic <= price < DF*F (call) or DF*K (put)."""
    if is_call:
        return DF * max(F - K, 0.0), DF * F
    return DF * max(K - F, 0.0), DF * K


def implied_vol(price: float, F: float, K: float, T: float, DF: float, is_call: bool,
                lo: float = IV_LOWER, hi: float = IV_UPPER, xtol: float = 1e-10) -> float:
    """Implied volatility by Brent's method on a bracketing interval.

    Returns NaN when the price is outside model-free arbitrage bounds or when
    no root exists in [lo, hi] (after one expansion of the upper bound).
    """
    if not (np.isfinite(price) and np.isfinite(F) and np.isfinite(K) and T > 0 and F > 0 and K > 0):
        return float("nan")
    lower, upper = no_arbitrage_bounds(F, K, DF, is_call)
    if price <= lower + 1e-12 or price >= upper:
        return float("nan")

    def f(sig: float) -> float:
        return _black76_scalar(F, K, T, DF, sig, is_call) - price

    f_lo, f_hi = f(lo), f(hi)
    if f_lo > 0:  # price is below the lowest-vol price: effectively zero time value
        return float("nan")
    if f_hi < 0:
        hi = 10.0
        if f(hi) < 0:
            return float("nan")
    try:
        return float(brentq(f, lo, hi, xtol=xtol, maxiter=200))
    except (ValueError, RuntimeError):
        return float("nan")


def implied_vol_vec(prices, F, K, T, DF, is_call) -> np.ndarray:
    """Element-wise implied vol over broadcastable arrays."""
    b = np.broadcast_arrays(*(np.asarray(x) for x in (prices, F, K, T, DF, is_call)))
    out = np.empty(b[0].shape, dtype=float)
    for idx in np.ndindex(out.shape):
        p, f, k, t, d, c = (x[idx] for x in b)
        out[idx] = implied_vol(float(p), float(f), float(k), float(t), float(d), bool(c))
    return out


def add_implied_vols(df: pd.DataFrame) -> pd.DataFrame:
    """Add iv_bid / iv_mid / iv_ask / vega / total_var columns to a cleaned chain.

    Expects the columns produced by `data_loader.clean_chain`: forward, DF, T,
    strike, is_call, bid, ask, mid. Rows whose mid IV cannot be solved are dropped.
    """
    out = df.copy()
    args = (out["forward"].to_numpy(), out["strike"].to_numpy(), out["T"].to_numpy(),
            out["DF"].to_numpy(), out["is_call"].to_numpy())
    out["iv_mid"] = implied_vol_vec(out["mid"].to_numpy(), *args)
    out["iv_bid"] = implied_vol_vec(out["bid"].to_numpy(), *args)
    out["iv_ask"] = implied_vol_vec(out["ask"].to_numpy(), *args)
    out = out[np.isfinite(out["iv_mid"])].copy()
    out["vega"] = black76_vega(out["forward"], out["strike"], out["T"], out["DF"], out["iv_mid"])
    out["total_var"] = out["iv_mid"] ** 2 * out["T"]
    return out.reset_index(drop=True)
