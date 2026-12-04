"""Raw SVI parameterisation, arbitrage-aware calibration and mispricing detection.

Raw SVI (Gatheral 2004) for the total implied variance w(k) = sigma_BS^2 * T:

    w(k) = a + b * ( rho * (k - m) + sqrt((k - m)^2 + sigma^2) )

Parameter constraints enforced during calibration
    b >= 0, |rho| < 1, sigma > 0
    a + b * sigma * sqrt(1 - rho^2) >= 0              (w(k) >= 0 everywhere)
    b * (1 + |rho|) <= 2                              (Roger Lee moment bound)
and, when `enforce_no_arbitrage` is on, on a dense k-grid:
    g(k) >= 0                                         (Durrleman: no butterfly arbitrage)
    w_T(k) >= w_{T_prev}(k)                           (no calendar-spread arbitrage)

Slices are fitted in increasing maturity so each one is constrained to lie on
or above the previous slice in total variance.
"""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .black_scholes import black76_price, black76_vega


# --------------------------------------------------------------------------- #
# Parameterisation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    @classmethod
    def from_array(cls, x) -> "SVIParams":
        return cls(*map(float, x))

    def to_array(self) -> np.ndarray:
        return np.array([self.a, self.b, self.rho, self.m, self.sigma])

    def w(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.sigma**2))

    def dw(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.b * (self.rho + x / np.sqrt(x * x + self.sigma**2))

    def d2w(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.b * self.sigma**2 / (x * x + self.sigma**2) ** 1.5

    @property
    def min_variance(self) -> float:
        return self.a + self.b * self.sigma * np.sqrt(1.0 - self.rho**2)


def svi_total_variance(k, a, b, rho, m, sigma):
    x = np.asarray(k, dtype=float) - m
    return a + b * (rho * x + np.sqrt(x * x + sigma * sigma))


def durrleman_g_from_params(p: SVIParams, k) -> np.ndarray:
    """Durrleman's butterfly function g(k); density is non-negative iff g >= 0."""
    k = np.asarray(k, dtype=float)
    w, w1, w2 = p.w(k), p.dw(k), p.d2w(k)
    w = np.maximum(w, 1e-14)
    return (1.0 - k * w1 / (2.0 * w)) ** 2 - (w1**2 / 4.0) * (1.0 / w + 0.25) + w2 / 2.0


@dataclass
class SVISlice:
    expiry: str
    T: float
    forward: float
    DF: float
    params: SVIParams
    rmse_vol_pts: float = float("nan")         # weighted RMSE in vol points
    max_abs_err_vol_pts: float = float("nan")
    n_points: int = 0
    k_min: float = float("nan")
    k_max: float = float("nan")
    converged: bool = True
    constraints_ok: bool = True
    message: str = ""

    def total_variance(self, k):
        return self.params.w(k)

    def implied_vol(self, k):
        return np.sqrt(np.maximum(self.params.w(k), 0.0) / self.T)

    def as_dict(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k != "params"}
        d.update(asdict(self.params))
        d["atm_vol"] = float(self.implied_vol(0.0))
        d["min_variance"] = self.params.min_variance
        return d


@dataclass
class SVISurface:
    """Collection of SVI slices with linear-in-total-variance time interpolation.

    For T between two calibrated maturities, w(k, T) is linearly interpolated in
    T at fixed log-moneyness k; this preserves the absence of calendar arbitrage
    of the calibrated slices. Before the first slice w scales as T/T1; after the
    last slice the last smile is extended with constant implied vol.
    """
    slices: list[SVISlice] = field(default_factory=list)

    def __post_init__(self):
        self.slices = sorted(self.slices, key=lambda s: s.T)

    @property
    def maturities(self) -> np.ndarray:
        return np.array([s.T for s in self.slices])

    def total_variance(self, k, T: float):
        Ts = self.maturities
        if T <= Ts[0]:
            return self.slices[0].total_variance(k) * T / Ts[0]
        if T >= Ts[-1]:
            return self.slices[-1].total_variance(k) * T / Ts[-1]
        i = int(np.searchsorted(Ts, T)) - 1
        t0, t1 = Ts[i], Ts[i + 1]
        lam = (T - t0) / (t1 - t0)
        return (1 - lam) * self.slices[i].total_variance(k) + lam * self.slices[i + 1].total_variance(k)

    def implied_vol(self, k, T: float):
        return np.sqrt(np.maximum(self.total_variance(k, T), 0.0) / T)

    def grid(self, k_grid, T_grid) -> np.ndarray:
        """Implied-vol grid of shape (len(T_grid), len(k_grid))."""
        return np.vstack([self.implied_vol(k_grid, T) for T in T_grid])

    def params_frame(self) -> pd.DataFrame:
        return pd.DataFrame([s.as_dict() for s in self.slices])

    def slice_for(self, expiry: str) -> SVISlice:
        for s in self.slices:
            if s.expiry == expiry:
                return s
        raise KeyError(expiry)


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
@dataclass
class CalibrationConfig:
    weighting: str = "vega"            # "vega" | "spread" | "uniform"
    enforce_no_arbitrage: bool = True  # hard g(k) >= 0 and calendar constraints
    robust: bool = True                # second pass down-weighting outliers (Huber)
    huber_z: float = 2.0
    grid_points: int = 81
    grid_extension: float = 0.5        # extend check grid by this fraction of data range each side
    n_starts: int = 3
    maxiter: int = 800


def make_weights(g: pd.DataFrame, scheme: str) -> np.ndarray:
    """Per-quote weights for the IV least-squares objective.

    vega:    w_i = vega_i / max(vega). Minimising sum w_i (sigma_model - sigma_mkt)^2
             with vega weights approximates a price-space fit (dC ~ vega * dsigma)
             while keeping the conditioning of an IV-space fit; deep wings, where a
             vol-point is worth little premium, count less.
    spread:  w_i = 1 / (iv_ask - iv_bid): tighter markets count more.
    uniform: all ones.
    """
    if scheme == "vega":
        v = g["vega"].to_numpy(float)
        w = v / np.nanmax(v)
    elif scheme == "spread":
        s = (g["iv_ask"] - g["iv_bid"]).to_numpy(float)
        s = np.where(np.isfinite(s) & (s > 0), s, np.nanmedian(s[s > 0]) if np.any(s > 0) else 0.01)
        w = 1.0 / np.maximum(s, 1e-4)
        w = w / w.max()
    else:
        w = np.ones(len(g))
    return np.clip(np.nan_to_num(w, nan=0.0), 1e-6, None)


def _initial_guesses(k: np.ndarray, w_mkt: np.ndarray, wts: np.ndarray, n: int) -> list[np.ndarray]:
    """Grid over (rho, m, sigma); (a, b) solved by weighted linear least squares."""
    span = max(k.max() - k.min(), 0.05)
    k_atm = k[np.argmin(w_mkt)]
    cands = []
    for rho in (-0.7, -0.3, 0.0, 0.3):
        for m in (k_atm, 0.0, k_atm + 0.1 * span):
            for sig in (0.05 * span, 0.15 * span, 0.4 * span):
                x = k - m
                f = rho * x + np.sqrt(x * x + sig * sig)
                A = np.column_stack([np.ones_like(f), f]) * np.sqrt(wts)[:, None]
                y = w_mkt * np.sqrt(wts)
                (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
                b = float(np.clip(b, 1e-4, 1.9 / (1 + abs(rho))))
                a = float(max(a, -b * sig * np.sqrt(1 - rho**2) + 1e-8))
                p = np.array([a, b, rho, m, sig])
                err = np.sum(wts * (svi_total_variance(k, *p) - w_mkt) ** 2)
                cands.append((err, p))
    cands.sort(key=lambda t: t[0])
    return [c[1] for c in cands[:n]]


def calibrate_slice(k: np.ndarray, iv: np.ndarray, T: float, weights: np.ndarray,
                    prev: SVISlice | None = None, cfg: CalibrationConfig | None = None,
                    meta: dict | None = None, calendar_grid: np.ndarray | None = None,
                    x0: np.ndarray | None = None) -> SVISlice:
    """Calibrate one raw-SVI smile to market implied vols.

    `calendar_grid` is the k-grid on which w_T >= w_prev is imposed; by default the
    slice's own (extended) grid. `calibrate_surface` passes one common grid so the
    whole surface is calendar-arbitrage-free on the same domain it is checked on.
    """
    cfg = cfg or CalibrationConfig()
    meta = meta or {}
    k, iv, wts = (np.asarray(x, dtype=float) for x in (k, iv, weights))
    w_mkt = iv**2 * T
    wts_n = wts / wts.sum()
    span = max(k.max() - k.min(), 0.05)
    k_grid = np.linspace(k.min() - cfg.grid_extension * span, k.max() + cfg.grid_extension * span, cfg.grid_points)
    cal_grid = k_grid if calendar_grid is None else np.union1d(k_grid, calendar_grid)
    w_prev_grid = prev.total_variance(cal_grid) if prev is not None else None
    vol_scale = max(float(np.average(iv, weights=wts)), 1e-3)

    def objective(x):
        w_model = np.maximum(svi_total_variance(k, *x), 1e-12)
        err = (np.sqrt(w_model / T) - iv) / vol_scale  # relative vol error
        return float(np.sum(wts_n * err * err)) * 1e4

    G_MARGIN = 1e-3  # small safety margin so g stays >= 0 between grid points
    VERTEX_OFFSETS = np.array([-3.0, -2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0, 3.0])
    enforce = cfg.enforce_no_arbitrage

    def constraint_vector(x):
        """All inequality constraints stacked into one vector (>= 0), so SLSQP
        needs a single finite-difference Jacobian per iteration."""
        a, b, rho, m, sig = x
        parts = [np.array([a + b * sig * np.sqrt(max(1 - rho**2, 0.0)) - 1e-10,  # w >= 0
                           2.0 - b * (1 + rho), 2.0 - b * (1 - rho)])]           # Lee bound
        if enforce:
            # Fixed grid plus points that track the smile's vertex, so a narrow
            # kink (small sigma) cannot hide a g < 0 dip between grid nodes.
            k_eval = np.concatenate([k_grid, m + sig * VERTEX_OFFSETS])
            parts.append(durrleman_g_from_params(SVIParams.from_array(x), k_eval) - G_MARGIN)
            if w_prev_grid is not None:
                parts.append(svi_total_variance(cal_grid, *x) - w_prev_grid)
        return np.concatenate(parts)

    cons = [{"type": "ineq", "fun": constraint_vector}]

    w_max = float(w_mkt.max())
    sigma_min = max(1e-3, 2.0 * (k_grid[1] - k_grid[0]))  # no sub-grid kinks
    bounds = [(-w_max, 2 * w_max), (1e-6, 2.0), (-0.999, 0.999),
              (k.min() - span, k.max() + span), (sigma_min, 2.0 * span + 0.5)]

    starts = [np.asarray(x0, float)] if x0 is not None else _initial_guesses(k, w_mkt, wts, cfg.n_starts)
    if prev is not None and x0 is None:
        # Previous slice scaled to this maturity's ATM level is often an excellent start.
        pp = prev.params.to_array().copy()
        scale = np.interp(0.0, k, w_mkt) / max(prev.total_variance(0.0), 1e-12)
        pp[0] *= scale
        pp[1] *= scale
        starts.insert(0, pp)

    def feasible(x, tol=-1e-7) -> bool:
        return bool(np.min(constraint_vector(x)) >= tol)

    best, best_val, best_ok, msg = None, np.inf, False, ""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for x0 in starts:
            x0 = np.array([np.clip(v, lo, hi) for v, (lo, hi) in zip(x0, bounds)])
            res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=cons,
                           options={"maxiter": cfg.maxiter, "ftol": 1e-12})
            ok = feasible(res.x)
            val = objective(res.x)
            # Prefer feasible solutions; among equals prefer lower objective.
            if (ok and not best_ok) or (ok == best_ok and val < best_val):
                best, best_val, best_ok, msg = res.x, val, ok, res.message

    p = SVIParams.from_array(best)
    err_pts = (np.sqrt(np.maximum(p.w(k), 0) / T) - iv) * 100
    return SVISlice(expiry=meta.get("expiry", ""), T=T, forward=meta.get("forward", np.nan),
                    DF=meta.get("DF", np.exp(0.0)), params=p,
                    rmse_vol_pts=float(np.sqrt(np.sum(wts_n * err_pts**2))),
                    max_abs_err_vol_pts=float(np.max(np.abs(err_pts))),
                    n_points=len(k), k_min=float(k.min()), k_max=float(k.max()),
                    converged=bool(np.isfinite(best_val)), constraints_ok=bool(best_ok), message=str(msg))


def _robust_z(resid: np.ndarray, floor: float) -> np.ndarray:
    med = np.median(resid)
    mad = 1.4826 * np.median(np.abs(resid - med))
    return (resid - med) / max(mad, floor)


def calibrate_surface(chain: pd.DataFrame, cfg: CalibrationConfig | None = None) -> SVISurface:
    """Fit every expiry in increasing T. `chain` must hold the columns from
    `black_scholes.add_implied_vols`."""
    cfg = cfg or CalibrationConfig()
    slices: list[SVISlice] = []
    prev = None
    lo, hi = float(chain["k"].min()), float(chain["k"].max())
    span = hi - lo
    # Same domain as arbitrage.default_k_grid, so the post-fit calendar check agrees.
    cal_grid = np.linspace(lo - cfg.grid_extension * span, hi + cfg.grid_extension * span, 241)
    for expiry, g in sorted(chain.groupby("expiry"), key=lambda kv: kv[1]["T"].iloc[0]):
        g = g.sort_values("k")
        T = float(g["T"].median())
        k, iv = g["k"].to_numpy(), g["iv_mid"].to_numpy()
        wts = make_weights(g, cfg.weighting)
        meta = dict(expiry=expiry, forward=float(g["forward"].iloc[0]), DF=float(g["DF"].iloc[0]))
        s = calibrate_slice(k, iv, T, wts, prev, cfg, meta, cal_grid)
        if cfg.robust and len(k) >= 8:
            resid = (iv - s.implied_vol(k)) * 100
            z = _robust_z(resid, floor=0.05)
            huber = np.where(np.abs(z) <= cfg.huber_z, 1.0, (cfg.huber_z / np.maximum(np.abs(z), 1e-12)) ** 2)
            s2 = calibrate_slice(k, iv, T, wts * huber, prev, cfg, meta, cal_grid, x0=s.params.to_array())
            if s2.constraints_ok or not s.constraints_ok:
                s = s2
        slices.append(s)
        prev = s
    return SVISurface(slices)


# --------------------------------------------------------------------------- #
# Mispricing detection
# --------------------------------------------------------------------------- #
def detect_mispricings(chain: pd.DataFrame, surface: SVISurface, z_threshold: float = 3.0,
                       min_vol_pts: float = 1.0, require_outside_spread: bool = True) -> pd.DataFrame:
    """Compare every quote with the fitted (arbitrage-free) surface.

    Adds: iv_model, resid_vol_pts (market - model), resid_in_spreads (residual /
    bid-ask half-width in vol), z_score (robust z of resid_in_spreads, per expiry),
    model_price, price_edge (mid - model), edge_in_vega (price_edge / vega per vol-pt),
    outside_spread (model price outside [bid, ask]), mispriced, signal.
    RICH = market IV above the surface (sell candidate); CHEAP = below (buy candidate).
    """
    out = chain.copy()
    out["iv_model"] = np.nan
    for s in surface.slices:
        m = out["expiry"] == s.expiry
        out.loc[m, "iv_model"] = s.implied_vol(out.loc[m, "k"].to_numpy())
    out["resid_vol_pts"] = (out["iv_mid"] - out["iv_model"]) * 100
    # Scale residuals by each quote's own bid-ask half-width in vol so wide wing
    # quotes need a bigger miss to be flagged; then robust-z per expiry (median/MAD).
    half = ((out["iv_ask"] - out["iv_bid"]) * 50).where(lambda h: h > 0)
    half = half.fillna(half.groupby(out["expiry"]).transform("median")).fillna(half.median()).fillna(1.0)
    out["resid_in_spreads"] = out["resid_vol_pts"] / np.maximum(half, 0.05)
    out["z_score"] = out.groupby("expiry")["resid_in_spreads"].transform(
        lambda r: _robust_z(r.to_numpy(), floor=0.1))
    out["model_price"] = black76_price(out["forward"], out["strike"], out["T"], out["DF"],
                                       out["iv_model"], out["is_call"].to_numpy())
    out["price_edge"] = out["mid"] - out["model_price"]
    out["vega_model"] = black76_vega(out["forward"], out["strike"], out["T"], out["DF"], out["iv_model"])
    out["outside_spread"] = (out["model_price"] < out["bid"]) | (out["model_price"] > out["ask"])
    flag = (out["z_score"].abs() >= z_threshold) & (out["resid_vol_pts"].abs() >= min_vol_pts)
    if require_outside_spread:
        flag &= out["outside_spread"]
    out["mispriced"] = flag
    out["signal"] = np.where(~flag, "", np.where(out["resid_vol_pts"] > 0, "RICH - sell", "CHEAP - buy"))
    return out
