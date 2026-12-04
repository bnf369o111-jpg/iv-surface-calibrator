"""Option-chain ingestion, synthetic chain generation, cleaning and filtering.

Canonical long format used throughout the engine (one row per option):

    expiry (date, optional) | T (years) | strike | option_type ('C'/'P')
    bid | ask | last (optional) | volume | open_interest

`load_option_chain_csv` maps common header spellings (Yahoo/IBKR/OptionMetrics
style, NSE style "CE"/"PE", "Strike Price", "LTP", "OI" ...) onto that format.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from .black_scholes import black76_price, black76_vega

# --------------------------------------------------------------------------- #
# CSV ingestion
# --------------------------------------------------------------------------- #
COLUMN_ALIASES: dict[str, list[str]] = {
    "strike": ["strike", "strike_price", "strikeprice", "k", "strike_px"],
    "option_type": ["option_type", "type", "call_put", "callput", "cp", "right", "optiontype",
                    "put_call", "putcall", "opt_type", "instrument_type", "cp_flag"],
    "expiry": ["expiry", "expiration", "expiry_date", "expiration_date", "maturity",
               "exp_date", "expirydate", "exdate", "exp"],
    "T": ["t", "tau", "time_to_expiry", "ttm", "years_to_expiry", "t_years"],
    "dte": ["dte", "days", "days_to_expiry", "days_to_expiration"],
    "bid": ["bid", "bid_price", "bidprice", "best_bid", "bid_px"],
    "ask": ["ask", "offer", "ask_price", "askprice", "best_ask", "offer_price", "ask_px"],
    "last": ["last", "ltp", "last_price", "lastprice", "close", "price", "mark", "mid",
             "settle", "settlement_price"],
    "volume": ["volume", "vol", "traded_volume", "contracts", "no_of_contracts"],
    "open_interest": ["open_interest", "oi", "openinterest", "open_int"],
    "underlying": ["underlying_price", "spot", "underlying", "underlying_value",
                   "underlyinglast", "underlying_last", "s"],
}

_CALL_TOKENS = {"c", "call", "calls", "ce"}
_PUT_TOKENS = {"p", "put", "puts", "pe"}


def _normalise_header(h: str) -> str:
    h = str(h).strip().lower()
    h = re.sub(r"[\s\-./]+", "_", h)
    return re.sub(r"[^a-z0-9_]", "", h).strip("_")


def _to_numeric(s: pd.Series) -> pd.Series:
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        s = s.astype(str).str.replace(",", "", regex=False).str.strip()
        s = s.replace({"-": np.nan, "": np.nan, "nan": np.nan, "None": np.nan})
    return pd.to_numeric(s, errors="coerce")


@dataclass
class LoadResult:
    chain: pd.DataFrame
    detected_spot: float | None = None
    warnings: list[str] = field(default_factory=list)


def load_option_chain_csv(source, valuation_date: date | None = None) -> LoadResult:
    """Read a long-format option chain CSV into the canonical format.

    `source` may be a path, a file-like object, or raw bytes. Time to expiry is
    taken from a T column, else a DTE column, else expiry dates relative to
    `valuation_date` (default: today).
    """
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    raw = pd.read_csv(source)
    raw.columns = [_normalise_header(c) for c in raw.columns]

    mapping: dict[str, str] = {}
    for canon, aliases in COLUMN_ALIASES.items():
        for a in aliases:
            if a in raw.columns and a not in mapping.values():
                mapping[canon] = a
                break
    warnings: list[str] = []

    missing = [c for c in ("strike", "option_type") if c not in mapping]
    if missing:
        raise ValueError(f"CSV is missing required column(s): {missing}. Found: {list(raw.columns)}")
    if not ({"bid", "ask"} <= mapping.keys() or "last" in mapping):
        raise ValueError("CSV needs bid & ask columns, or a last/price/mid column.")
    if not ({"T", "dte", "expiry"} & mapping.keys()):
        raise ValueError("CSV needs one of: expiry date, DTE (days) or T (years) column.")

    df = pd.DataFrame(index=raw.index)
    df["strike"] = _to_numeric(raw[mapping["strike"]])
    cp = raw[mapping["option_type"]].astype(str).str.strip().str.lower()
    df["option_type"] = np.where(cp.isin(_CALL_TOKENS), "C", np.where(cp.isin(_PUT_TOKENS), "P", None))
    bad_type = df["option_type"].isna().sum()
    if bad_type:
        warnings.append(f"{bad_type} rows had an unrecognised option type and were dropped.")

    for col in ("bid", "ask", "last", "volume", "open_interest"):
        df[col] = _to_numeric(raw[mapping[col]]) if col in mapping else np.nan

    valuation_date = valuation_date or date.today()
    if "T" in mapping:
        df["T"] = _to_numeric(raw[mapping["T"]])
        df["expiry"] = [valuation_date + timedelta(days=float(t) * 365.0) if np.isfinite(t) else pd.NaT
                        for t in df["T"]]
    elif "dte" in mapping:
        dte = _to_numeric(raw[mapping["dte"]])
        df["T"] = dte / 365.0
        df["expiry"] = [valuation_date + timedelta(days=float(d)) if np.isfinite(d) else pd.NaT for d in dte]
    else:
        exp = pd.to_datetime(raw[mapping["expiry"]], errors="coerce", dayfirst=False, format="mixed")
        if exp.isna().mean() > 0.5:  # e.g. NSE "28-Nov-2024" style -> retry day-first
            exp = pd.to_datetime(raw[mapping["expiry"]], errors="coerce", dayfirst=True, format="mixed")
        df["expiry"] = exp.dt.date
        val = pd.Timestamp(valuation_date)
        df["T"] = (exp - val).dt.total_seconds() / (365.0 * 86400.0)
        # Treat expiries as end-of-day (Indian & US index options settle at close).
        df["T"] = df["T"] + (15.5 / 24.0) / 365.0

    detected_spot = None
    if "underlying" in mapping:
        u = _to_numeric(raw[mapping["underlying"]]).dropna()
        if len(u):
            detected_spot = float(u.median())

    df = df.dropna(subset=["strike", "option_type", "T"]).reset_index(drop=True)
    df["expiry"] = df["expiry"].astype(str)
    return LoadResult(chain=df, detected_spot=detected_spot, warnings=warnings)


# --------------------------------------------------------------------------- #
# Synthetic chain (SSVI ground truth -> arbitrage-free by construction)
# --------------------------------------------------------------------------- #
@dataclass
class SyntheticTruth:
    """Ground-truth SSVI parameters used to generate a synthetic chain."""
    rho: float
    eta: float
    gamma: float
    atm_vol: dict[str, float]
    mispriced: pd.DataFrame


def ssvi_total_variance(k, theta, rho, eta, gamma):
    """Gatheral-Jacquier SSVI with power-law phi; arbitrage-free if eta(1+|rho|) <= 2, gamma in (0, 0.5]."""
    phi = eta / (theta**gamma * (1.0 + theta) ** (1.0 - gamma))
    return 0.5 * theta * (1.0 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1.0 - rho**2))


def _nice_strike_step(spot: float) -> float:
    raw = spot * 0.0025
    mag = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return float(m * mag)
    return float(10 * mag)


def generate_synthetic_chain(spot: float = 22_000.0, r: float = 0.065, q: float = 0.012,
                             expiry_days: tuple[int, ...] = (7, 14, 30, 60, 91, 182, 365),
                             rho: float = -0.65, eta: float = 1.1, gamma: float = 0.42,
                             atm_vol_short: float = 0.165, atm_vol_long: float = 0.135,
                             noise_vol_pts: float = 0.25, half_spread_vol_pts: float = 0.6,
                             n_mispriced: int = 8, mispricing_vol_pts: tuple[float, float] = (2.5, 5.0),
                             tick: float = 0.05, seed: int = 7,
                             valuation_date: date | None = None) -> tuple[pd.DataFrame, SyntheticTruth]:
    """Realistic index option chain (NIFTY-like defaults) from an SSVI surface.

    Adds IV noise, bid/ask spreads, tick rounding, wing-decaying volume/OI and a
    handful of deliberately mispriced OTM strikes (`injected_mispricing` = True)
    so the detector can be validated against known answers.
    """
    rng = np.random.default_rng(seed)
    valuation_date = valuation_date or date.today()
    step = _nice_strike_step(spot)
    rows = []
    atm_vols = {}
    for d in expiry_days:
        T = d / 365.0
        atm = atm_vol_long + (atm_vol_short - atm_vol_long) * np.exp(-T / 0.25)
        theta = atm**2 * T
        F = spot * np.exp((r - q) * T)
        DF = np.exp(-r * T)
        sd = atm * np.sqrt(T)
        k_lo, k_hi = max(-4.0 * sd, -0.45), min(3.0 * sd, 0.35)
        strikes = np.unique(np.round(F * np.exp(np.linspace(k_lo, k_hi, 70)) / step) * step)
        k = np.log(strikes / F)
        w = ssvi_total_variance(k, theta, rho, eta, gamma)
        true_iv = np.sqrt(w / T)
        expiry = (valuation_date + timedelta(days=int(d))).isoformat()
        atm_vols[expiry] = float(atm)
        for K, kk, iv in zip(strikes, k, true_iv):
            for cp in ("C", "P"):
                rows.append(dict(expiry=expiry, T=T, strike=float(K), option_type=cp,
                                 true_iv=float(iv), k_true=float(kk), F_true=F, DF=DF))
    df = pd.DataFrame(rows)

    # Wing-scaled IV noise (quotes are noisier away from the money).
    wing = 1.0 + 1.5 * np.abs(df["k_true"]) / (df["true_iv"] * np.sqrt(df["T"]) + 1e-9) / 3.0
    df["quote_iv"] = df["true_iv"] + rng.normal(0.0, noise_vol_pts / 100.0, len(df)) * wing
    df["injected_mispricing"] = False
    df["injected_bump_vol_pts"] = 0.0

    # Inject mispricings on OTM options, avoiding the very first & last strikes.
    otm = ((df["option_type"] == "P") & (df["k_true"] < -0.01)) | ((df["option_type"] == "C") & (df["k_true"] > 0.01))
    candidates = df.index[otm & (np.abs(df["k_true"]) < 2.5 * df["true_iv"] * np.sqrt(df["T"]))]
    if n_mispriced > 0 and len(candidates):
        pick = rng.choice(candidates, size=min(n_mispriced, len(candidates)), replace=False)
        bumps = rng.uniform(*mispricing_vol_pts, size=len(pick)) * rng.choice([-1.0, 1.0], size=len(pick))
        df.loc[pick, "quote_iv"] += bumps / 100.0
        df.loc[pick, "injected_mispricing"] = True
        df.loc[pick, "injected_bump_vol_pts"] = bumps
    df["quote_iv"] = df["quote_iv"].clip(lower=0.02)

    is_call = df["option_type"].eq("C").to_numpy()
    args = (df["F_true"], df["strike"], df["T"], df["DF"])
    mid = black76_price(*args, df["quote_iv"], is_call)
    vega = black76_vega(*args, df["quote_iv"])
    half = np.maximum(vega * half_spread_vol_pts / 100.0 * (0.6 + 0.4 * wing), tick)
    df["bid"] = np.maximum(np.floor((mid - half) / tick) * tick, 0.0)
    df["ask"] = np.ceil((mid + half) / tick) * tick
    df["last"] = np.round(mid / tick) * tick
    moneyness_decay = np.exp(-0.5 * (df["k_true"] / (df["true_iv"] * np.sqrt(df["T"]) + 1e-9)) ** 2)
    df["volume"] = rng.poisson(20 + 20_000 * moneyness_decay * np.exp(-df["T"] * 2.0))
    df["open_interest"] = rng.poisson(200 + 150_000 * moneyness_decay)
    df = df[df["ask"] > tick].reset_index(drop=True)

    truth = SyntheticTruth(rho=rho, eta=eta, gamma=gamma, atm_vol=atm_vols,
                           mispriced=df.loc[df["injected_mispricing"],
                                            ["expiry", "strike", "option_type", "injected_bump_vol_pts"]].copy())
    keep = ["expiry", "T", "strike", "option_type", "bid", "ask", "last", "volume", "open_interest",
            "true_iv", "injected_mispricing", "injected_bump_vol_pts"]
    return df[keep], truth


# --------------------------------------------------------------------------- #
# Cleaning & filtering
# --------------------------------------------------------------------------- #
@dataclass
class CleaningConfig:
    min_T_days: float = 2.0
    moneyness_range: tuple[float, float] = (0.75, 1.25)   # K / F
    min_bid: float = 0.0                                   # drop quotes with bid <= min_bid
    max_rel_spread: float = 0.60                           # (ask - bid) / mid
    min_volume: float = 0.0
    otm_only: bool = True                                  # puts below F, calls above F
    min_strikes_per_expiry: int = 6


def estimate_forward(group: pd.DataFrame, spot: float, r: float, q: float, T: float) -> tuple[float, str]:
    """Put-call-parity forward: F = K + (C - P) / DF, median over the 5 strikes with smallest |C - P|."""
    DF = np.exp(-r * T)
    piv = group.pivot_table(index="strike", columns="option_type", values="mid", aggfunc="mean")
    if {"C", "P"} <= set(piv.columns):
        piv = piv.dropna()
        if len(piv) >= 2:
            diff = piv["C"] - piv["P"]
            near = diff.abs().nsmallest(min(5, len(diff))).index
            f_est = (near.to_numpy() + diff.loc[near].to_numpy() / DF)
            F = float(np.median(f_est))
            F_carry = spot * np.exp((r - q) * T)
            if np.isfinite(F) and abs(F / F_carry - 1.0) < 0.05:
                return F, "put-call parity"
    return float(spot * np.exp((r - q) * T)), "cost of carry"


@dataclass
class CleanResult:
    chain: pd.DataFrame
    drop_log: dict[str, int]
    forwards: pd.DataFrame


def clean_chain(df: pd.DataFrame, spot: float, r: float, q: float,
                cfg: CleaningConfig | None = None) -> CleanResult:
    """Clean quotes, estimate forwards, compute log-moneyness, and filter.

    Output adds: mid, rel_spread, forward, DF, k = ln(K/F), moneyness = K/F, is_call.
    """
    cfg = cfg or CleaningConfig()
    log: dict[str, int] = {"input rows": len(df)}
    d = df.copy()

    def drop(mask: pd.Series, reason: str):
        nonlocal d
        n = int(mask.sum())
        if n:
            log[reason] = log.get(reason, 0) + n
            d = d[~mask]

    have_quotes = d["bid"].notna() & d["ask"].notna() & (d["ask"] > 0)
    d["mid"] = np.where(have_quotes, 0.5 * (d["bid"].fillna(0) + d["ask"].fillna(0)), d.get("last", np.nan))
    d["bid"] = np.where(have_quotes, d["bid"], d["mid"])
    d["ask"] = np.where(have_quotes, d["ask"], d["mid"])

    drop(d["T"] < cfg.min_T_days / 365.0, "expiry too close")
    drop(~np.isfinite(d["mid"]) | (d["mid"] <= 0), "no usable price")
    drop(d["bid"] > d["ask"], "crossed market (bid > ask)")
    drop(have_quotes.reindex(d.index, fill_value=False) & (d["bid"] <= cfg.min_bid), "bid at/below minimum")
    d["rel_spread"] = (d["ask"] - d["bid"]) / d["mid"]
    drop(d["rel_spread"] > cfg.max_rel_spread, "spread too wide")
    if cfg.min_volume > 0:
        drop(d["volume"].fillna(0) < cfg.min_volume, "volume below minimum")

    # Forwards per expiry.
    fwd_rows = []
    d["forward"] = np.nan
    for exp, g in d.groupby("expiry"):
        T = float(g["T"].median())
        F, method = estimate_forward(g, spot, r, q, T)
        d.loc[g.index, "forward"] = F
        fwd_rows.append(dict(expiry=exp, T=T, forward=F, method=method,
                             carry_forward=spot * np.exp((r - q) * T)))
    forwards = pd.DataFrame(fwd_rows)

    d["DF"] = np.exp(-r * d["T"])
    d["is_call"] = d["option_type"].eq("C")
    d["moneyness"] = d["strike"] / d["forward"]
    d["k"] = np.log(d["moneyness"])
    lo, hi = cfg.moneyness_range
    drop((d["moneyness"] < lo) | (d["moneyness"] > hi), "outside moneyness range")

    intrinsic = d["DF"] * np.where(d["is_call"], np.maximum(d["forward"] - d["strike"], 0),
                                   np.maximum(d["strike"] - d["forward"], 0))
    upper = d["DF"] * np.where(d["is_call"], d["forward"], d["strike"])
    drop((d["mid"] <= intrinsic) | (d["mid"] >= upper), "violates price bounds")

    if cfg.otm_only:
        itm = (d["is_call"] & (d["strike"] < d["forward"])) | (~d["is_call"] & (d["strike"] >= d["forward"]))
        drop(itm, "in-the-money (OTM-only)")

    counts = d.groupby("expiry")["strike"].transform("count")
    drop(counts < cfg.min_strikes_per_expiry, "too few strikes in expiry")

    log["rows kept"] = len(d)
    d = d.sort_values(["T", "strike", "option_type"]).reset_index(drop=True)
    return CleanResult(chain=d, drop_log=log, forwards=forwards)


def chain_to_csv_template(df: pd.DataFrame) -> bytes:
    """Export a chain in the canonical upload format (useful as a CSV template)."""
    cols = ["expiry", "strike", "option_type", "bid", "ask", "last", "volume", "open_interest"]
    return df[[c for c in cols if c in df.columns]].to_csv(index=False).encode()


def valuation_date_default() -> date:
    return datetime.now().date()
