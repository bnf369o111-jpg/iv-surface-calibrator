"""Streamlit dashboard for the arbitrage-free IV surface & SVI calibrator.

Run:  streamlit run app.py
All maths lives in `quant/`; this file only gathers inputs and lays out results.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

from quant import CalibrationConfig, CleaningConfig, run_pipeline
from quant.arbitrage import default_k_grid, density_stats, risk_neutral_density
from quant.data_loader import chain_to_csv_template, generate_synthetic_chain, load_option_chain_csv
from ui import charts

st.set_page_config(page_title="IV Surface & SVI Calibrator", layout="wide", page_icon="📈")

PRESETS = {
    "NIFTY 50 (index, weekly + monthly)": dict(spot=22_000.0, r=0.065, q=0.012, rho=-0.65,
                                               expiry_days=(7, 14, 30, 60, 91, 182, 365),
                                               atm_vol_short=0.165, atm_vol_long=0.135),
    "SPY (ETF, US rates)": dict(spot=580.0, r=0.043, q=0.013, rho=-0.72,
                                expiry_days=(7, 14, 30, 45, 63, 91, 182, 365),
                                atm_vol_short=0.17, atm_vol_long=0.155),
}


# --------------------------------------------------------------------------- #
# Cached engine calls
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def cached_synthetic(preset: str, noise: float, n_mispriced: int, seed: int):
    p = PRESETS[preset]
    chain, truth = generate_synthetic_chain(
        spot=p["spot"], r=p["r"], q=p["q"], rho=p["rho"], expiry_days=p["expiry_days"],
        atm_vol_short=p["atm_vol_short"], atm_vol_long=p["atm_vol_long"],
        noise_vol_pts=noise, n_mispriced=n_mispriced, seed=seed)
    return chain, truth.mispriced


@st.cache_data(show_spinner=False)
def cached_csv(data: bytes, valuation: date):
    res = load_option_chain_csv(data, valuation_date=valuation)
    return res.chain, res.detected_spot, res.warnings


@st.cache_data(show_spinner=False)
def cached_pipeline(raw: pd.DataFrame, spot: float, r: float, q: float, cleaning: dict, calibration: dict,
                    z: float, min_pts: float, outside: bool):
    return run_pipeline(raw, spot, r, q, CleaningConfig(**cleaning), CalibrationConfig(**calibration),
                        z_threshold=z, min_vol_pts=min_pts, require_outside_spread=outside)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("IV Surface Calibrator")
source = st.sidebar.radio("Data source", ["Synthetic chain", "Upload CSV"], horizontal=True)

raw: pd.DataFrame | None = None
is_synthetic = source == "Synthetic chain"
if is_synthetic:
    preset = st.sidebar.selectbox("Underlying preset", list(PRESETS))
    p = PRESETS[preset]
    noise = st.sidebar.slider("Quote noise (vol pts, 1 s.d.)", 0.0, 1.0, 0.25, 0.05)
    n_mis = st.sidebar.slider("Injected mispricings", 0, 20, 8)
    seed = st.sidebar.number_input("Random seed", 0, 10_000, 7)
    raw, injected = cached_synthetic(preset, noise, n_mis, int(seed))
    spot, r, q = p["spot"], p["r"], p["q"]
    st.sidebar.caption(f"Spot {spot:,.2f} | r {r:.2%} | q {q:.2%}. Generated from an arbitrage-free SSVI surface.")
else:
    up = st.sidebar.file_uploader("Option chain CSV (long format)", type=["csv"])
    valuation = st.sidebar.date_input("Valuation date", value=date.today())
    with st.sidebar.expander("Expected CSV format"):
        st.markdown(
            "One row per option. Required: **strike**, **option_type** (C/P, CE/PE, call/put), "
            "**bid** + **ask** (or **last**), and one of **expiry** (date), **dte** (days) or **T** (years). "
            "Optional: volume, open_interest, underlying_price. Header spellings like "
            "`Strike Price`, `LTP`, `OI`, `Expiration` are recognised.")
        tmpl, _ = cached_synthetic(list(PRESETS)[0], 0.25, 0, 1)
        st.download_button("Download a sample CSV", chain_to_csv_template(tmpl), "sample_option_chain.csv",
                           "text/csv")
    detected = None
    if up is not None:
        try:
            raw, detected, warns = cached_csv(up.getvalue(), valuation)
            for w in warns:
                st.sidebar.warning(w)
        except ValueError as e:
            st.sidebar.error(str(e))
            raw = None
    spot = st.sidebar.number_input("Spot / underlying", min_value=0.0, value=float(detected or 22_000.0),
                                   step=1.0, format="%.2f")
    r = st.sidebar.number_input("Risk-free rate r (cont.)", value=0.065, step=0.005, format="%.4f")
    q = st.sidebar.number_input("Dividend yield q (cont.)", value=0.012, step=0.005, format="%.4f")
    st.sidebar.caption("Forwards come from put-call parity where both sides are quoted; r and q are the fallback.")

with st.sidebar.expander("Cleaning & filters", expanded=False):
    mny = st.slider("Moneyness K/F range", 0.5, 1.5, (0.75, 1.25), 0.01)
    min_days = st.number_input("Min days to expiry", 0.0, 60.0, 2.0, 0.5)
    max_spread = st.slider("Max relative spread (ask-bid)/mid", 0.05, 2.0, 0.6, 0.05)
    min_bid = st.number_input("Drop quotes with bid <=", 0.0, 1e6, 0.0, 0.05)
    min_vol = st.number_input("Min volume", 0.0, 1e9, 0.0, 1.0)
    otm_only = st.checkbox("OTM options only (puts below F, calls above)", True)

with st.sidebar.expander("Calibration", expanded=False):
    weighting = st.selectbox("Weighting", ["vega", "spread", "uniform"],
                             help="vega: price-like fit, wings count less. spread: tight markets count more.")
    enforce = st.checkbox("Enforce no-arbitrage constraints (g(k) >= 0, calendar)", True)
    robust = st.checkbox("Robust second pass (down-weight outliers)", True)

with st.sidebar.expander("Mispricing detector", expanded=True):
    z_thr = st.slider("Robust z-score threshold", 1.5, 6.0, 3.0, 0.25)
    min_pts = st.slider("Min |residual| (vol pts)", 0.0, 5.0, 1.0, 0.25)
    outside = st.checkbox("Model price must be outside bid-ask", True)

# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
st.title("Arbitrage-Free Implied Volatility Surface & SVI Calibrator")
if raw is None:
    st.info("Upload an option chain CSV in the sidebar, or switch to the synthetic chain.")
    st.stop()

cleaning = dict(min_T_days=min_days, moneyness_range=tuple(mny), min_bid=min_bid, max_rel_spread=max_spread,
                min_volume=min_vol, otm_only=otm_only)
calib = dict(weighting=weighting, enforce_no_arbitrage=enforce, robust=robust)
try:
    with st.spinner("Solving implied vols and calibrating SVI slices..."):
        res = cached_pipeline(raw, spot, r, q, cleaning, calib, z_thr, min_pts, outside)
except ValueError as e:
    st.error(str(e))
    st.stop()

quotes, surface, arb = res.quotes, res.surface, res.arbitrage
fly_ok = bool(arb["butterfly"]["arbitrage_free"].all())
cal_ok = bool(arb["calendar"].empty or arb["calendar"]["arbitrage_free"].all())
n_flag = int(quotes["mispriced"].sum())

c = st.columns(6)
c[0].metric("Expiries", len(surface.slices))
c[1].metric("Quotes fitted", f"{len(quotes):,}")
c[2].metric("Median RMSE (vol pts)", f"{np.median(res.params['rmse_vol_pts']):.2f}")
c[3].metric("Butterfly arbitrage", "✅ None" if fly_ok else "⚠️ Found")
c[4].metric("Calendar arbitrage", "✅ None" if cal_ok else "⚠️ Found")
c[5].metric("Mispriced strikes", n_flag)

tabs = st.tabs(["3D surface", "Smiles", "Arbitrage checks", "Risk-neutral density", "Mispricings",
                "Data & parameters"])

with tabs[0]:
    show_mkt = st.toggle("Overlay market quotes", True)
    st.plotly_chart(charts.surface_3d(surface, quotes, show_market=show_mkt), width="stretch")
    st.plotly_chart(charts.atm_term_structure(surface), width="stretch")

with tabs[1]:
    labels = {s.expiry: f"{s.expiry} ({s.T * 365:.0f}d)" for s in surface.slices}
    col_a, col_b = st.columns([3, 1])
    exp = col_a.selectbox("Expiry", list(labels), format_func=labels.get)
    x_axis = col_b.radio("X axis", ["strike", "moneyness"], horizontal=True)
    st.plotly_chart(charts.smile_slice(surface, quotes, exp, x_axis), width="stretch")
    sl = surface.slice_for(exp)
    st.caption(f"Raw SVI: a={sl.params.a:.6f}, b={sl.params.b:.6f}, rho={sl.params.rho:.4f}, "
               f"m={sl.params.m:.4f}, sigma={sl.params.sigma:.4f} | max |error| {sl.max_abs_err_vol_pts:.2f} "
               f"vol pts | constraints satisfied: {sl.constraints_ok}")
    st.plotly_chart(charts.all_smiles(surface, quotes), width="stretch")

with tabs[2]:
    st.markdown("**Fitted surface** (checked on a grid extending 50% beyond the quoted strikes on each side)")
    a1, a2 = st.columns(2)
    a1.plotly_chart(charts.g_function_chart(surface), width="stretch")
    a2.plotly_chart(charts.total_variance_chart(surface, default_k_grid(surface, 301, 0.25)),
                    width="stretch")
    b1, b2 = st.columns(2)
    b1.markdown("Butterfly (Durrleman g)")
    b1.dataframe(arb["butterfly"], hide_index=True, width="stretch")
    b2.markdown("Calendar (total variance)")
    b2.dataframe(arb["calendar"], hide_index=True, width="stretch")

    st.markdown("**Raw market quotes**")
    m1, m2 = st.columns(2)
    mf = arb["market_butterfly"]
    m1.markdown(f"Tradeable static arbitrage in quotes (bought at ask, sold at bid): **{len(mf)}**")
    if len(mf):
        m1.dataframe(mf, hide_index=True, width="stretch")
    mc = arb["market_calendar"]
    n_mc = int(mc["n_violations"].gt(0).sum()) if len(mc) else 0
    m2.markdown(f"Expiry pairs with crossing market total variance (mid IVs): **{n_mc}**")
    if len(mc):
        m2.dataframe(mc, hide_index=True, width="stretch")

with tabs[3]:
    exp_d = st.selectbox("Expiry ", list(labels), format_func=labels.get, key="dens_exp")
    d1, d2 = st.columns(2)
    d1.plotly_chart(charts.density_compare(surface, exp_d), width="stretch")
    d2.plotly_chart(charts.density_all(surface), width="stretch")
    stats = pd.DataFrame([vars(density_stats(risk_neutral_density(s), s.forward)) for s in surface.slices])
    stats["mean / forward - 1"] = stats["mean"] / stats["forward"] - 1
    st.caption("Sanity checks: the density should integrate to ~1 (mass beyond the plotted range is ignored) "
               "and its mean should equal the forward (martingale condition).")
    st.dataframe(stats, hide_index=True, width="stretch")

with tabs[4]:
    st.plotly_chart(charts.residual_heatmap(quotes), width="stretch")
    cols = ["expiry", "strike", "option_type", "bid", "ask", "mid", "model_price", "price_edge", "iv_bid",
            "iv_mid", "iv_ask", "iv_model", "resid_vol_pts", "resid_in_spreads", "z_score", "vega_model", "signal"]
    flagged = quotes[quotes["mispriced"]].sort_values("z_score", key=np.abs, ascending=False)[cols]
    st.markdown(f"**{len(flagged)} mispriced strikes.** RICH = market above the arbitrage-free surface "
                "(sell candidate); CHEAP = below (buy candidate). `price_edge` = mid - model price.")
    st.dataframe(flagged.style.format(precision=4), hide_index=True, width="stretch")
    st.download_button("Download flagged strikes (CSV)", flagged.to_csv(index=False).encode(),
                       "mispriced_strikes.csv", "text/csv")
    if is_synthetic and "injected_mispricing" in quotes:
        inj = quotes["injected_mispricing"].astype(bool)
        tp = int((inj & quotes["mispriced"]).sum())
        st.info(f"Synthetic ground truth: {int(inj.sum())} injected mispricings survived cleaning; "
                f"detector caught {tp}, with {n_flag - tp} other flags.")

with tabs[5]:
    st.markdown("**SVI parameters per expiry**")
    st.dataframe(res.params, hide_index=True, width="stretch")
    st.download_button("Download SVI parameters (CSV)", res.params.to_csv(index=False).encode(),
                       "svi_params.csv", "text/csv")
    e1, e2 = st.columns(2)
    e1.markdown("**Forwards**")
    e1.dataframe(res.forwards, hide_index=True, width="stretch")
    e2.markdown("**Cleaning log**")
    e2.dataframe(pd.DataFrame(list(res.drop_log.items()), columns=["step", "rows"]), hide_index=True,
                 width="stretch")
    st.markdown("**Quotes used in the fit**")
    st.dataframe(quotes, hide_index=True, width="stretch")
