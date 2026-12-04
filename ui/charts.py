"""Plotly figures for the calibrator. Pure functions: engine objects in, figures out.

Colour roles
  * Expiries are ordered, so they use one ordinal blue ramp (short = light, long = dark).
  * Market quotes = orange, fitted model = blue, flagged mispricings = red with a
    text label (RICH / CHEAP), so identity never rests on colour alone.
  * Residual heatmap = diverging blue (cheap) - grey (fair) - red (rich).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quant.arbitrage import durrleman_g, risk_neutral_density
from quant.svi import SVISurface

MARKET = "#f47230"
MODEL = "#257de0"
FLAG = "#ec4647"
GRID = "rgba(128,128,128,0.18)"
ORDINAL_RAMP = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac"]
SEQUENTIAL = [[0.0, "#cce3fd"], [0.25, "#84b9f3"], [0.5, "#338ced"], [0.75, "#1b64be"], [1.0, "#0e3d7e"]]
DIVERGING = [[0.0, "#1757ac"], [0.25, "#6aabf1"], [0.5, "#efefef"], [0.75, "#f08a8a"], [1.0, "#b8292a"]]


def _ramp(n: int) -> list[str]:
    if n <= 1:
        return [ORDINAL_RAMP[4]]
    idx = np.linspace(0, len(ORDINAL_RAMP) - 1, n).round().astype(int)
    return [ORDINAL_RAMP[i] for i in idx]


def _layout(fig: go.Figure, title: str, height: int = 460) -> go.Figure:
    fig.update_layout(title=dict(text=title, x=0, xanchor="left", font=dict(size=15)),
                      height=height, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0),
                      hovermode="closest")
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def _label(T: float, expiry: str) -> str:
    return f"{expiry} ({T * 365:.0f}d)"


# --------------------------------------------------------------------------- #
# 3D surface
# --------------------------------------------------------------------------- #
def surface_3d(surface: SVISurface, quotes: pd.DataFrame, n_k: int = 60, n_t: int = 40,
               show_market: bool = True) -> go.Figure:
    k_lo, k_hi = float(quotes["k"].quantile(0.01)), float(quotes["k"].quantile(0.99))
    k = np.linspace(k_lo, k_hi, n_k)
    Ts = surface.maturities
    t = np.unique(np.concatenate([np.linspace(Ts[0], Ts[-1], n_t), Ts]))
    iv = surface.grid(k, t) * 100
    fig = go.Figure(go.Surface(
        x=np.exp(k), y=t * 365, z=iv, colorscale=SEQUENTIAL, opacity=0.92,
        colorbar=dict(title="IV %", thickness=12, len=0.7),
        hovertemplate="K/F %{x:.3f}<br>%{y:.0f} days<br>IV %{z:.2f}%<extra>SVI surface</extra>",
        contours=dict(z=dict(show=True, usecolormap=True, project_z=False, width=1))))
    if show_market:
        ok = quotes[~quotes["mispriced"]]
        fig.add_trace(go.Scatter3d(
            x=ok["moneyness"], y=ok["T"] * 365, z=ok["iv_mid"] * 100, mode="markers", name="Market mid IV",
            marker=dict(size=2.5, color=MARKET),
            hovertemplate="K %{customdata:.0f}<br>K/F %{x:.3f}<br>%{y:.0f}d<br>IV %{z:.2f}%<extra>market</extra>",
            customdata=ok["strike"]))
        bad = quotes[quotes["mispriced"]]
        if len(bad):
            fig.add_trace(go.Scatter3d(
                x=bad["moneyness"], y=bad["T"] * 365, z=bad["iv_mid"] * 100, mode="markers+text",
                name="Mispriced", text=bad["signal"].str.split(" ").str[0], textfont=dict(size=10),
                marker=dict(size=5, color=FLAG, symbol="diamond"), customdata=bad["strike"],
                hovertemplate="K %{customdata:.0f}<br>%{y:.0f}d<br>IV %{z:.2f}%<extra>mispriced</extra>"))
    fig.update_layout(scene=dict(xaxis_title="Moneyness K/F", yaxis_title="Days to expiry", zaxis_title="IV (%)",
                                 camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9))))
    return _layout(fig, "Arbitrage-free SVI implied-volatility surface", height=620)


# --------------------------------------------------------------------------- #
# Smiles
# --------------------------------------------------------------------------- #
def smile_slice(surface: SVISurface, quotes: pd.DataFrame, expiry: str, x_axis: str = "strike") -> go.Figure:
    s = surface.slice_for(expiry)
    q = quotes[quotes["expiry"] == expiry].sort_values("k")
    span = s.k_max - s.k_min
    k = np.linspace(s.k_min - 0.15 * span, s.k_max + 0.15 * span, 300)
    xm = s.forward * np.exp(k) if x_axis == "strike" else np.exp(k)
    xq = q["strike"] if x_axis == "strike" else q["moneyness"]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.04)
    fig.add_trace(go.Scatter(
        x=xq, y=q["iv_mid"] * 100, mode="markers", name="Market mid (bid-ask bars)",
        marker=dict(color=MARKET, size=8, line=dict(width=1, color="white")),
        error_y=dict(type="data", symmetric=False, color="rgba(244,114,48,0.45)", thickness=1.2, width=0,
                     array=(q["iv_ask"] - q["iv_mid"]).fillna(0) * 100,
                     arrayminus=(q["iv_mid"] - q["iv_bid"]).fillna(0) * 100),
        customdata=np.stack([q["strike"], q["option_type"], q["bid"], q["ask"], q["resid_vol_pts"]], axis=1),
        hovertemplate="K %{customdata[0]:.0f} %{customdata[1]}<br>IV %{y:.2f}%<br>bid %{customdata[2]:.2f} / "
                      "ask %{customdata[3]:.2f}<br>resid %{customdata[4]:+.2f} vol pts<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=xm, y=s.implied_vol(k) * 100, mode="lines", name="SVI fit",
                             line=dict(color=MODEL, width=2.2),
                             hovertemplate="IV %{y:.2f}%<extra>SVI</extra>"), 1, 1)
    bad = q[q["mispriced"]]
    if len(bad):
        xb = bad["strike"] if x_axis == "strike" else bad["moneyness"]
        fig.add_trace(go.Scatter(
            x=xb, y=bad["iv_mid"] * 100, mode="markers+text", name="Mispriced",
            text=bad["signal"].str.split(" ").str[0], textposition="top center",
            textfont=dict(size=11, color=FLAG),
            marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(color=FLAG, width=2.5)),
            hoverinfo="skip"), 1, 1)
    colors = np.where(q["mispriced"], FLAG, np.where(q["resid_vol_pts"] >= 0, "#c75a5a", "#5a8fd0"))
    fig.add_trace(go.Bar(x=xq, y=q["resid_vol_pts"], marker_color=colors, name="Residual (mkt - model)",
                         showlegend=False, hovertemplate="%{y:+.2f} vol pts<extra>residual</extra>"), 2, 1)
    fig.add_hline(y=0, line=dict(color="gray", width=1), row=2, col=1)
    fig.add_vline(x=s.forward if x_axis == "strike" else 1.0, line=dict(color="gray", dash="dot", width=1))
    fig.update_yaxes(title_text="IV (%)", row=1, col=1)
    fig.update_yaxes(title_text="Resid (vol pts)", row=2, col=1)
    fig.update_xaxes(title_text="Strike" if x_axis == "strike" else "Moneyness K/F", row=2, col=1)
    return _layout(fig, f"Smile {_label(s.T, expiry)} | forward {s.forward:,.2f} | "
                        f"weighted RMSE {s.rmse_vol_pts:.2f} vol pts", height=560)


def all_smiles(surface: SVISurface, quotes: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for s, c in zip(surface.slices, _ramp(len(surface.slices))):
        span = s.k_max - s.k_min
        k = np.linspace(s.k_min - 0.1 * span, s.k_max + 0.1 * span, 200)
        q = quotes[quotes["expiry"] == s.expiry]
        name = _label(s.T, s.expiry)
        fig.add_trace(go.Scatter(x=k, y=s.implied_vol(k) * 100, mode="lines", line=dict(color=c, width=2),
                                 name=name, legendgroup=name,
                                 hovertemplate="k %{x:.3f}<br>IV %{y:.2f}%<extra>" + name + "</extra>"))
        fig.add_trace(go.Scatter(x=q["k"], y=q["iv_mid"] * 100, mode="markers", marker=dict(color=c, size=5),
                                 legendgroup=name, showlegend=False, hoverinfo="skip"))
    fig.update_xaxes(title_text="Log-moneyness k = ln(K/F)")
    fig.update_yaxes(title_text="IV (%)")
    return _layout(fig, "All smiles (lines = SVI, dots = market)")


def atm_term_structure(surface: SVISurface) -> go.Figure:
    T = surface.maturities
    atm = np.array([s.implied_vol(0.0) for s in surface.slices]) * 100
    skew = np.array([(s.implied_vol(-0.05) - s.implied_vol(0.05)) * 100 for s in surface.slices])
    fig = make_subplots(rows=1, cols=2, subplot_titles=("ATM vol (%)", "Skew: IV(k=-0.05) - IV(k=+0.05), vol pts"))
    fig.add_trace(go.Scatter(x=T * 365, y=atm, mode="lines+markers", line=dict(color=MODEL, width=2),
                             marker=dict(size=8), name="ATM vol"), 1, 1)
    fig.add_trace(go.Scatter(x=T * 365, y=skew, mode="lines+markers", line=dict(color=MODEL, width=2),
                             marker=dict(size=8), name="Skew"), 1, 2)
    fig.update_xaxes(title_text="Days to expiry")
    fig.update_layout(showlegend=False)
    return _layout(fig, "Term structure", height=340)


# --------------------------------------------------------------------------- #
# Arbitrage diagnostics
# --------------------------------------------------------------------------- #
def total_variance_chart(surface: SVISurface, k_grid: np.ndarray) -> go.Figure:
    """Calendar view: total variance curves must be nested (never cross)."""
    fig = go.Figure()
    for s, c in zip(surface.slices, _ramp(len(surface.slices))):
        name = _label(s.T, s.expiry)
        fig.add_trace(go.Scatter(x=k_grid, y=s.total_variance(k_grid), mode="lines", name=name,
                                 line=dict(color=c, width=2),
                                 hovertemplate="k %{x:.3f}<br>w %{y:.5f}<extra>" + name + "</extra>"))
    fig.update_xaxes(title_text="Log-moneyness k")
    fig.update_yaxes(title_text="Total implied variance w = IV^2 T")
    return _layout(fig, "Calendar check: total variance curves must never cross", height=520)


def g_function_chart(surface: SVISurface, extension: float = 0.5) -> go.Figure:
    fig = go.Figure()
    for s, c in zip(surface.slices, _ramp(len(surface.slices))):
        span = s.k_max - s.k_min
        k = np.linspace(s.k_min - extension * span, s.k_max + extension * span, 300)
        name = _label(s.T, s.expiry)
        fig.add_trace(go.Scatter(x=k, y=durrleman_g(s, k), mode="lines", name=name, line=dict(color=c, width=2),
                                 hovertemplate="k %{x:.3f}<br>g %{y:.4f}<extra>" + name + "</extra>"))
    g_all = np.concatenate([tr.y for tr in fig.data])
    y_lo, y_hi = min(-0.25, 1.15 * float(g_all.min())), 1.1 * float(g_all.max())
    fig.add_hrect(y0=y_lo, y1=0, fillcolor=FLAG, opacity=0.08, line_width=0)
    fig.add_hline(y=0, line=dict(color=FLAG, width=1.2, dash="dash"),
                  annotation_text="g < 0 means butterfly arbitrage", annotation_position="bottom right")
    fig.update_xaxes(title_text="Log-moneyness k")
    fig.update_yaxes(title_text="Durrleman g(k)", range=[y_lo, y_hi])
    return _layout(fig, "Butterfly check: Durrleman g(k) >= 0 on every slice", height=520)


# --------------------------------------------------------------------------- #
# Densities
# --------------------------------------------------------------------------- #
def density_compare(surface: SVISurface, expiry: str) -> go.Figure:
    s = surface.slice_for(expiry)
    d = risk_neutral_density(s)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["strike"], y=d["density_analytic"], mode="lines", name="Analytic (SVI g(k))",
                             line=dict(color=MODEL, width=2.5), fill="tozeroy", fillcolor="rgba(37,125,224,0.12)"))
    sub = d.iloc[::8]
    fig.add_trace(go.Scatter(x=sub["strike"], y=sub["density_bl"], mode="markers", name="Breeden-Litzenberger (finite diff.)",
                             marker=dict(color=MARKET, size=7, symbol="circle-open", line=dict(width=2))))
    fig.add_vline(x=s.forward, line=dict(color="gray", dash="dot"), annotation_text="Forward")
    fig.update_xaxes(title_text="Terminal price S_T")
    fig.update_yaxes(title_text="Density q(K)")
    return _layout(fig, f"Risk-neutral density {_label(s.T, expiry)}", height=520)


def density_all(surface: SVISurface) -> go.Figure:
    fig = go.Figure()
    for s, c in zip(surface.slices, _ramp(len(surface.slices))):
        d = risk_neutral_density(s)
        name = _label(s.T, s.expiry)
        fig.add_trace(go.Scatter(x=d["strike"] / s.forward, y=d["density_analytic"] * s.forward, mode="lines",
                                 name=name, line=dict(color=c, width=2),
                                 hovertemplate="K/F %{x:.3f}<br>density %{y:.3f}<extra>" + name + "</extra>"))
    fig.update_xaxes(title_text="K / F")
    fig.update_yaxes(title_text="Density in moneyness")
    return _layout(fig, "Risk-neutral densities, all expiries (K/F units)", height=520)


# --------------------------------------------------------------------------- #
# Residual heatmap
# --------------------------------------------------------------------------- #
def residual_heatmap(quotes: pd.DataFrame, bucket: float = 0.01) -> go.Figure:
    q = quotes.copy()
    q["bucket"] = (np.round(q["moneyness"] / bucket) * bucket).round(4)
    q["exp_label"] = [_label(t, e) for t, e in zip(q["T"], q["expiry"])]
    order = q.drop_duplicates("expiry").sort_values("T")["exp_label"].tolist()
    piv = q.pivot_table(index="exp_label", columns="bucket", values="resid_vol_pts", aggfunc="mean").reindex(order)
    zmax = float(np.nanpercentile(np.abs(piv.to_numpy()), 98)) if np.isfinite(piv.to_numpy()).any() else 1.0
    zmax = max(zmax, 0.5)
    fig = go.Figure(go.Heatmap(
        z=piv.to_numpy(), x=piv.columns, y=piv.index, colorscale=DIVERGING, zmid=0, zmin=-zmax, zmax=zmax,
        colorbar=dict(title="vol pts", thickness=12), xgap=2, ygap=2,
        hovertemplate="%{y}<br>K/F %{x:.2f}<br>market - model: %{z:+.2f} vol pts<extra></extra>"))
    bad = q[q["mispriced"]]
    if len(bad):
        fig.add_trace(go.Scatter(x=bad["bucket"], y=bad["exp_label"], mode="markers", name="Mispriced (X)",
                                 customdata=np.stack([bad["strike"], bad["signal"], bad["resid_vol_pts"]], axis=1),
                                 hovertemplate="K %{customdata[0]:.0f}: %{customdata[1]}<br>"
                                               "%{customdata[2]:+.2f} vol pts<extra></extra>",
                                 marker=dict(symbol="x-thin", size=11, line=dict(width=2.5, color="black"))))
    fig.update_xaxes(title_text="Moneyness K/F (bucketed)")
    fig.update_yaxes(title_text="", autorange="reversed")
    return _layout(fig, "Residual heatmap: red = market rich vs. surface, blue = cheap", height=460)
