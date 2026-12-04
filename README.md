# Arbitrage-Free IV Surface & SVI Calibrator

Streamlit app that turns a raw option chain (uploaded CSV, or a built-in NIFTY/SPY-like synthetic chain)
into an arbitrage-free raw-SVI implied-volatility surface, runs static-arbitrage diagnostics,
extracts risk-neutral densities, and flags mispriced strikes.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Layout
```
app.py              Streamlit UI only (inputs, tabs, tables)
quant/              Engine, no UI imports; quant.run_pipeline() is the single entry point (FastAPI-ready)
  data_loader.py    CSV ingestion (header aliases, NSE CE/PE, comma numbers), SSVI synthetic chain, cleaning, parity forwards
  black_scholes.py  Black-76 / BSM pricing, vega/delta/gamma, Brent IV solver with no-arbitrage bounds
  svi.py            Raw SVI, constrained SLSQP calibration, vega/spread/uniform weights, robust pass, mispricing detector
  arbitrage.py      Durrleman g(k), calendar check on total variance, tradeable market-quote arbitrage, Breeden-Litzenberger density
ui/charts.py        Plotly: 3D surface, smiles + residuals, g(k), total variance, densities, residual heatmap
```

## Method
1. **Cleaning**: drop crossed / zero-bid / wide-spread / far-OTM / near-expiry quotes and prices outside model-free
   bounds; keep OTM options. Forward per expiry from put-call parity (median of 5 strikes nearest ATM), falling
   back to `S e^{(r-q)T}`.
2. **IV**: Brent's method on Black-76 with the parity forward, for bid, mid and ask.
3. **SVI**: `w(k) = a + b(rho(k-m) + sqrt((k-m)^2 + sigma^2))` fitted per expiry in increasing T by SLSQP on
   weighted IV errors. Hard constraints: `w >= 0`, Lee bound `b(1+|rho|) <= 2`, Durrleman `g(k) >= 0` on a grid
   extended 50% beyond the quotes (plus points that track the smile vertex), and `w_T(k) >= w_{T-1}(k)` on a common
   grid. Multi-start from linear-LS seeds; optional Huber-reweighted second pass so outliers don't bend the fit.
4. **Arbitrage report**: g(k) and calendar checks on the fitted surface; on raw quotes, butterflies / call spreads
   that can be traded for a credit (wings at ask, body at bid) and crossings of market total variance.
5. **Density**: analytic `p(k) = g(k)/sqrt(2 pi w) exp(-d2^2/2)` cross-checked against finite-difference
   Breeden-Litzenberger on SVI call prices; integral ~1 and mean = forward are reported.
6. **Mispricing**: residual = market IV - surface IV, divided by the quote's bid-ask half-width in vol, robust z
   (median/MAD) per expiry. Flagged when |z| >= threshold, |residual| >= min vol pts and the model price lies
   outside the bid-ask. RICH = sell candidate, CHEAP = buy candidate.

## CSV format
Long format, one row per option: `strike, option_type (C/P/CE/PE/call/put), bid, ask` (or `last`), and one of
`expiry` (date), `dte` (days) or `T` (years). Optional: `volume, open_interest, underlying_price`.
The sidebar has a "Download a sample CSV" button.
