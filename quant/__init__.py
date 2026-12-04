"""Quantitative engine for the arbitrage-free IV surface calibrator.

UI-agnostic: nothing in this package imports Streamlit or Plotly, so it can be
wrapped by a FastAPI service or used from notebooks directly. `run_pipeline`
is the single entry point an API layer would call.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .arbitrage import arbitrage_report, butterfly_check, calendar_check, risk_neutral_density
from .black_scholes import add_implied_vols, black76_price, implied_vol
from .data_loader import (CleaningConfig, clean_chain, generate_synthetic_chain,
                          load_option_chain_csv)
from .svi import CalibrationConfig, SVISurface, calibrate_surface, detect_mispricings


@dataclass
class PipelineResult:
    quotes: pd.DataFrame          # cleaned quotes with IVs, model IVs, residuals, flags
    surface: SVISurface
    params: pd.DataFrame          # one row per expiry
    arbitrage: dict
    drop_log: dict
    forwards: pd.DataFrame


def run_pipeline(raw_chain: pd.DataFrame, spot: float, r: float, q: float,
                 cleaning: CleaningConfig | None = None, calibration: CalibrationConfig | None = None,
                 z_threshold: float = 3.0, min_vol_pts: float = 1.0,
                 require_outside_spread: bool = True) -> PipelineResult:
    cleaned = clean_chain(raw_chain, spot, r, q, cleaning)
    quotes = add_implied_vols(cleaned.chain)
    if quotes.empty:
        raise ValueError("No quotes left after cleaning and IV extraction. Loosen the filters.")
    surface = calibrate_surface(quotes, calibration)
    quotes = detect_mispricings(quotes, surface, z_threshold, min_vol_pts, require_outside_spread)
    return PipelineResult(quotes=quotes, surface=surface, params=surface.params_frame(),
                          arbitrage=arbitrage_report(surface, quotes),
                          drop_log=cleaned.drop_log, forwards=cleaned.forwards)


__all__ = [
    "CalibrationConfig", "CleaningConfig", "PipelineResult", "SVISurface", "add_implied_vols",
    "arbitrage_report", "black76_price", "butterfly_check", "calendar_check", "calibrate_surface",
    "clean_chain", "detect_mispricings", "generate_synthetic_chain", "implied_vol",
    "load_option_chain_csv", "risk_neutral_density", "run_pipeline",
]
