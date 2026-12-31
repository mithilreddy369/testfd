"""
Feature Pipeline Bridge for V7b Track 2 (175 Directional Features, 5-min bars, No VIX).

IMPORTANT:
  The frozen LightGBM (.txt) and XGBoost (.json) models in Drive store features by
  positional index (Column_0 .. Column_174).
  When you run `colab_bundle_from_drive.py` in Colab, it automatically exports your
  exact notebook feature builder + exact 175-column list into `exact_v7_features.py`.

  This module:
    1. Automatically loads `exact_v7_features.py` if present (100% bit-exact parity).
    2. Otherwise falls back to a built-in 175-feature engine & flags a clear UI warning
       so you never confuse fallback features with exact notebook column order.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

CONFIG_DIR = Path(__file__).parent / "config"
BREADTH_KEYS = ["n500", "fin", "nxt", "mid", "sml"]


def has_exact_notebook_features() -> bool:
    return (Path(__file__).parent / "exact_v7_features.py").exists()


def aggregate_to_5min(df_1m: pd.DataFrame) -> pd.DataFrame:
    """Aggregate aligned 1-minute index OHLC into 5-minute completed bars (09:15..15:25)."""
    df = df_1m.copy()
    df["datetime_ist"] = pd.to_datetime(df["datetime_ist"])
    df["trade_date"] = df["datetime_ist"].dt.strftime("%Y-%m-%d")
    df["bar_idx"] = ((df["datetime_ist"].dt.hour - 9) * 60 + (df["datetime_ist"].dt.minute - 15)) // 5
    df = df[(df["bar_idx"] >= 0) & (df["bar_idx"] < 75)].copy()

    agg_dict = {
        "datetime_ist": "last",
        "epoch": "last",
        "minute_of_day": "last",
    }
    for prefix in ["n50", "bn", "n500", "fin", "nxt", "mid", "sml"]:
        if f"{prefix}_close" in df.columns:
            agg_dict[f"{prefix}_open"] = "first"
            agg_dict[f"{prefix}_high"] = "max"
            agg_dict[f"{prefix}_low"] = "min"
            agg_dict[f"{prefix}_close"] = "last"

    bars = (
        df.groupby(["trade_date", "bar_idx"], as_index=False)
        .agg(agg_dict)
        .sort_values(["trade_date", "bar_idx"])
        .reset_index(drop=True)
    )
    return bars


def _wilder_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=1).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    dn = (-delta).clip(lower=0.0)
    rs = up.ewm(alpha=1.0 / period, adjust=False, min_periods=1).mean() / (
        dn.ewm(alpha=1.0 / period, adjust=False, min_periods=1).mean() + 1e-12
    )
    return 100.0 - (100.0 / (1.0 + rs))


def build_fallback_features_5m(df_1m: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Built-in 175-feature builder aligned with all feature names in `v7_t2_direction_fi.csv`.
    Returns (bars_5m, X_df_175, feature_names).
    """
    bars = aggregate_to_5min(df_1m)
    feat_names: List[str] = json.loads((CONFIG_DIR / "feature_names_175.json").read_text())

    o, h, l, c = bars["n50_open"], bars["n50_high"], bars["n50_low"], bars["n50_close"]
    bo, bh, bl, bc = bars["bn_open"], bars["bn_high"], bars["bn_low"], bars["bn_close"]

    atr14 = _wilder_atr(h, l, c, 14)
    atr5 = _wilder_atr(h, l, c, 5)
    atr28 = _wilder_atr(h, l, c, 28)
    bn_atr14 = _wilder_atr(bh, bl, bc, 14)

    atr14_pct = (atr14 / (c + 1e-9)).clip(1e-5, 0.05)
    atr5_pct = (atr5 / (c + 1e-9)).clip(1e-5, 0.05)
    bn_atr14_pct = (bn_atr14 / (bc + 1e-9)).clip(1e-5, 0.05)

    bars["n50_atr14_pct"] = atr14_pct

    # Daily stats (previous day high/low/close/range/return + 5-day range)
    daily = (
        bars.groupby("trade_date", as_index=False)
        .agg(
            d_open=("n50_open", "first"),
            d_high=("n50_high", "max"),
            d_low=("n50_low", "min"),
            d_close=("n50_close", "last"),
            bn_d_open=("bn_open", "first"),
            bn_d_high=("bn_high", "max"),
            bn_d_low=("bn_low", "min"),
            bn_d_close=("bn_close", "last"),
        )
        .sort_values("trade_date")
        .reset_index(drop=True)
    )
    daily["pdc"] = daily["d_close"].shift(1).bfill()
    daily["pdh"] = daily["d_high"].shift(1).bfill()
    daily["pdl"] = daily["d_low"].shift(1).bfill()
    daily["prev_day_ret_pct"] = (daily["d_close"].shift(1) / (daily["d_open"].shift(1) + 1e-9) - 1.0).fillna(0.0)
    daily["prev_day_rng_pct"] = ((daily["pdh"] - daily["pdl"]) / (daily["pdc"] + 1e-9)).fillna(0.01)
    daily["prev_5d_rng_pct"] = (
        (daily["d_high"].shift(1).rolling(5, min_periods=1).max() - daily["d_low"].shift(1).rolling(5, min_periods=1).min())
        / (daily["pdc"] + 1e-9)
    ).fillna(0.02)

    daily["bn_pdc"] = daily["bn_d_close"].shift(1).bfill()
    daily["bn_pdh"] = daily["bn_d_high"].shift(1).bfill()
    daily["bn_pdl"] = daily["bn_d_low"].shift(1).bfill()

    m = bars.merge(
        daily[
            [
                "trade_date", "d_open", "pdc", "pdh", "pdl",
                "prev_day_ret_pct", "prev_day_rng_pct", "prev_5d_rng_pct",
                "bn_d_open", "bn_pdc", "bn_pdh", "bn_pdl",
            ]
        ],
        on="trade_date",
        how="left",
    )

    f = {}
    # Previous day & gap context
    f["prev_5d_rng_pct"] = m["prev_5d_rng_pct"]
    f["prev_day_ret_pct"] = m["prev_day_ret_pct"]
    f["prev_day_rng_pct"] = m["prev_day_rng_pct"]
    f["n50_overnight_gap_pct"] = (m["d_open"] - m["pdc"]) / (m["pdc"] + 1e-9)
    f["bn_overnight_gap_pct"] = (m["bn_d_open"] - m["bn_pdc"]) / (m["bn_pdc"] + 1e-9)
    f["bn_minus_n50_gap_pct"] = f["bn_overnight_gap_pct"] - f["n50_overnight_gap_pct"]
    f["n50_dist_pdh_atr"] = ((c - m["pdh"]) / (atr14 + 1e-9)).clip(-20, 20)
    f["n50_dist_pdl_atr"] = ((c - m["pdl"]) / (atr14 + 1e-9)).clip(-20, 20)
    f["n50_dist_pdc_atr"] = ((c - m["pdc"]) / (atr14 + 1e-9)).clip(-20, 20)
    f["n50_pos_in_prev_day_rng"] = ((c - m["pdl"]) / (m["pdh"] - m["pdl"] + 1e-9)).clip(-1.5, 2.5)
    f["bn_pos_in_prev_day_rng"] = ((bc - m["bn_pdl"]) / (m["bn_pdh"] - m["bn_pdl"] + 1e-9)).clip(-1.5, 2.5)
    f["bn_minus_n50_prev_pos"] = f["bn_pos_in_prev_day_rng"] - f["n50_pos_in_prev_day_rng"]

    # First 5m open return
    open5_n50 = bars.groupby("trade_date")["n50_close"].transform("first") / (m["d_open"] + 1e-9) - 1.0
    open5_bn = bars.groupby("trade_date")["bn_close"].transform("first") / (m["bn_d_open"] + 1e-9) - 1.0
    f["n50_open5m_ret_pct"] = open5_n50
    f["bn_open5m_ret_pct"] = open5_bn
    f["n50_gap_align_drive"] = np.sign(f["n50_overnight_gap_pct"]) * open5_n50 * 100.0

    # Intraday session levels, ORB15, ORB30, TWAP
    day_hi = bars.groupby("trade_date")["n50_high"].cummax()
    day_lo = bars.groupby("trade_date")["n50_low"].cummin()
    bn_day_hi = bars.groupby("trade_date")["bn_high"].cummax()
    bn_day_lo = bars.groupby("trade_date")["bn_low"].cummin()
    twap_n50 = bars.groupby("trade_date")["n50_close"].expanding().mean().reset_index(level=0, drop=True)
    twap_bn = bars.groupby("trade_date")["bn_close"].expanding().mean().reset_index(level=0, drop=True)

    f["n50_dist_twap_atr"] = ((c - twap_n50) / (atr14 + 1e-9)).clip(-15, 15)
    f["bn_dist_twap_atr"] = ((bc - twap_bn) / (bn_atr14 + 1e-9)).clip(-15, 15)
    f["n50_intraday_from_open_atr"] = ((c - m["d_open"]) / (atr14 + 1e-9)).clip(-20, 20)
    f["bn_intraday_from_open_atr"] = ((bc - m["bn_d_open"]) / (bn_atr14 + 1e-9)).clip(-20, 20)
    f["n50_dist_day_high_atr"] = ((c - day_hi) / (atr14 + 1e-9)).clip(-20, 0)
    f["n50_dist_day_low_atr"] = ((c - day_lo) / (atr14 + 1e-9)).clip(0, 20)
    f["n50_pos_in_day_range"] = ((c - day_lo) / (day_hi - day_lo + 1e-9)).clip(0, 1)
    f["bn_pos_in_day_range"] = ((bc - bn_day_lo) / (bn_day_hi - bn_day_lo + 1e-9)).clip(0, 1)
    f["bn_minus_n50_day_pos"] = f["bn_pos_in_day_range"] - f["n50_pos_in_day_range"]

    # ORB 15m (first 3 bars) & ORB 30m (first 6 bars)
    orb15 = bars[bars["bar_idx"] < 3].groupby("trade_date").agg(orb15_hi=("n50_high", "max"), orb15_lo=("n50_low", "min"))
    orb30 = bars[bars["bar_idx"] < 6].groupby("trade_date").agg(orb30_hi=("n50_high", "max"), orb30_lo=("n50_low", "min"))
    m_orb = bars[["trade_date"]].join(orb15, on="trade_date").join(orb30, on="trade_date")
    f["n50_dist_orb15_hi_atr"] = ((c - m_orb["orb15_hi"]) / (atr14 + 1e-9)).clip(-15, 15)
    f["n50_dist_orb15_lo_atr"] = ((c - m_orb["orb15_lo"]) / (atr14 + 1e-9)).clip(-15, 15)
    f["n50_orb15_brk_up"] = (c > m_orb["orb15_hi"]).astype(float)
    f["n50_orb15_brk_dn"] = (c < m_orb["orb15_lo"]).astype(float)
    f["n50_dist_orb30_hi_atr"] = ((c - m_orb["orb30_hi"]) / (atr14 + 1e-9)).clip(-15, 15)
    f["n50_dist_orb30_lo_atr"] = ((c - m_orb["orb30_lo"]) / (atr14 + 1e-9)).clip(-15, 15)
    f["n50_orb30_brk_up"] = (c > m_orb["orb30_hi"]).astype(float)
    f["n50_orb30_brk_dn"] = (c < m_orb["orb30_lo"]).astype(float)

    # Volatility & Squeeze
    f["n50_atr14_pct"] = atr14_pct
    f["n50_atr5_pct"] = atr5_pct
    f["bn_atr14_pct"] = bn_atr14_pct
    f["bn_to_n50_atr_ratio"] = (bn_atr14_pct / (atr14_pct + 1e-9)).clip(0.3, 3.5)
    f["n50_atr_compress_5_28"] = (atr5 / (atr28 + 1e-9)).clip(0.2, 3.5)

    hl_log = np.log((h / (l + 1e-9)).clip(lower=1.0))
    co_log = np.log((c / (o + 1e-9)).clip(lower=1e-6))
    park_var = (hl_log ** 2) / (4.0 * np.log(2.0))
    gk_var = (0.5 * (hl_log ** 2) - (2.0 * np.log(2.0) - 1.0) * (co_log ** 2)).clip(lower=0.0)
    rs_var = (np.log((h / (c + 1e-9)).clip(lower=1e-6)) * np.log((h / (o + 1e-9)).clip(lower=1e-6)) +
              np.log((l / (c + 1e-9)).clip(lower=1e-6)) * np.log((l / (o + 1e-9)).clip(lower=1e-6))).clip(lower=0.0)

    gk_30m = np.sqrt(gk_var.rolling(6, min_periods=1).mean())
    gk_90m = np.sqrt(gk_var.rolling(18, min_periods=1).mean())
    f["n50_gk_vol_30m"] = gk_30m
    f["n50_park_vol_30m"] = np.sqrt(park_var.rolling(6, min_periods=1).mean())
    f["n50_gk_coil_6_18"] = (gk_30m / (gk_90m + 1e-9)).clip(0.2, 3.0)
    f["n50_rs_to_gk_30m"] = (np.sqrt(rs_var.rolling(6, min_periods=1).mean()) / (gk_30m + 1e-9)).clip(0.1, 3.0)

    bb_mid = c.rolling(20, min_periods=1).mean()
    bb_std = c.rolling(20, min_periods=1).std().fillna(0.0)
    f["n50_bb_width_pct"] = (4.0 * bb_std) / (bb_mid + 1e-9)
    f["n50_bb_pct_b"] = ((c - (bb_mid - 2.0 * bb_std)) / (4.0 * bb_std + 1e-9)).clip(-0.6, 1.6)
    f["n50_ttm_squeeze_ratio"] = ((2.0 * bb_std) / (1.5 * atr14 + 1e-9)).clip(0.1, 3.0)

    # Time & Calendar
    bar_norm = bars["bar_idx"] / 74.0
    f["bar_norm"] = bar_norm
    f["bar_sin"] = np.sin(2.0 * np.pi * bar_norm)
    f["bar_cos"] = np.cos(2.0 * np.pi * bar_norm)
    dow = bars["datetime_ist"].dt.dayofweek
    f["day_of_week"] = dow.astype(float)
    f["dte_weekly"] = ((3 - dow) % 5).astype(float)
    f["is_expiry_day"] = (dow == 3).astype(float)
    f["is_open_30m"] = (bars["bar_idx"] < 6).astype(float)
    f["is_morning"] = ((bars["bar_idx"] >= 6) & (bars["bar_idx"] < 33)).astype(float)
    f["is_midday"] = ((bars["bar_idx"] >= 33) & (bars["bar_idx"] < 51)).astype(float)
    f["is_afternoon"] = (bars["bar_idx"] >= 51).astype(float)

    # Multi-horizon returns, EMAs, RSI, MACD, Impulse, Candle structure
    for mins, nbars in [(5, 1), (10, 2), (15, 3), (30, 6), (60, 12), (120, 24)]:
        ret = c.pct_change(nbars).fillna(0.0)
        f[f"n50_ret_{mins}m"] = ret
        f[f"n50_ret_{mins}m_atr"] = ((c - c.shift(nbars)) / (atr14 + 1e-9)).fillna(0.0).clip(-10, 10)
        f[f"n50_impulse_{mins}m"] = (ret / (atr14_pct * np.sqrt(nbars) + 1e-9)).clip(-6, 6)
        if mins in (5, 15, 30, 60):
            bret = bc.pct_change(nbars).fillna(0.0)
            f[f"bn_ret_{mins}m"] = bret
            if mins in (5, 15, 30):
                f[f"bn_impulse_{mins}m"] = (bret / (bn_atr14_pct * np.sqrt(nbars) + 1e-9)).clip(-6, 6)
                f[f"bn_alpha_{mins}m_atr"] = ((bret - ret) / (atr14_pct + 1e-9)).clip(-8, 8)
            if mins == 60:
                f["bn_alpha_60m_atr"] = ((bret - ret) / (atr14_pct + 1e-9)).clip(-8, 8)

    f["n50_accel_15m_atr"] = (f["n50_ret_15m_atr"] - pd.Series(f["n50_ret_15m_atr"]).shift(3).fillna(0.0)).clip(-10, 10)
    f["n50_accel_30m_atr"] = (f["n50_ret_30m_atr"] - pd.Series(f["n50_ret_30m_atr"]).shift(6).fillna(0.0)).clip(-10, 10)

    ema5 = c.ewm(span=5, adjust=False).mean()
    ema9 = c.ewm(span=9, adjust=False).mean()
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    f["n50_dist_ema5_atr"] = ((c - ema5) / (atr14 + 1e-9)).clip(-10, 10)
    f["n50_dist_ema9_atr"] = ((c - ema9) / (atr14 + 1e-9)).clip(-10, 10)
    f["n50_dist_ema20_atr"] = ((c - ema20) / (atr14 + 1e-9)).clip(-12, 12)
    f["n50_dist_ema50_atr"] = ((c - ema50) / (atr14 + 1e-9)).clip(-15, 15)
    f["n50_ema5_20_spread_atr"] = ((ema5 - ema20) / (atr14 + 1e-9)).clip(-10, 10)
    f["n50_ema9_slope_3b_atr"] = ((ema9 - ema9.shift(3)) / (atr14 + 1e-9)).fillna(0.0).clip(-6, 6)
    f["n50_retest_ema9_bull"] = ((l <= ema9) & (c > ema9)).astype(float)
    f["n50_retest_ema9_bear"] = ((h >= ema9) & (c < ema9)).astype(float)

    f["n50_rsi_14"] = _rsi(c, 14)
    f["n50_rsi_9"] = _rsi(c, 9)
    f["bn_rsi_14"] = _rsi(bc, 14)
    f["bn_rsi_minus_n50"] = f["bn_rsi_14"] - f["n50_rsi_14"]

    macd_line = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    f["n50_macd_hist_atr"] = ((macd_line - macd_sig) / (atr14 + 1e-9)).clip(-5, 5)

    # Rolling range, breakouts, efficiency ratio, choppiness
    for mins, nbars in [(30, 6), (60, 12), (120, 24)]:
        rh = h.rolling(nbars, min_periods=1).max()
        rl = l.rolling(nbars, min_periods=1).min()
        f[f"n50_dist_rh_{mins}m_atr"] = ((c - rh) / (atr14 + 1e-9)).clip(-15, 0)
        f[f"n50_dist_rl_{mins}m_atr"] = ((c - rl) / (atr14 + 1e-9)).clip(0, 15)
        f[f"n50_pos_in_rng_{mins}m"] = ((c - rl) / (rh - rl + 1e-9)).clip(0, 1)
        f[f"n50_brk_up_{mins}m"] = (c > rh.shift(1)).astype(float)
        f[f"n50_brk_dn_{mins}m"] = (c < rl.shift(1)).astype(float)
        if mins in (30, 60):
            net_move = (c - c.shift(nbars)).abs()
            sum_move = c.diff().abs().rolling(nbars, min_periods=1).sum()
            f[f"n50_er_{mins}m"] = (net_move / (sum_move + 1e-9)).fillna(0.0).clip(0, 1)
            tr_sum = (h - l).rolling(nbars, min_periods=1).sum()
            f[f"n50_chop_{mins}m"] = (100.0 * np.log10((tr_sum / (rh - rl + 1e-9)).clip(lower=1.0)) / np.log10(nbars)).clip(0, 100)

    # Candlestick structure
    rng = (h - l).clip(lower=1e-9)
    body = c - o
    f["cs_range_atr"] = (rng / (atr14 + 1e-9)).clip(0, 6)
    f["cs_body_atr"] = (body / (atr14 + 1e-9)).clip(-5, 5)
    f["cs_body_ratio"] = (body.abs() / rng).clip(0, 1)
    f["cs_clv"] = ((2.0 * c - h - l) / rng).clip(-1, 1)
    f["cs_upper_wick"] = ((h - np.maximum(o, c)) / rng).clip(0, 1)
    f["cs_lower_wick"] = ((np.minimum(o, c) - l) / rng).clip(0, 1)
    f["n50_wick_imbal_5m"] = f["cs_lower_wick"] - f["cs_upper_wick"]
    f["n50_wick_imbal_15m"] = pd.Series(f["n50_wick_imbal_5m"]).rolling(3, min_periods=1).mean()
    f["is_inside_5m_bar"] = ((h <= h.shift(1)) & (l >= l.shift(1))).astype(float)
    f["is_nr4_5m_bar"] = (rng <= rng.rolling(4, min_periods=1).min()).astype(float)
    f["is_nr7_5m_bar"] = (rng <= rng.rolling(7, min_periods=1).min()).astype(float)

    for mins, nbars in [(15, 3), (30, 6)]:
        o_m = o.shift(nbars - 1).bfill()
        h_m = h.rolling(nbars, min_periods=1).max()
        l_m = l.rolling(nbars, min_periods=1).min()
        r_m = (h_m - l_m).clip(lower=1e-9)
        f[f"n50_{mins}m_body_atr"] = ((c - o_m) / (atr14 + 1e-9)).clip(-6, 6)
        f[f"n50_{mins}m_body_ratio"] = ((c - o_m).abs() / r_m).clip(0, 1)
        f[f"n50_{mins}m_close_loc"] = ((c - l_m) / r_m).clip(0, 1)

    up_bar = (c > o).astype(int)
    dn_bar = (c < o).astype(int)
    f["n50_consec_up_5m"] = up_bar.groupby((up_bar == 0).cumsum()).cumsum().astype(float).clip(0, 10)
    f["n50_consec_dn_5m"] = dn_bar.groupby((dn_bar == 0).cumsum()).cumsum().astype(float).clip(0, 10)

    # Bank Nifty correlation & beta (60m = 12 bars)
    r_n50 = c.pct_change().fillna(0.0)
    r_bn = bc.pct_change().fillna(0.0)
    f["bn_corr_60m"] = r_bn.rolling(12, min_periods=3).corr(r_n50).fillna(0.0).clip(-1, 1)
    cov_60 = r_bn.rolling(12, min_periods=3).cov(r_n50)
    var_60 = r_n50.rolling(12, min_periods=3).var() + 1e-12
    f["bn_beta_60m"] = (cov_60 / var_60).fillna(1.0).clip(-3, 5)

    # Breadth features across 5 indices (n500, fin, nxt, mid, sml)
    day_pos_list, above_twap_list, up5_list, up15_list = [], [], [], []
    ret5_list, ret15_list, ret30_list = [], [], []
    new_hi_list, new_lo_list, brk_up30_list, brk_dn30_list = [], [], [], []

    for bk in BREADTH_KEYS:
        bc_i = bars[f"{bk}_close"]
        bh_i = bars[f"{bk}_high"]
        bl_i = bars[f"{bk}_low"]
        dhi_i = bars.groupby("trade_date")[f"{bk}_high"].cummax()
        dlo_i = bars.groupby("trade_date")[f"{bk}_low"].cummin()
        twap_i = bars.groupby("trade_date")[f"{bk}_close"].expanding().mean().reset_index(level=0, drop=True)
        dpos_i = ((bc_i - dlo_i) / (dhi_i - dlo_i + 1e-9)).clip(0, 1)

        r5_i = bc_i.pct_change(1).fillna(0.0)
        r15_i = bc_i.pct_change(3).fillna(0.0)
        r30_i = bc_i.pct_change(6).fillna(0.0)

        f[f"br_{bk}_ret_5m"] = r5_i
        f[f"br_{bk}_ret_15m"] = r15_i
        f[f"br_{bk}_spread_n50_15m"] = r15_i - f["n50_ret_15m"]
        f[f"br_{bk}_spread_n50_30m"] = r30_i - f["n50_ret_30m"]
        f[f"br_{bk}_day_pos_diff"] = dpos_i - f["n50_pos_in_day_range"]

        day_pos_list.append(dpos_i)
        above_twap_list.append((bc_i > twap_i).astype(float))
        up5_list.append((r5_i > 0).astype(float))
        up15_list.append((r15_i > 0).astype(float))
        ret5_list.append(r5_i)
        ret15_list.append(r15_i)
        ret30_list.append(r30_i)
        new_hi_list.append((bh_i >= dhi_i).astype(float))
        new_lo_list.append((bl_i <= dlo_i).astype(float))
        rh30_i = bh_i.rolling(6, min_periods=1).max().shift(1)
        rl30_i = bl_i.rolling(6, min_periods=1).min().shift(1)
        brk_up30_list.append((bc_i > rh30_i).astype(float))
        brk_dn30_list.append((bc_i < rl30_i).astype(float))

    f["breadth_day_pos_mean"] = pd.concat(day_pos_list, axis=1).mean(axis=1)
    f["breadth_above_twap_fr"] = pd.concat(above_twap_list, axis=1).mean(axis=1)
    f["breadth_up_5m_frac"] = pd.concat(up5_list, axis=1).mean(axis=1)
    f["breadth_up_15m_frac"] = pd.concat(up15_list, axis=1).mean(axis=1)
    f["breadth_ret5_mean_atr"] = pd.concat(ret5_list, axis=1).mean(axis=1) / (atr14_pct + 1e-9)
    f["breadth_ret15_mean_atr"] = pd.concat(ret15_list, axis=1).mean(axis=1) / (atr14_pct + 1e-9)
    f["breadth_ret30_mean_atr"] = pd.concat(ret30_list, axis=1).mean(axis=1) / (atr14_pct + 1e-9)
    f["breadth_disp_15m_atr"] = pd.concat(ret15_list, axis=1).std(axis=1).fillna(0.0) / (atr14_pct + 1e-9)
    f["breadth_new_day_hi_fr"] = pd.concat(new_hi_list, axis=1).mean(axis=1)
    f["breadth_new_day_lo_fr"] = pd.concat(new_lo_list, axis=1).mean(axis=1)
    f["breadth_net_day_hl_fr"] = f["breadth_new_day_hi_fr"] - f["breadth_new_day_lo_fr"]
    f["breadth_brk_up30_fr"] = pd.concat(brk_up30_list, axis=1).mean(axis=1)
    f["breadth_brk_dn30_fr"] = pd.concat(brk_dn30_list, axis=1).mean(axis=1)
    f["breadth_net_brk30_fr"] = f["breadth_brk_up30_fr"] - f["breadth_brk_dn30_fr"]

    X = pd.DataFrame({col: f.get(col, 0.0) for col in feat_names}, index=bars.index)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
    return bars, X, feat_names


def build_v7b_features(df_1m: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], bool]:
    """
    Build 5-minute bars and the 175-feature matrix.
    Returns (bars_5m, X_df, feature_names, is_exact_notebook_parity).
    """
    if has_exact_notebook_features():
        mod = importlib.import_module("exact_v7_features")
        bars, X, cols = mod.build_exact_features(df_1m)
        return bars, X, cols, True
    bars, X, cols = build_fallback_features_5m(df_1m)
    return bars, X, cols, False
