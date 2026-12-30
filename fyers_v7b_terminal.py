"""
================================================================================
NIFTY 50 — FYERS V7b PRO PAPER-TRADING TERMINAL (v2.0)
================================================================================
Single-file Streamlit terminal featuring:
  • Sleek Obsidian Dark Trading-Desk UI (custom KPI cards, Trade Signal Cards,
    interactive Plotly 5-min Candlestick Chart with BUY CE / BUY PE / Exit markers)
  • Daily Fyers API v3 Browser Login Gate (auto-resets daily after 06:30 AM IST)
  • NEW: Today / 1-Day / Custom Date-Range Paper-Trade Simulator with your exact
    frozen V7b Track 2 models (or Offline Demo mode when market is closed):
      - Fetches NIFTY50 + BANKNIFTY + 5 Breadth indices (26-day warmup + range)
      - Computes strictly causal 20-day rolling thresholds (tau_CE, tau_PE, Sniper)
      - Evaluates exact 1-minute intra-bar SL / Target / 1.0R Trail / 60m Time exits
      - Shows candlestick chart with CALL & PUT buy markers, 0m vs +1m lag P&L,
        trade-by-trade execution cards, daily breakdown, and 5-min prediction table
  • Live Fyers Data WebSocket Desk (09:00–15:30 IST) + Quick Manual Paper Ticket
  • Exact post-April 2026 NSE Nifty 50 charges (65 lot, 0.15% sell STT, 0.03553%
    NSE txn incl. IPFT, Rs 10/cr SEBI, 0.003% stamp, 18% GST). Zero live orders!

Run:
    pip install "fyers-apiv3>=3.3.0" streamlit plotly pandas numpy scipy lightgbm xgboost
    streamlit run fyers_v7b_pro_terminal.py
================================================================================
"""
from __future__ import annotations

import csv
import os
import threading
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from scipy.special import expit

try:
    import lightgbm as lgb
    import xgboost as xgb
    HAS_ML_LIBS = True
except Exception:
    lgb = None
    xgb = None
    HAS_ML_LIBS = False

try:
    from fyers_apiv3 import fyersModel
    from fyers_apiv3.FyersWebsocket import data_ws
    HAS_FYERS = True
except Exception:
    fyersModel = None
    data_ws = None
    HAS_FYERS = False

# ==============================================================================
# 1. CONSTANTS, PATHS & VERIFIED LATE-2026 SPECS
# ==============================================================================
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOGS_DIR   = os.path.join(BASE_DIR, "terminal_logs")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

IST = timezone(timedelta(hours=5, minutes=30))
EPS = 1e-8
BAR_MIN = 5
BARS_PER_DAY = 75
ENTRY_END_BAR = 65        # 14:45 IST close
EOD_SQUAREOFF_MOD = 373   # 15:28 IST hard exit
ROLLING_Q_DAYS = 20
WARMUP_CAL_DAYS = 48

CORE_SYMBOLS = {
    "n50": "NSE:NIFTY50-INDEX",
    "bn":  "NSE:NIFTYBANK-INDEX",
}
BREADTH_SYMBOLS = {
    "n500": "NSE:NIFTY500-INDEX",
    "fin":  "NSE:FINNIFTY-INDEX",
    "nxt":  "NSE:NIFTYNXT50-INDEX",
    "mid":  "NSE:NIFTYMIDCAP100-INDEX",
    "sml":  "NSE:NIFTYSMLCAP100-INDEX",
}
ALL_INDEX_SYMBOLS = {**CORE_SYMBOLS, **BREADTH_SYMBOLS}
SYMBOL_TO_TAG = {v: k for k, v in ALL_INDEX_SYMBOLS.items()}

# Frozen V7 Track 2 calibration (Notebook 09 / 09b)
MOVE_CAL_T, MOVE_CAL_B = 1.0246690273585453, -0.13240479563083865
DIR_CAL_T,  DIR_CAL_B  = 1.1384789619342888,  0.06709574265762867
EXPECTED_N_FEATURES = 175
MODEL_FILENAMES = {
    "move_lgb": "v7_t2_move_lgbm.txt",
    "move_xgb": "v7_t2_move_xgb.json",
    "dir_lgb":  "v7_t2_dir_lgbm.txt",
    "dir_xgb":  "v7_t2_dir_xgb.json",
}

PRESETS = {
    "rebal_1_2": {
        "label": "Rebal 1.2/d · 0.7CE + 0.5PE (PE ≥ 09:50) ★",
        "short": "REBAL 1.2/d",
        "q_ce": 0.0795, "q_pe": 0.9595, "start_bar_ce": 0, "start_bar_pe": 6,
    },
    "rebal_1_5": {
        "label": "Rebal 1.5/d · 0.7CE + 0.75PE (PE ≥ 09:50)",
        "short": "REBAL 1.5/d",
        "q_ce": 0.0795, "q_pe": 0.9249, "start_bar_ce": 0, "start_bar_pe": 6,
    },
    "sniper_ce_only": {
        "label": "Sniper CE Only · 0.20/d (09:20+ High Conviction)",
        "short": "SNIPER CE",
        "q_ce": 0.8843, "q_pe": 2.0, "start_bar_ce": 0, "start_bar_pe": 6,
    },
}
SNIPER_CE_Q = 0.8843

# Late-2026 NSE Nifty 50 options specs & statutory charges
OPT_LOT_SIZE     = 65
OPT_APPROX_DELTA = 0.50
STT_SELL_RATE    = 0.0015       # 0.15% sell premium (effective 1 Apr 2026)
EXCH_TXN_RATE    = 0.0003553    # 0.03553% turnover (NSE Nov 2026, incl. IPFT)
SEBI_FEE_RATE    = 10.0 / 1e7   # Rs 10 / crore turnover
STAMP_BUY_RATE   = 0.00003      # 0.003% buy value only
GST_RATE         = 0.18         # 18% on brokerage + exchange txn + SEBI fee

# ATR-scaled Triple Barrier & Pacing (Locked V7b)
ATR_STOP_MULT    = 1.50
STOP_MIN_PCT     = 0.0018
STOP_MAX_PCT     = 0.0030
RR_RATIO         = 2.00
EXIT_HORIZON_MIN = 60
TRAIL_ARM_RR     = 1.20
TRAIL_DIST_RR    = 1.00
MIN_PROB_CE      = 0.08
MIN_PROB_PE      = 0.08
MAX_TRADES_PER_DAY   = 3
MAX_MORNING_TRADES   = 2
MAX_AFTERNOON_TRADES = 2
MAX_STOPS_PER_DAY    = 2
NORMAL_COOLDOWN_MIN  = 5
STOP_COOLDOWN_MIN    = 20
REST_MIN_GAP_SEC     = 0.40


def calc_nse_option_charges(
    buy_price: float, sell_price: float, qty: int = OPT_LOT_SIZE, brokerage_per_order: float = 20.0
) -> dict:
    """Exact post-April 2026 NSE Nifty 50 options round-trip statutory charges."""
    buy_val  = max(buy_price, 0.0) * qty
    sell_val = max(sell_price, 0.0) * qty
    turnover = buy_val + sell_val
    brokerage = 2.0 * brokerage_per_order
    stt       = round(sell_val * STT_SELL_RATE, 2)
    exch_txn  = round(turnover * EXCH_TXN_RATE, 2)
    sebi_fee  = round(turnover * SEBI_FEE_RATE, 2)
    stamp     = round(buy_val * STAMP_BUY_RATE, 2)
    gst       = round(GST_RATE * (brokerage + exch_txn + sebi_fee), 2)
    total     = round(brokerage + stt + exch_txn + sebi_fee + stamp + gst, 2)
    return {
        "brokerage": round(brokerage, 2), "stt": stt, "exch_txn": exch_txn,
        "sebi_fee": sebi_fee, "stamp": stamp, "gst": gst, "total": total,
    }


def extract_auth_code(raw: str) -> str:
    raw = (raw or "").strip()
    if "auth_code=" in raw:
        qs = parse_qs(urlparse(raw).query)
        if "auth_code" in qs and qs["auth_code"]:
            return qs["auth_code"][0].strip()
    return raw


def _append_csv(path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


# ==============================================================================
# 2. EXACT V7b 175-FEATURE ENGINE (ZERO VIX, STRICTLY CAUSAL)
# ==============================================================================
def apply_bin_cal(p: np.ndarray, T: float, b: float) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return expit(np.log(p / (1.0 - p)) / T + b)


def build_v7_features_from_5m_panels(
    n50_o: np.ndarray, n50_h: np.ndarray, n50_l: np.ndarray, n50_c: np.ndarray,
    bn_o:  np.ndarray, bn_h:  np.ndarray, bn_l:  np.ndarray, bn_c:  np.ndarray,
    breadth_5m: dict,
    trade_dates: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    n_days = n50_c.shape[0]
    B = BARS_PER_DAY
    assert n50_c.shape == (n_days, B)

    def shift_2d(arr, k, fill=0.0):
        out = np.full_like(arr, fill, dtype=np.float64)
        if k > 0: out[:, k:] = arr[:, :-k]
        return out

    def ema_2d(arr, span):
        a = 2.0 / (span + 1.0)
        out = np.empty_like(arr, dtype=np.float64); out[:, 0] = arr[:, 0]
        for t in range(1, B): out[:, t] = a * arr[:, t] + (1.0 - a) * out[:, t - 1]
        return out

    def rma_seeded_2d(arr, period, prev_day_seed=None):
        a = 1.0 / period
        out = np.empty_like(arr, dtype=np.float64)
        out[:, 0] = (a * arr[:, 0] + (1.0 - a) * prev_day_seed) if prev_day_seed is not None else arr[:, 0]
        for t in range(1, B): out[:, t] = a * arr[:, t] + (1.0 - a) * out[:, t - 1]
        return out

    def rmean_2d(arr, win):
        cs = np.cumsum(arr, axis=1); out = np.empty_like(arr, dtype=np.float64)
        out[:, :win - 1] = cs[:, :win - 1] / np.arange(1, win, dtype=np.float64)
        out[:, win - 1]  = cs[:, win - 1] / win
        out[:, win:]     = (cs[:, win:] - cs[:, :-win]) / win
        return out

    def rsum_2d(arr, win):
        cs = np.cumsum(arr, axis=1); out = np.empty_like(arr, dtype=np.float64)
        out[:, :win] = cs[:, :win]; out[:, win:] = cs[:, win:] - cs[:, :-win]
        return out

    def rstd_2d(arr, win):
        m1 = rmean_2d(arr, win); m2 = rmean_2d(arr * arr, win)
        return np.sqrt(np.maximum(m2 - m1 * m1, 0.0))

    def rmax_2d(arr, win):
        out = np.empty_like(arr, dtype=np.float64)
        for t in range(B): out[:, t] = np.max(arr[:, max(0, t - win + 1) : t + 1], axis=1)
        return out

    def rmin_2d(arr, win):
        out = np.empty_like(arr, dtype=np.float64)
        for t in range(B): out[:, t] = np.min(arr[:, max(0, t - win + 1) : t + 1], axis=1)
        return out

    def tr_2d(h, l, c):
        pc = shift_2d(c, 1); pc[:, 0] = c[:, 0]
        tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc))); tr[:, 0] = h[:, 0] - l[:, 0]
        return tr

    def lret_2d(c, k):
        pc = shift_2d(c, k, fill=1.0); out = np.zeros_like(c)
        out[:, k:] = np.log(np.maximum(c[:, k:], EPS) / np.maximum(pc[:, k:], EPS))
        return out

    def rsi_2d(c, period):
        d = np.zeros_like(c); d[:, 1:] = c[:, 1:] - c[:, :-1]
        ag = rma_seeded_2d(np.where(d > 0, d, 0.0), period)
        al = rma_seeded_2d(np.where(d < 0, -d, 0.0), period)
        r = 100.0 - (100.0 / (1.0 + ag / (al + EPS))); r[:, 0] = 50.0
        return r

    def synth_tf(o, h, l, c, tf_bars):
        o_tf = shift_2d(o, tf_bars - 1, fill=0.0); o_tf[:, :tf_bars - 1] = o[:, [0]]
        return o_tf, rmax_2d(h, tf_bars), rmin_2d(l, tf_bars), c

    feats: dict[str, np.ndarray] = {}
    n50_tr, bn_tr = tr_2d(n50_h, n50_l, n50_c), tr_2d(bn_h, bn_l, bn_c)
    d_n50_med, d_bn_med = np.median(n50_tr, axis=1), np.median(bn_tr, axis=1)
    n50_seed = np.concatenate([[d_n50_med[0]], d_n50_med[:-1]])
    bn_seed  = np.concatenate([[d_bn_med[0]],  d_bn_med[:-1]])

    atr5   = rma_seeded_2d(n50_tr, 5, n50_seed)
    atr14  = rma_seeded_2d(n50_tr, 14, n50_seed)
    atr28  = rma_seeded_2d(n50_tr, 28, n50_seed)
    atr14_safe   = np.maximum(atr14, n50_c * 1e-5)
    atr14_pct    = atr14 / n50_c
    bn_atr14     = np.maximum(rma_seeded_2d(bn_tr, 14, bn_seed), bn_c * 1e-5)
    bn_atr14_pct = bn_atr14 / bn_c

    dyn_stop_2d   = np.clip(ATR_STOP_MULT * atr14_pct, STOP_MIN_PCT, STOP_MAX_PCT)
    dyn_target_2d = RR_RATIO * dyn_stop_2d

    d_n50_o, d_n50_h, d_n50_l, d_n50_c = n50_o[:, 0], np.max(n50_h, axis=1), np.min(n50_l, axis=1), n50_c[:, -1]
    d_bn_h,  d_bn_l,  d_bn_c           = np.max(bn_h, axis=1), np.min(bn_l, axis=1), bn_c[:, -1]
    d_rng_pct = (d_n50_h - d_n50_l) / np.maximum(d_n50_c, EPS)
    d_ret_pct = (d_n50_c - d_n50_o) / np.maximum(d_n50_o, EPS)

    pdh = np.concatenate([[np.nan], d_n50_h[:-1]])[:, None]
    pdl = np.concatenate([[np.nan], d_n50_l[:-1]])[:, None]
    pdc = np.concatenate([[np.nan], d_n50_c[:-1]])[:, None]
    p_bn_h = np.concatenate([[np.nan], d_bn_h[:-1]])[:, None]
    p_bn_l = np.concatenate([[np.nan], d_bn_l[:-1]])[:, None]
    p_bn_c = np.concatenate([[np.nan], d_bn_c[:-1]])[:, None]
    prev_day_rng = np.concatenate([[np.nan], d_rng_pct[:-1]])[:, None]
    prev_day_ret = np.concatenate([[np.nan], d_ret_pct[:-1]])[:, None]
    prev_5d_rng  = pd.Series(d_rng_pct).shift(1).rolling(5, min_periods=2).mean().to_numpy()[:, None]

    n50_gap = (n50_o[:, [0]] - pdc) / (pdc + EPS)
    bn_gap  = (bn_o[:, [0]]  - p_bn_c) / (p_bn_c + EPS)
    feats["n50_overnight_gap_pct"]   = np.broadcast_to(n50_gap, (n_days, B)).copy()
    feats["bn_overnight_gap_pct"]    = np.broadcast_to(bn_gap,  (n_days, B)).copy()
    feats["bn_minus_n50_gap_pct"]    = feats["bn_overnight_gap_pct"] - feats["n50_overnight_gap_pct"]
    feats["prev_day_rng_pct"]        = np.broadcast_to(prev_day_rng, (n_days, B)).copy()
    feats["prev_day_ret_pct"]        = np.broadcast_to(prev_day_ret, (n_days, B)).copy()
    feats["prev_5d_rng_pct"]         = np.broadcast_to(prev_5d_rng,  (n_days, B)).copy()
    feats["n50_dist_pdh_atr"]        = np.clip((n50_c - pdh) / atr14_safe, -20, 20)
    feats["n50_dist_pdl_atr"]        = np.clip((n50_c - pdl) / atr14_safe, -20, 20)
    feats["n50_dist_pdc_atr"]        = np.clip((n50_c - pdc) / atr14_safe, -20, 20)
    feats["n50_pos_in_prev_day_rng"] = np.clip((n50_c - pdl) / (pdh - pdl + EPS), -1.5, 2.5)
    feats["bn_pos_in_prev_day_rng"]  = np.clip((bn_c - p_bn_l) / (p_bn_h - p_bn_l + EPS), -1.5, 2.5)
    feats["bn_minus_n50_prev_pos"]   = feats["bn_pos_in_prev_day_rng"] - feats["n50_pos_in_prev_day_rng"]

    open5_n50 = (n50_c[:, [0]] - n50_o[:, [0]]) / np.maximum(n50_o[:, [0]], EPS)
    open5_bn  = (bn_c[:, [0]]  - bn_o[:, [0]])  / np.maximum(bn_o[:, [0]],  EPS)
    feats["n50_open5m_ret_pct"]         = np.broadcast_to(open5_n50, (n_days, B)).copy()
    feats["bn_open5m_ret_pct"]          = np.broadcast_to(open5_bn,  (n_days, B)).copy()
    feats["n50_intraday_from_open_atr"] = np.clip((n50_c - n50_o[:, [0]]) / atr14_safe, -20, 20)
    feats["bn_intraday_from_open_atr"]  = np.clip((bn_c  - bn_o[:, [0]])  / bn_atr14,   -20, 20)
    feats["n50_gap_align_drive"]        = np.clip(feats["n50_intraday_from_open_atr"] * np.sign(feats["n50_overnight_gap_pct"]), -10.0, 10.0)

    dh, dl = np.maximum.accumulate(n50_h, axis=1), np.minimum.accumulate(n50_l, axis=1)
    orb15_hi, orb15_lo = dh.copy(), dl.copy(); orb15_hi[:, 3:], orb15_lo[:, 3:] = dh[:, [2]], dl[:, [2]]
    orb30_hi, orb30_lo = dh.copy(), dl.copy(); orb30_hi[:, 6:], orb30_lo[:, 6:] = dh[:, [5]], dl[:, [5]]
    feats["n50_dist_orb15_hi_atr"] = np.clip((n50_c - orb15_hi) / atr14_safe, -15, 15)
    feats["n50_dist_orb15_lo_atr"] = np.clip((n50_c - orb15_lo) / atr14_safe, -15, 15)
    feats["n50_orb15_brk_up"]      = ((np.arange(B)[None, :] >= 3) & (n50_c > orb15_hi)).astype(np.float64)
    feats["n50_orb15_brk_dn"]      = ((np.arange(B)[None, :] >= 3) & (n50_c < orb15_lo)).astype(np.float64)
    feats["n50_dist_orb30_hi_atr"] = np.clip((n50_c - orb30_hi) / atr14_safe, -15, 15)
    feats["n50_dist_orb30_lo_atr"] = np.clip((n50_c - orb30_lo) / atr14_safe, -15, 15)
    feats["n50_orb30_brk_up"]      = ((np.arange(B)[None, :] >= 6) & (n50_c > orb30_hi)).astype(np.float64)
    feats["n50_orb30_brk_dn"]      = ((np.arange(B)[None, :] >= 6) & (n50_c < orb30_lo)).astype(np.float64)

    feats["n50_atr5_pct"]          = atr5 / n50_c
    feats["n50_atr14_pct"]         = atr14_pct
    feats["n50_atr_compress_5_28"] = atr5 / (atr28 + EPS)
    feats["bn_atr14_pct"]          = bn_atr14_pct
    feats["bn_to_n50_atr_ratio"]   = np.clip(bn_atr14_pct / (atr14_pct + EPS), 0.3, 4.0)

    ln_hl = np.log(np.maximum(n50_h, EPS) / np.maximum(n50_l, EPS))
    ln_co = np.log(np.maximum(n50_c, EPS) / np.maximum(n50_o, EPS))
    ln_hc = np.log(np.maximum(n50_h, EPS) / np.maximum(n50_c, EPS))
    ln_ho = np.log(np.maximum(n50_h, EPS) / np.maximum(n50_o, EPS))
    ln_lc = np.log(np.maximum(n50_l, EPS) / np.maximum(n50_c, EPS))
    ln_lo = np.log(np.maximum(n50_l, EPS) / np.maximum(n50_o, EPS))

    park_6 = np.sqrt(rmean_2d((ln_hl ** 2) / (4.0 * np.log(2.0)), 6) + EPS)
    gk_var = np.maximum(0.5 * (ln_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (ln_co ** 2), 0.0)
    rs_var = np.maximum(ln_hc * ln_ho + ln_lc * ln_lo, 0.0)
    gk_6, gk_18, rs_6 = np.sqrt(rmean_2d(gk_var, 6) + EPS), np.sqrt(rmean_2d(gk_var, 18) + EPS), np.sqrt(rmean_2d(rs_var, 6) + EPS)
    feats["n50_park_vol_30m"] = park_6
    feats["n50_gk_vol_30m"]   = gk_6
    feats["n50_gk_coil_6_18"] = np.clip(gk_6 / (gk_18 + EPS), 0.1, 4.0)
    feats["n50_rs_to_gk_30m"] = np.clip(rs_6 / (gk_6  + EPS), 0.0, 2.5)

    bb_mid = rmean_2d(n50_c, 20); bb_std = rstd_2d(n50_c, 20); bb_w = 4.0 * bb_std
    feats["n50_bb_width_pct"]      = bb_w / n50_c
    feats["n50_bb_pct_b"]          = np.clip((n50_c - (bb_mid - 2.0 * bb_std)) / (bb_w + EPS), -1.0, 2.0)
    feats["n50_ttm_squeeze_ratio"] = np.clip(bb_w / (3.0 * atr14_safe + EPS), 0.0, 4.0)

    bar_rng = np.maximum(n50_h - n50_l, EPS)
    prev_h, prev_l = shift_2d(n50_h, 1, fill=np.inf), shift_2d(n50_l, 1, fill=-np.inf)
    feats["is_inside_5m_bar"] = ((n50_h <= prev_h) & (n50_l >= prev_l)).astype(np.float64)
    feats["is_nr4_5m_bar"]    = (bar_rng <= rmin_2d(bar_rng, 4) + 1e-9).astype(np.float64)
    feats["is_nr7_5m_bar"]    = (bar_rng <= rmin_2d(bar_rng, 7) + 1e-9).astype(np.float64)

    body = n50_c - n50_o
    clv  = (2.0 * n50_c - n50_h - n50_l) / bar_rng
    imp1 = np.clip(clv * (bar_rng / atr14_safe), -6.0, 6.0)
    u_wk = (n50_h - np.maximum(n50_o, n50_c)) / bar_rng
    l_wk = (np.minimum(n50_o, n50_c) - n50_l) / bar_rng

    feats["cs_clv"]             = clv
    feats["cs_body_ratio"]      = body / bar_rng
    feats["cs_body_atr"]        = np.clip(body / atr14_safe, -5.0, 5.0)
    feats["cs_range_atr"]       = np.clip(bar_rng / atr14_safe, 0.0, 6.0)
    feats["cs_upper_wick"]      = u_wk
    feats["cs_lower_wick"]      = l_wk
    feats["n50_wick_imbal_5m"]  = l_wk - u_wk
    feats["n50_wick_imbal_15m"] = rmean_2d(l_wk - u_wk, 3)
    feats["n50_impulse_5m"]     = imp1
    feats["n50_impulse_15m"]    = rsum_2d(imp1, 3)
    feats["n50_impulse_30m"]    = rsum_2d(imp1, 6)
    feats["n50_impulse_60m"]    = rsum_2d(imp1, 12)

    up_b = (n50_c > n50_o).astype(np.float64); dn_b = (n50_c < n50_o).astype(np.float64)
    c_up = np.zeros_like(up_b); c_dn = np.zeros_like(dn_b)
    for t in range(B):
        c_up[:, t] = up_b[:, t] * (1.0 + (c_up[:, t - 1] if t > 0 else 0.0))
        c_dn[:, t] = dn_b[:, t] * (1.0 + (c_dn[:, t - 1] if t > 0 else 0.0))
    feats["n50_consec_up_5m"] = np.clip(c_up, 0, 10)
    feats["n50_consec_dn_5m"] = np.clip(c_dn, 0, 10)

    for kb, lbl in [(1, "5m"), (2, "10m"), (3, "15m"), (6, "30m"), (12, "60m"), (24, "120m")]:
        rk = lret_2d(n50_c, kb)
        feats[f"n50_ret_{lbl}"]     = rk
        feats[f"n50_ret_{lbl}_atr"] = np.clip(rk / (atr14_pct * np.sqrt(kb) + EPS), -6.0, 6.0)
    feats["n50_accel_15m_atr"] = feats["n50_ret_15m_atr"] - shift_2d(feats["n50_ret_15m_atr"], 3)
    feats["n50_accel_30m_atr"] = feats["n50_ret_30m_atr"] - shift_2d(feats["n50_ret_30m_atr"], 6)

    o15, h15, l15, c15 = synth_tf(n50_o, n50_h, n50_l, n50_c, 3)
    o30, h30, l30, c30 = synth_tf(n50_o, n50_h, n50_l, n50_c, 6)
    feats["n50_15m_body_ratio"] = (c15 - o15) / np.maximum(h15 - l15, EPS)
    feats["n50_15m_close_loc"]  = (c15 - l15) / np.maximum(h15 - l15, EPS)
    feats["n50_15m_body_atr"]   = np.clip((c15 - o15) / (atr14_safe * np.sqrt(3.0)), -6.0, 6.0)
    feats["n50_30m_body_ratio"] = (c30 - o30) / np.maximum(h30 - l30, EPS)
    feats["n50_30m_close_loc"]  = (c30 - l30) / np.maximum(h30 - l30, EPS)
    feats["n50_30m_body_atr"]   = np.clip((c30 - o30) / (atr14_safe * np.sqrt(6.0)), -6.0, 6.0)

    abs_dc = np.zeros_like(n50_c); abs_dc[:, 1:] = np.abs(n50_c[:, 1:] - n50_c[:, :-1])
    er6  = np.abs(n50_c - shift_2d(n50_c, 6))  / (rsum_2d(abs_dc, 6)  + EPS); er6[:, :6]   = 0.5
    er12 = np.abs(n50_c - shift_2d(n50_c, 12)) / (rsum_2d(abs_dc, 12) + EPS); er12[:, :12] = 0.5
    feats["n50_er_30m"] = np.clip(er6, 0.0, 1.0)
    feats["n50_er_60m"] = np.clip(er12, 0.0, 1.0)

    hh6,  ll6  = rmax_2d(n50_h, 6),  rmin_2d(n50_l, 6)
    hh12, ll12 = rmax_2d(n50_h, 12), rmin_2d(n50_l, 12)
    hh24, ll24 = rmax_2d(n50_h, 24), rmin_2d(n50_l, 24)
    feats["n50_chop_30m"] = np.clip(100.0 * np.log10(np.maximum(rsum_2d(n50_tr, 6)  / (hh6  - ll6  + EPS), 1.0)) / np.log10(6.0),  0.0, 100.0)
    feats["n50_chop_60m"] = np.clip(100.0 * np.log10(np.maximum(rsum_2d(n50_tr, 12) / (hh12 - ll12 + EPS), 1.0)) / np.log10(12.0), 0.0, 100.0)

    ema5, ema9, ema20, ema50 = ema_2d(n50_c, 5), ema_2d(n50_c, 9), ema_2d(n50_c, 20), ema_2d(n50_c, 50)
    feats["n50_dist_ema5_atr"]      = np.clip((n50_c - ema5)  / atr14_safe, -10, 10)
    feats["n50_dist_ema9_atr"]      = np.clip((n50_c - ema9)  / atr14_safe, -12, 12)
    feats["n50_dist_ema20_atr"]     = np.clip((n50_c - ema20) / atr14_safe, -15, 15)
    feats["n50_dist_ema50_atr"]     = np.clip((n50_c - ema50) / atr14_safe, -20, 20)
    feats["n50_ema5_20_spread_atr"] = np.clip((ema5 - ema20)  / atr14_safe, -10, 10)
    feats["n50_ema9_slope_3b_atr"]  = np.clip((ema9 - shift_2d(ema9, 3)) / atr14_safe, -6, 6)
    feats["n50_ema9_slope_3b_atr"][:, :3] = 0.0
    feats["n50_retest_ema9_bull"]   = ((ema9 > ema20) & (n50_l <= ema9) & (n50_c > ema9) & (clv > 0.2)).astype(np.float64)
    feats["n50_retest_ema9_bear"]   = ((ema9 < ema20) & (n50_h >= ema9) & (n50_c < ema9) & (clv < -0.2)).astype(np.float64)

    rsi9, rsi14 = rsi_2d(n50_c, 9), rsi_2d(n50_c, 14)
    feats["n50_rsi_9"]  = rsi9
    feats["n50_rsi_14"] = rsi14
    macd_h = (ema_2d(n50_c, 12) - ema_2d(n50_c, 26)) - ema_2d(ema_2d(n50_c, 12) - ema_2d(n50_c, 26), 9)
    feats["n50_macd_hist_atr"] = np.clip(macd_h / atr14_safe, -6, 6)

    tp   = (n50_h + n50_l + n50_c) / 3.0
    twap = np.cumsum(tp, axis=1) / np.arange(1, B + 1, dtype=np.float64)[None, :]
    feats["n50_dist_twap_atr"]     = np.clip((n50_c - twap) / atr14_safe, -15, 15)
    feats["n50_dist_day_high_atr"] = np.clip((n50_c - dh)   / atr14_safe, -20, 0)
    feats["n50_dist_day_low_atr"]  = np.clip((n50_c - dl)   / atr14_safe, 0, 20)
    feats["n50_pos_in_day_range"]  = (n50_c - dl) / (dh - dl + EPS)

    for w_lbl, rh, rl in [("30m", hh6, ll6), ("60m", hh12, ll12), ("120m", hh24, ll24)]:
        feats[f"n50_dist_rh_{w_lbl}_atr"] = np.clip((n50_c - rh) / atr14_safe, -15, 0)
        feats[f"n50_dist_rl_{w_lbl}_atr"] = np.clip((n50_c - rl) / atr14_safe, 0, 15)
        feats[f"n50_pos_in_rng_{w_lbl}"]  = (n50_c - rl) / (rh - rl + EPS)
        feats[f"n50_brk_up_{w_lbl}"] = (n50_c > shift_2d(rh, 1, fill=np.inf)).astype(np.float64)
        feats[f"n50_brk_dn_{w_lbl}"] = (n50_c < shift_2d(rl, 1, fill=-np.inf)).astype(np.float64)

    bn_r1, bn_r3, bn_r6, bn_r12 = lret_2d(bn_c, 1), lret_2d(bn_c, 3), lret_2d(bn_c, 6), lret_2d(bn_c, 12)
    mx, my, mxy = rmean_2d(feats["n50_ret_5m"], 12), rmean_2d(bn_r1, 12), rmean_2d(feats["n50_ret_5m"] * bn_r1, 12)
    vx = np.maximum(rmean_2d(feats["n50_ret_5m"] ** 2, 12) - mx * mx, 1e-12)
    vy = np.maximum(rmean_2d(bn_r1 ** 2, 12) - my * my, 1e-12)
    beta_bn = np.clip((mxy - mx * my) / vx, 0.3, 2.5); beta_bn[:, :3] = 1.2
    corr_bn = np.clip((mxy - mx * my) / (np.sqrt(vx * vy) + EPS), -1.0, 1.0); corr_bn[:, :3] = 0.7
    feats["bn_beta_60m"] = beta_bn
    feats["bn_corr_60m"] = corr_bn
    for kb, lbl, brk in [(1, "5m", bn_r1), (3, "15m", bn_r3), (6, "30m", bn_r6), (12, "60m", bn_r12)]:
        feats[f"bn_ret_{lbl}"]       = brk
        feats[f"bn_alpha_{lbl}_atr"] = np.clip((brk - beta_bn * feats[f"n50_ret_{lbl}"]) / (atr14_pct * np.sqrt(kb) + EPS), -6, 6)

    bn_clv  = (2.0 * bn_c - bn_h - bn_l) / np.maximum(bn_h - bn_l, EPS)
    bn_imp1 = np.clip(bn_clv * ((bn_h - bn_l) / bn_atr14), -6, 6)
    feats["bn_impulse_5m"]  = bn_imp1
    feats["bn_impulse_15m"] = rsum_2d(bn_imp1, 3)
    feats["bn_impulse_30m"] = rsum_2d(bn_imp1, 6)

    bn_dh, bn_dl = np.maximum.accumulate(bn_h, axis=1), np.minimum.accumulate(bn_l, axis=1)
    bn_twap = np.cumsum((bn_h + bn_l + bn_c) / 3.0, axis=1) / np.arange(1, B + 1, dtype=np.float64)[None, :]
    feats["bn_dist_twap_atr"]     = np.clip((bn_c - bn_twap) / bn_atr14, -15, 15)
    feats["bn_pos_in_day_range"]  = (bn_c - bn_dl) / (bn_dh - bn_dl + EPS)
    feats["bn_minus_n50_day_pos"] = feats["bn_pos_in_day_range"] - feats["n50_pos_in_day_range"]
    feats["bn_rsi_14"]            = rsi_2d(bn_c, 14)
    feats["bn_rsi_minus_n50"]     = feats["bn_rsi_14"] - rsi14

    b_2d = np.broadcast_to(np.arange(B, dtype=np.float64)[None, :], (n_days, B))
    feats["bar_norm"]     = b_2d / (B - 1.0)
    feats["bar_sin"]      = np.sin(2.0 * np.pi * b_2d / B)
    feats["bar_cos"]      = np.cos(2.0 * np.pi * b_2d / B)
    feats["is_open_30m"]  = (b_2d < 6).astype(np.float64)
    feats["is_morning"]   = ((b_2d >= 6)  & (b_2d < 33)).astype(np.float64)
    feats["is_midday"]    = ((b_2d >= 33) & (b_2d < 51)).astype(np.float64)
    feats["is_afternoon"] = (b_2d >= 51).astype(np.float64)

    dt_idx = pd.to_datetime(trade_dates)
    dte_1d = np.zeros(n_days, dtype=np.float64)
    for i, d_ts in enumerate(dt_idx):
        exp_dow = 1 if d_ts >= pd.Timestamp("2025-09-01") else 3
        raw_dte = (exp_dow - d_ts.weekday()) % 7
        if i + 1 < n_days and raw_dte > 0 and dt_idx[i + 1] > (d_ts + pd.Timedelta(days=int(raw_dte))):
            raw_dte = 0
        dte_1d[i] = float(raw_dte)
    feats["dte_weekly"]    = np.broadcast_to(dte_1d[:, None], (n_days, B)).copy()
    feats["is_expiry_day"] = (feats["dte_weekly"] == 0.0).astype(np.float64)
    feats["day_of_week"]   = np.broadcast_to(dt_idx.dayofweek.to_numpy(dtype=np.float64)[:, None], (n_days, B)).copy()

    r5_list   = [feats["n50_ret_5m"],  bn_r1]
    r15_list  = [feats["n50_ret_15m"], bn_r3]
    r30_list  = [feats["n50_ret_30m"], bn_r6]
    dpos_list = [feats["n50_pos_in_day_range"], feats["bn_pos_in_day_range"]]

    up5_v     = (feats["n50_ret_5m"]  > 0).astype(np.float64) + (bn_r1 > 0).astype(np.float64)
    up15_v    = (feats["n50_ret_15m"] > 0).astype(np.float64) + (bn_r3 > 0).astype(np.float64)
    abv_tw_v  = (n50_c > twap).astype(np.float64) + (bn_c > bn_twap).astype(np.float64)
    brk_u30_v = feats["n50_brk_up_30m"] + (bn_c > shift_2d(rmax_2d(bn_h, 6), 1, fill=np.inf)).astype(np.float64)
    brk_d30_v = feats["n50_brk_dn_30m"] + (bn_c < shift_2d(rmin_2d(bn_l, 6), 1, fill=-np.inf)).astype(np.float64)
    new_hi_v  = (n50_h >= dh - 1e-9).astype(np.float64) + (bn_h >= bn_dh - 1e-9).astype(np.float64)
    new_lo_v  = (n50_l <= dl + 1e-9).astype(np.float64) + (bn_l <= bn_dl + 1e-9).astype(np.float64)

    for tag in ["n500", "fin", "nxt", "mid", "sml"]:
        bo5, bh5, bl5, bc5 = breadth_5m[tag]
        br1, br3, br6 = lret_2d(bc5, 1), lret_2d(bc5, 3), lret_2d(bc5, 6)
        bdh, bdl = np.maximum.accumulate(bh5, axis=1), np.minimum.accumulate(bl5, axis=1)
        btwap = np.cumsum((bh5 + bl5 + bc5) / 3.0, axis=1) / np.arange(1, B + 1, dtype=np.float64)[None, :]
        bpos  = (bc5 - bdl) / (bdh - bdl + EPS)

        feats[f"br_{tag}_ret_5m"]         = br1
        feats[f"br_{tag}_ret_15m"]        = br3
        feats[f"br_{tag}_spread_n50_15m"] = br3 - feats["n50_ret_15m"]
        feats[f"br_{tag}_spread_n50_30m"] = br6 - feats["n50_ret_30m"]
        feats[f"br_{tag}_day_pos_diff"]   = bpos - feats["n50_pos_in_day_range"]

        r5_list.append(br1); r15_list.append(br3); r30_list.append(br6); dpos_list.append(bpos)
        up5_v     += (br1 > 0).astype(np.float64)
        up15_v    += (br3 > 0).astype(np.float64)
        abv_tw_v  += (bc5 > btwap).astype(np.float64)
        brk_u30_v += (bc5 > shift_2d(rmax_2d(bh5, 6), 1, fill=np.inf)).astype(np.float64)
        brk_d30_v += (bc5 < shift_2d(rmin_2d(bl5, 6), 1, fill=-np.inf)).astype(np.float64)
        new_hi_v  += (bh5 >= bdh - 1e-9).astype(np.float64)
        new_lo_v  += (bl5 <= bdl + 1e-9).astype(np.float64)

    n_idx = float(len(r5_list))
    r15_stack = np.stack(r15_list, axis=0)
    feats["breadth_up_5m_frac"]    = up5_v / n_idx
    feats["breadth_up_15m_frac"]   = up15_v / n_idx
    feats["breadth_above_twap_fr"] = abv_tw_v / n_idx
    feats["breadth_brk_up30_fr"]   = brk_u30_v / n_idx
    feats["breadth_brk_dn30_fr"]   = brk_d30_v / n_idx
    feats["breadth_net_brk30_fr"]  = feats["breadth_brk_up30_fr"] - feats["breadth_brk_dn30_fr"]
    feats["breadth_new_day_hi_fr"] = new_hi_v / n_idx
    feats["breadth_new_day_lo_fr"] = new_lo_v / n_idx
    feats["breadth_net_day_hl_fr"] = feats["breadth_new_day_hi_fr"] - feats["breadth_new_day_lo_fr"]
    feats["breadth_ret5_mean_atr"]  = np.clip(np.mean(np.stack(r5_list,  axis=0), axis=0) / (atr14_pct + EPS), -6, 6)
    feats["breadth_ret15_mean_atr"] = np.clip(np.mean(r15_stack, axis=0) / (atr14_pct * np.sqrt(3.0) + EPS), -6, 6)
    feats["breadth_ret30_mean_atr"] = np.clip(np.mean(np.stack(r30_list, axis=0), axis=0) / (atr14_pct * np.sqrt(6.0) + EPS), -6, 6)
    feats["breadth_disp_15m_atr"]   = np.clip(np.std(r15_stack, axis=0)  / (atr14_pct * np.sqrt(3.0) + EPS), 0, 6)
    feats["breadth_day_pos_mean"]   = np.mean(np.stack(dpos_list, axis=0), axis=0)

    feat_cols = list(feats.keys())
    assert len(feat_cols) == EXPECTED_N_FEATURES, f"Got {len(feat_cols)}, expected {EXPECTED_N_FEATURES}"

    out = pd.DataFrame({c: feats[c].ravel().astype(np.float32) for c in feat_cols})
    out["trade_date"]     = np.repeat(np.array(trade_dates), B)
    out["bar_idx"]        = np.tile(np.arange(B, dtype=np.int16), n_days)
    out["minute_of_day"]  = (out["bar_idx"].to_numpy(dtype=np.int32) * BAR_MIN + (BAR_MIN - 1)).astype(np.int16)
    out["n50_open"]       = n50_o.ravel().astype(np.float64)
    out["n50_high"]       = n50_h.ravel().astype(np.float64)
    out["n50_low"]        = n50_l.ravel().astype(np.float64)
    out["n50_close"]      = n50_c.ravel().astype(np.float64)
    out["bn_close"]       = bn_c.ravel().astype(np.float64)
    out["dyn_stop_pct"]   = dyn_stop_2d.ravel().astype(np.float64)
    out["dyn_target_pct"] = dyn_target_2d.ravel().astype(np.float64)
    return out, feat_cols


def compute_locked_thresholds(
    hist_df: pd.DataFrame, p_bo: np.ndarray, p_bd: np.ndarray,
    q_ce: float, q_pe: float, start_bar_ce: int = 0, start_bar_pe: int = 6,
) -> dict:
    dates = hist_df["trade_date"].to_numpy()
    bars  = hist_df["bar_idx"].to_numpy(dtype=np.int32)
    uniq  = list(pd.unique(dates))[-ROLLING_Q_DAYS:]
    e_ce  = (p_bo - p_bd).astype(np.float64)
    e_pe  = -e_ce

    ce_pool, pe_pool = [], []
    for d in uniq:
        mc = (dates == d) & (bars >= start_bar_ce) & (bars <= ENTRY_END_BAR) & (e_ce > 0.0)
        mp = (dates == d) & (bars >= start_bar_pe) & (bars <= ENTRY_END_BAR) & (e_pe > 0.0)
        if mc.any(): ce_pool.append(e_ce[mc])
        if mp.any(): pe_pool.append(e_pe[mp])

    ce_arr = np.concatenate(ce_pool) if ce_pool else np.array([0.04])
    pe_arr = np.concatenate(pe_pool) if pe_pool else np.array([0.06])
    return {
        "warmup_days": len(uniq),
        "window": f"{uniq[0]} → {uniq[-1]}" if uniq else "",
        "tau_ce": 9.9 if q_ce > 1.0 else float(np.quantile(ce_arr, q_ce)),
        "tau_pe": 9.9 if q_pe > 1.0 else float(np.quantile(pe_arr, q_pe)),
        "tau_sniper_ce": float(np.quantile(ce_arr, SNIPER_CE_Q)),
    }


# ==============================================================================
# 3. HISTORICAL / TODAY 1-DAY OR DATE-RANGE PAPER-TRADE SIMULATOR
# ==============================================================================
def _fetch_fyers_history_chunked(
    fyers, symbol: str, resolution: str, start_d: date, end_d: date
) -> pd.DataFrame:
    frames = []
    cur = start_d
    while cur <= end_d:
        nxt = min(cur + timedelta(days=80), end_d)
        time.sleep(REST_MIN_GAP_SEC)
        resp = fyers.history(data={
            "symbol": symbol,
            "resolution": resolution,
            "date_format": "1",
            "range_from": cur.strftime("%Y-%m-%d"),
            "range_to": nxt.strftime("%Y-%m-%d"),
            "cont_flag": "1",
        })
        if not isinstance(resp, dict) or resp.get("s") != "ok":
            if isinstance(resp, dict) and resp.get("s") == "no_data":
                cur = nxt + timedelta(days=1)
                continue
            raise RuntimeError(f"Fyers history error for {symbol} ({cur}→{nxt}): {resp}")
        candles = resp.get("candles", [])
        if candles:
            frames.append(pd.DataFrame(candles, columns=["epoch", "open", "high", "low", "close", "volume"]))
        cur = nxt + timedelta(days=1)

    if not frames:
        return pd.DataFrame(columns=["epoch", "open", "high", "low", "close", "volume", "trade_date", "mod"])
    df = pd.concat(frames, ignore_index=True).drop_duplicates("epoch").sort_values("epoch").reset_index(drop=True)
    dt_s = pd.to_datetime(df["epoch"], unit="s", utc=True).dt.tz_convert(IST)
    df["trade_date"] = dt_s.dt.strftime("%Y-%m-%d")
    df["mod"]        = dt_s.dt.hour * 60 + dt_s.dt.minute - 555
    df = df[(df["mod"] >= 0) & (df["mod"] < 375)].reset_index(drop=True)
    return df


def _simulate_day_range_core(
    feat_df: pd.DataFrame,
    p_move: np.ndarray, p_up: np.ndarray, p_bo: np.ndarray, p_bd: np.ndarray,
    day_1m_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    target_dates: list[str],
    preset_key: str,
    lots: int = 1,
    brokerage_per_order: float = 20.0,
    delay_1m: int = 0,
    ref_opt_prem: float = 145.0,
    valid_bar_max_by_day: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pr = PRESETS[preset_key]
    q_ce, q_pe = pr["q_ce"], pr["q_pe"]
    sb_ce, sb_pe = pr["start_bar_ce"], pr["start_bar_pe"]

    all_dates = list(pd.unique(feat_df["trade_date"]))
    target_set = set(target_dates)
    dates_arr = feat_df["trade_date"].to_numpy()
    bars_arr  = feat_df["bar_idx"].to_numpy(dtype=np.int32)
    e_ce_all  = (p_bo - p_bd).astype(np.float64)
    e_pe_all  = -e_ce_all

    hq_ce: list[np.ndarray] = []
    hq_pe: list[np.ndarray] = []
    trades: list[dict] = []
    bar_rows: list[dict] = []
    qty = max(1, int(lots)) * OPT_LOT_SIZE

    for d_str in all_dates:
        d_mask = (dates_arr == d_str)
        d_idx  = np.flatnonzero(d_mask)

        if len(hq_ce) > 0:
            ce_pool = np.concatenate(hq_ce[-ROLLING_Q_DAYS:])
            tau_ce = 9.9 if q_ce > 1.0 else float(np.quantile(ce_pool, q_ce))
            tau_sniper = float(np.quantile(ce_pool, SNIPER_CE_Q))
        else:
            tau_ce, tau_sniper = 0.04, 0.06

        if len(hq_pe) > 0:
            pe_pool = np.concatenate(hq_pe[-ROLLING_Q_DAYS:])
            tau_pe = 9.9 if q_pe > 1.0 else float(np.quantile(pe_pool, q_pe))
        else:
            tau_pe = 0.06

        if d_str in target_set:
            max_b_day = (valid_bar_max_by_day or {}).get(d_str, BARS_PER_DAY - 1)
            hi_1m, lo_1m, cl_1m = day_1m_map[d_str]
            max_valid_m = min(len(cl_1m) - 1, (max_b_day + 1) * BAR_MIN - 1, EOD_SQUAREOFF_MOD)

            next_free_m = 0
            d_tr = d_am = d_pm = d_stp = 0
            t_seq = 0
            base_day_dt = datetime.strptime(d_str, "%Y-%m-%d").replace(hour=9, minute=15, tzinfo=IST)

            for row_pos in d_idx:
                b = int(bars_arr[row_pos])
                if b > max_b_day:
                    continue
                mod = b * BAR_MIN + (BAR_MIN - 1)
                pm, pu = float(p_move[row_pos]), float(p_up[row_pos])
                pbo, pbd = float(p_bo[row_pos]), float(p_bd[row_pos])
                ece, epe = pbo - pbd, pbd - pbo

                ce_ok = (b >= sb_ce) and (b <= ENTRY_END_BAR) and (ece >= tau_ce) and (pbo >= MIN_PROB_CE)
                pe_ok = (b >= sb_pe) and (b <= ENTRY_END_BAR) and (epe >= tau_pe) and (pbd >= MIN_PROB_PE)
                raw_sig = "BUY CE" if ce_ok else ("BUY PE" if pe_ok else "NEUTRAL")
                tier = "TIER-1 SNIPER CE" if (ce_ok and ece >= tau_sniper) else ("TIER-2 CORE" if raw_sig != "NEUTRAL" else "")

                action = "—"
                if raw_sig != "NEUTRAL":
                    is_am = (mod < 165)
                    if mod < next_free_m:
                        action = "SKIP (OPEN/CD)"
                    elif d_tr >= MAX_TRADES_PER_DAY:
                        action = "SKIP (3/3 CAP)"
                    elif d_stp >= MAX_STOPS_PER_DAY:
                        action = "SKIP (2/2 SL)"
                    elif is_am and d_am >= MAX_MORNING_TRADES:
                        action = "SKIP (AM CAP)"
                    elif (not is_am) and d_pm >= MAX_AFTERNOON_TRADES:
                        action = "SKIP (PM CAP)"
                    elif (mod + delay_1m) >= max_valid_m:
                        action = "SKIP (EOD)"
                    else:
                        direction = 1 if ce_ok else -1
                        ent_m = mod + delay_1m
                        entry_px = float(cl_1m[ent_m])
                        stp_pct = float(feat_df.iloc[row_pos]["dyn_stop_pct"])
                        tgt_pct = float(feat_df.iloc[row_pos]["dyn_target_pct"])
                        max_exit_m = min(ent_m + EXIT_HORIZON_MIN, max_valid_m)

                        exit_m = max_exit_m
                        reason = "TIME_EXIT" if max_exit_m < EOD_SQUAREOFF_MOD else "EOD_EXIT"
                        gross_ret = 0.0
                        trail_on = False
                        init_stp_px = entry_px * (1.0 - stp_pct) if direction == 1 else entry_px * (1.0 + stp_pct)
                        tgt_px      = entry_px * (1.0 + tgt_pct) if direction == 1 else entry_px * (1.0 - tgt_pct)
                        cur_stp     = init_stp_px

                        if direction == 1:
                            peak_px = entry_px; hit = False
                            for mk in range(ent_m + 1, max_exit_m + 1):
                                hk, lk = float(hi_1m[mk]), float(lo_1m[mk])
                                hs, ht = (lk <= cur_stp), (hk >= tgt_px)
                                if hs:
                                    gross_ret = (cur_stp / entry_px) - 1.0
                                    reason = "TRAIL_STOP" if trail_on else "STOP"
                                    exit_m, hit = mk, True; break
                                elif ht:
                                    gross_ret, reason, exit_m, hit = tgt_pct, "TARGET", mk, True; break
                                if hk > peak_px:
                                    peak_px = hk
                                    if peak_px >= entry_px * (1.0 + TRAIL_ARM_RR * stp_pct):
                                        trail_on = True
                                        cur_stp = max(cur_stp, peak_px * (1.0 - TRAIL_DIST_RR * stp_pct))
                            if not hit:
                                gross_ret = (float(cl_1m[exit_m]) / entry_px) - 1.0
                        else:
                            trough_px = entry_px; hit = False
                            for mk in range(ent_m + 1, max_exit_m + 1):
                                hk, lk = float(hi_1m[mk]), float(lo_1m[mk])
                                hs, ht = (hk >= cur_stp), (lk <= tgt_px)
                                if hs:
                                    gross_ret = (entry_px - cur_stp) / entry_px
                                    reason = "TRAIL_STOP" if trail_on else "STOP"
                                    exit_m, hit = mk, True; break
                                elif ht:
                                    gross_ret, reason, exit_m, hit = tgt_pct, "TARGET", mk, True; break
                                if lk < trough_px:
                                    trough_px = lk
                                    if trough_px <= entry_px * (1.0 - TRAIL_ARM_RR * stp_pct):
                                        trail_on = True
                                        cur_stp = min(cur_stp, trough_px * (1.0 + TRAIL_DIST_RR * stp_pct))
                            if not hit:
                                gross_ret = (entry_px - float(cl_1m[exit_m])) / entry_px

                        exit_px = entry_px * (1.0 + gross_ret * direction)
                        spot_pts = (exit_px - entry_px) * direction
                        atm_strike = int(round(entry_px / 50.0) * 50)
                        opt_label = f"NIFTY {atm_strike} {'CE' if direction == 1 else 'PE'}"
                        opt_ent = ref_opt_prem
                        opt_ext = max(0.5, round(opt_ent + spot_pts * OPT_APPROX_DELTA, 2))
                        chg = calc_nse_option_charges(opt_ent, opt_ext, qty=qty, brokerage_per_order=brokerage_per_order)
                        opt_gross = round((opt_ext - opt_ent) * qty, 2)
                        opt_net   = round(opt_gross - chg["total"], 2)

                        t_seq += 1
                        ent_t_str = (base_day_dt + timedelta(minutes=ent_m)).strftime("%H:%M")
                        ext_t_str = (base_day_dt + timedelta(minutes=exit_m)).strftime("%H:%M")
                        trades.append({
                            "trade_id": f"{d_str}_{t_seq:02d}",
                            "date": d_str,
                            "entry_bar": b,
                            "exit_bar": min(max_b_day, exit_m // BAR_MIN),
                            "entry_time": ent_t_str,
                            "exit_time": ext_t_str,
                            "hold_min": int(exit_m - ent_m),
                            "direction": direction,
                            "signal": raw_sig,
                            "tier": tier,
                            "contract": opt_label,
                            "qty": qty,
                            "entry_spot": round(entry_px, 2),
                            "sl_spot": round(init_stp_px, 2),
                            "target_spot": round(tgt_px, 2),
                            "exit_spot": round(exit_px, 2),
                            "spot_pts": round(spot_pts, 1),
                            "spot_bps": round(gross_ret * 10000.0, 1),
                            "exit_reason": reason,
                            "opt_entry": opt_ent,
                            "opt_exit": opt_ext,
                            "gross_inr": opt_gross,
                            "charges_inr": chg["total"],
                            "net_inr": opt_net,
                            "p_move": round(pm, 3),
                            "p_up": round(pu, 3),
                            "p_bo": round(pbo, 3),
                            "p_bd": round(pbd, 3),
                            "edge": round(ece if direction == 1 else epe, 4),
                            "tau": round(tau_ce if direction == 1 else tau_pe, 4),
                        })
                        action = f"EXECUTED {raw_sig}"
                        d_tr += 1
                        if is_am: d_am += 1
                        else:     d_pm += 1
                        is_stop = (reason == "STOP")
                        if is_stop: d_stp += 1
                        next_free_m = exit_m + (STOP_COOLDOWN_MIN if is_stop else NORMAL_COOLDOWN_MIN)

                r = feat_df.iloc[row_pos]
                bar_close_t = (base_day_dt + timedelta(minutes=(b + 1) * BAR_MIN)).strftime("%H:%M")
                bar_rows.append({
                    "date": d_str, "bar": b, "time": bar_close_t,
                    "open": round(float(r["n50_open"]), 2),
                    "high": round(float(r["n50_high"]), 2),
                    "low":  round(float(r["n50_low"]), 2),
                    "close": round(float(r["n50_close"]), 2),
                    "bn_close": round(float(r["bn_close"]), 1),
                    "p_move": round(pm, 4), "p_up": round(pu, 4),
                    "p_bo": round(pbo, 4), "p_bd": round(pbd, 4),
                    "edge_ce": round(ece, 4), "edge_pe": round(epe, 4),
                    "tau_ce": round(tau_ce, 4), "tau_pe": round(tau_pe, 4),
                    "tau_sniper": round(tau_sniper, 4),
                    "signal": raw_sig, "tier": tier, "action": action,
                })

        b_d = bars_arr[d_idx]
        ec_d, ep_d = e_ce_all[d_idx], e_pe_all[d_idx]
        mc = (b_d >= sb_ce) & (b_d <= ENTRY_END_BAR) & (ec_d > 0.0)
        mp = (b_d >= sb_pe) & (b_d <= ENTRY_END_BAR) & (ep_d > 0.0)
        if mc.any(): hq_ce.append(ec_d[mc])
        if mp.any(): hq_pe.append(ep_d[mp])

    return pd.DataFrame(trades), pd.DataFrame(bar_rows)


def run_date_range_simulation(
    eng: "TerminalEngine",
    start_d: date,
    end_d: date,
    preset_key: str,
    lots: int = 1,
    brokerage_per_order: float = 20.0,
    use_demo_data: bool = False,
) -> dict:
    if start_d > end_d:
        raise ValueError("Start date cannot be after End date.")

    valid_bar_max: dict[str, int] = {}
    day_1m_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    data_source_label = ""

    if (not use_demo_data) and eng.fyers is not None:
        warm_start = start_d - timedelta(days=WARMUP_CAL_DAYS)
        raw_5m = {}
        for tag, sym in ALL_INDEX_SYMBOLS.items():
            df5 = _fetch_fyers_history_chunked(eng.fyers, sym, "5", warm_start, end_d)
            if df5.empty:
                raise RuntimeError(f"No 5-min data returned by Fyers for {sym} ({warm_start}→{end_d}).")
            df5["bar_idx"] = df5["mod"] // BAR_MIN
            raw_5m[tag] = df5.drop_duplicates(["trade_date", "bar_idx"])

        n50_df = raw_5m["n50"]
        all_avail = sorted(n50_df["trade_date"].unique().tolist())
        s_str, e_str = start_d.strftime("%Y-%m-%d"), end_d.strftime("%Y-%m-%d")

        cnts = n50_df.groupby("trade_date")["bar_idx"].count()
        warm_days = sorted([d for d in all_avail if d < s_str and cnts.get(d, 0) >= 70])[-26:]
        target_days = sorted([d for d in all_avail if s_str <= d <= e_str and cnts.get(d, 0) >= 2])
        if not target_days:
            raise RuntimeError(
                f"No market candles found between {s_str} and {e_str} "
                "(weekend, NSE holiday, or before 09:20 IST)."
            )
        eval_days = warm_days + target_days
        for td in target_days:
            valid_bar_max[td] = int(n50_df.loc[n50_df["trade_date"] == td, "bar_idx"].max())

        idx_grid = pd.MultiIndex.from_product([eval_days, range(BARS_PER_DAY)], names=["trade_date", "bar_idx"])
        panels = {}
        for tag, df in raw_5m.items():
            sub = df[df["trade_date"].isin(eval_days)].set_index(["trade_date", "bar_idx"])[["open", "high", "low", "close"]].reindex(idx_grid).ffill().bfill()
            nd = len(eval_days)
            panels[tag] = tuple(sub[c].to_numpy(dtype=np.float64).reshape(nd, BARS_PER_DAY) for c in ["open", "high", "low", "close"])

        df1_n50 = _fetch_fyers_history_chunked(eng.fyers, CORE_SYMBOLS["n50"], "1", start_d, end_d)
        for td in target_days:
            g1 = df1_n50[df1_n50["trade_date"] == td].set_index("mod")
            if len(g1) >= 10:
                g1 = g1.reindex(range(375)).ffill().bfill()
                day_1m_map[td] = (
                    g1["high"].to_numpy(dtype=np.float64),
                    g1["low"].to_numpy(dtype=np.float64),
                    g1["close"].to_numpy(dtype=np.float64),
                )
            else:
                ti = eval_days.index(td)
                day_1m_map[td] = (
                    np.repeat(panels["n50"][1][ti], 5),
                    np.repeat(panels["n50"][2][ti], 5),
                    np.repeat(panels["n50"][3][ti], 5),
                )
        data_source_label = "FYERS LIVE/HISTORICAL SPOT (7 INDICES + 1m EXITS)"
    else:
        bdays = pd.bdate_range(start=start_d, end=end_d)
        if len(bdays) == 0:
            bdays = pd.bdate_range(end=end_d, periods=1)
        target_days = [d.strftime("%Y-%m-%d") for d in bdays]
        warm_bdays = pd.bdate_range(end=bdays[0] - timedelta(days=1), periods=26)
        eval_days = [d.strftime("%Y-%m-%d") for d in warm_bdays] + target_days
        nd = len(eval_days)
        rng = np.random.default_rng(int(start_d.strftime("%Y%m%d")) % 100000)

        px0 = {"n50": 25820.0, "bn": 56400.0, "n500": 23150.0, "fin": 26350.0, "nxt": 67200.0, "mid": 57400.0, "sml": 18250.0}
        r1m = rng.normal(0.0, 0.00048, (nd, 375))
        for di in range(nd):
            sw_start = int(rng.integers(25, 220))
            sw_dir   = float(rng.choice([-1.0, 1.0]))
            r1m[di, sw_start : min(370, sw_start + 55)] += sw_dir * 0.00011
        n50_c1 = px0["n50"] * np.exp(np.cumsum(r1m.ravel())).reshape(nd, 375)
        n50_o1 = np.roll(n50_c1, 1); n50_o1[0, 0] = px0["n50"]
        n50_h1 = np.maximum(n50_o1, n50_c1) * (1.0 + np.abs(rng.normal(0, 0.00022, (nd, 375))))
        n50_l1 = np.minimum(n50_o1, n50_c1) * (1.0 - np.abs(rng.normal(0, 0.00022, (nd, 375))))

        panels = {}
        panels["n50"] = (
            n50_o1.reshape(nd, 75, 5)[:, :, 0],
            n50_h1.reshape(nd, 75, 5).max(axis=2),
            n50_l1.reshape(nd, 75, 5).min(axis=2),
            n50_c1.reshape(nd, 75, 5)[:, :, -1],
        )
        n50_r5 = np.log(panels["n50"][3] / np.maximum(panels["n50"][0], EPS))
        for tag, p in px0.items():
            if tag == "n50": continue
            beta = 1.18 if tag == "bn" else float(rng.uniform(0.92, 1.25))
            r5 = beta * n50_r5 + rng.normal(0, 0.00035, (nd, 75))
            c5 = p * np.exp(np.cumsum(r5.ravel())).reshape(nd, 75)
            o5 = np.roll(c5, 1); o5[0, 0] = p
            h5 = np.maximum(o5, c5) * (1.0 + np.abs(rng.normal(0, 0.00045, (nd, 75))))
            l5 = np.minimum(o5, c5) * (1.0 - np.abs(rng.normal(0, 0.00045, (nd, 75))))
            panels[tag] = (o5, h5, l5, c5)

        for td in target_days:
            ti = eval_days.index(td)
            day_1m_map[td] = (n50_h1[ti], n50_l1[ti], n50_c1[ti])
            valid_bar_max[td] = BARS_PER_DAY - 1
        data_source_label = "OFFLINE DEMO DATA (Login to Fyers for Real Market Data)"

    br_5m = {k: panels[k] for k in ["n500", "fin", "nxt", "mid", "sml"]}
    feat_df, fcols = build_v7_features_from_5m_panels(*panels["n50"], *panels["bn"], br_5m, eval_days)
    if len(eval_days) >= len(target_days) + 21:
        keep_days = eval_days[5:]
        feat_df = feat_df[feat_df["trade_date"].isin(keep_days)].reset_index(drop=True)

    if eng.models_loaded:
        preds = eng._predict_models(feat_df[fcols].to_numpy(dtype=np.float32))
        p_move, p_up, p_bo, p_bd = preds["p_move"], preds["p_up"], preds["p_bo"], preds["p_bd"]
        model_label = "FROZEN V7b TRACK 2 (LGBM + XGB · 175 ZERO-VIX FEATURES)"
    else:
        vol_z = np.clip(feat_df["n50_atr14_pct"].to_numpy(dtype=np.float64) * 550.0, -1.5, 2.5)
        mom_z = (
            0.55 * feat_df["n50_impulse_15m"].to_numpy(dtype=np.float64)
            + 0.35 * feat_df["breadth_ret15_mean_atr"].to_numpy(dtype=np.float64)
            + 0.20 * feat_df["n50_dist_twap_atr"].to_numpy(dtype=np.float64)
        )
        p_move = expit(-1.15 + 0.55 * vol_z + 0.12 * np.abs(mom_z))
        p_up   = expit(0.45 * mom_z)
        p_bo   = p_move * p_up
        p_bd   = p_move * (1.0 - p_up)
        model_label = "DEMO PROXY (Upload 4 V7b Model Files for Real Track 2 Predictions)"

    tr_0m, bars_df = _simulate_day_range_core(
        feat_df, p_move, p_up, p_bo, p_bd, day_1m_map, target_days,
        preset_key=preset_key, lots=lots, brokerage_per_order=brokerage_per_order,
        delay_1m=0, valid_bar_max_by_day=valid_bar_max,
    )
    tr_1m, _ = _simulate_day_range_core(
        feat_df, p_move, p_up, p_bo, p_bd, day_1m_map, target_days,
        preset_key=preset_key, lots=lots, brokerage_per_order=brokerage_per_order,
        delay_1m=1, valid_bar_max_by_day=valid_bar_max,
    )

    return {
        "start_date": start_d.strftime("%Y-%m-%d"),
        "end_date": end_d.strftime("%Y-%m-%d"),
        "target_days": target_days,
        "preset_key": preset_key,
        "lots": lots,
        "data_source": data_source_label,
        "model_source": model_label,
        "trades_0m": tr_0m,
        "trades_1m": tr_1m,
        "bars": bars_df,
    }


def build_pro_candlestick_figure(bars_day: pd.DataFrame, trades_day: pd.DataFrame, title_str: str) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.70, 0.30],
    )

    fig.add_trace(
        go.Candlestick(
            x=bars_day["time"],
            open=bars_day["open"], high=bars_day["high"],
            low=bars_day["low"], close=bars_day["close"],
            name="NIFTY 50 (5m)",
            increasing=dict(line=dict(color="#10B981", width=1.2), fillcolor="#059669"),
            decreasing=dict(line=dict(color="#F43F5E", width=1.2), fillcolor="#E11D48"),
        ),
        row=1, col=1,
    )

    if trades_day is not None and not trades_day.empty:
        ce_tr = trades_day[trades_day["direction"] == 1]
        pe_tr = trades_day[trades_day["direction"] == -1]

        if not ce_tr.empty:
            fig.add_trace(
                go.Scatter(
                    x=ce_tr["entry_time"], y=ce_tr["entry_spot"] * 0.9994,
                    mode="markers+text", name="BUY CALL (CE)",
                    text=["★ CE" if "SNIPER" in t else "CE" for t in ce_tr["tier"]],
                    textposition="bottom center",
                    textfont=dict(color="#34D399", size=11, family="JetBrains Mono, monospace"),
                    marker=dict(symbol="triangle-up", size=15, color="#10B981", line=dict(color="#ECFDF5", width=1.5)),
                    customdata=np.stack([ce_tr["contract"], ce_tr["tier"], ce_tr["sl_spot"], ce_tr["target_spot"], ce_tr["net_inr"], ce_tr["exit_reason"]], axis=-1),
                    hovertemplate="<b>BUY CALL (CE)</b><br>%{customdata[0]} (%{customdata[1]})<br>Time: %{x}<br>SL: %{customdata[2]} | Tgt: %{customdata[3]}<br>Result: %{customdata[5]} (₹%{customdata[4]:+,.0f})<extra></extra>",
                ),
                row=1, col=1,
            )

        if not pe_tr.empty:
            fig.add_trace(
                go.Scatter(
                    x=pe_tr["entry_time"], y=pe_tr["entry_spot"] * 1.0006,
                    mode="markers+text", name="BUY PUT (PE)",
                    text=["PE" for _ in range(len(pe_tr))],
                    textposition="top center",
                    textfont=dict(color="#FB7185", size=11, family="JetBrains Mono, monospace"),
                    marker=dict(symbol="triangle-down", size=15, color="#F43F5E", line=dict(color="#FFF1F2", width=1.5)),
                    customdata=np.stack([pe_tr["contract"], pe_tr["tier"], pe_tr["sl_spot"], pe_tr["target_spot"], pe_tr["net_inr"], pe_tr["exit_reason"]], axis=-1),
                    hovertemplate="<b>BUY PUT (PE)</b><br>%{customdata[0]} (%{customdata[1]})<br>Time: %{x}<br>SL: %{customdata[2]} | Tgt: %{customdata[3]}<br>Result: %{customdata[5]} (₹%{customdata[4]:+,.0f})<extra></extra>",
                ),
                row=1, col=1,
            )

        wins = trades_day[trades_day["net_inr"] > 0]
        loss = trades_day[trades_day["net_inr"] <= 0]
        if not wins.empty:
            fig.add_trace(
                go.Scatter(
                    x=wins["exit_time"], y=wins["exit_spot"], mode="markers", name="Profit Exit",
                    marker=dict(symbol="diamond", size=10, color="#38BDF8", line=dict(color="#F0F9FF", width=1.2)),
                    customdata=np.stack([wins["exit_reason"], wins["net_inr"], wins["hold_min"]], axis=-1),
                    hovertemplate="<b>WIN EXIT (%{customdata[0]})</b><br>Time: %{x} (%{customdata[2]}m)<br>Spot: %{y:.2f}<br>Net: ₹%{customdata[1]:+,.0f}<extra></extra>",
                ),
                row=1, col=1,
            )
        if not loss.empty:
            fig.add_trace(
                go.Scatter(
                    x=loss["exit_time"], y=loss["exit_spot"], mode="markers", name="Loss Exit",
                    marker=dict(symbol="x", size=10, color="#FB923C", line=dict(width=2)),
                    customdata=np.stack([loss["exit_reason"], loss["net_inr"], loss["hold_min"]], axis=-1),
                    hovertemplate="<b>EXIT (%{customdata[0]})</b><br>Time: %{x} (%{customdata[2]}m)<br>Spot: %{y:.2f}<br>Net: ₹%{customdata[1]:+,.0f}<extra></extra>",
                ),
                row=1, col=1,
            )

        for tr in trades_day.itertuples(index=False):
            col_ln = "rgba(16,185,129,0.55)" if tr.net_inr > 0 else "rgba(244,63,94,0.55)"
            fig.add_trace(
                go.Scatter(
                    x=[tr.entry_time, tr.exit_time], y=[tr.entry_spot, tr.exit_spot],
                    mode="lines", showlegend=False, hoverinfo="skip",
                    line=dict(color=col_ln, width=1.8, dash="dot"),
                ),
                row=1, col=1,
            )

    fig.add_trace(
        go.Scatter(
            x=bars_day["time"], y=bars_day["edge_ce"], name="CE Edge",
            line=dict(color="#10B981", width=2), fill="tozeroy", fillcolor="rgba(16,185,129,0.10)",
        ),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=bars_day["time"], y=bars_day["edge_pe"], name="PE Edge",
            line=dict(color="#F43F5E", width=2), fill="tozeroy", fillcolor="rgba(244,63,94,0.08)",
        ),
        row=2, col=1,
    )
    if not bars_day.empty:
        t_ce = float(bars_day["tau_ce"].iloc[0])
        t_pe = float(bars_day["tau_pe"].iloc[0])
        t_sn = float(bars_day["tau_sniper"].iloc[0])
        if t_ce < 5.0:
            fig.add_hline(y=t_ce, row=2, col=1, line_dash="dash", line_color="#10B981", annotation_text=f"tau_CE ({t_ce:.3f})", annotation_font_color="#34D399", annotation_font_size=10)
        if t_pe < 5.0:
            fig.add_hline(y=t_pe, row=2, col=1, line_dash="dash", line_color="#F43F5E", annotation_text=f"tau_PE ({t_pe:.3f})", annotation_font_color="#FB7185", annotation_font_size=10)
        fig.add_hline(y=t_sn, row=2, col=1, line_dash="dot", line_color="#FBBF24", annotation_text=f"SNIPER ({t_sn:.3f})", annotation_font_color="#FBBF24", annotation_font_size=10)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(11, 18, 32, 0.0)",
        plot_bgcolor="rgba(15, 23, 42, 0.65)",
        height=610,
        margin=dict(l=16, r=16, t=42, b=16),
        title=dict(text=title_str, font=dict(size=15, color="#F1F5F9")),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, font=dict(size=11)),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.08)", tickfont=dict(size=10, color="#94A3B8"))
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.08)", tickfont=dict(size=10, color="#94A3B8"))
    fig.update_yaxes(title_text="NIFTY 50 Spot", row=1, col=1, title_font=dict(size=11, color="#94A3B8"))
    fig.update_yaxes(title_text="Model Edge", row=2, col=1, title_font=dict(size=11, color="#94A3B8"))
    return fig


# ==============================================================================
# 4. LIVE THREAD-SAFE PAPER-TRADING ENGINE (DECOUPLED FROM STREAMLIT RERUNS)
# ==============================================================================
@dataclass
class PaperPosition:
    trade_id: str
    source: str
    ledger: str
    direction: int
    signal: str
    tier: str
    entry_time_ist: str
    max_exit_ep: float
    entry_n50: float
    stop_pct: float
    target_pct: float
    stop_px: float
    target_px: float
    peak_or_trough: float
    trail_armed: bool
    opt_symbol: str
    opt_expiry: str
    opt_strike: int
    opt_entry_ask: float
    qty: int
    last_n50: float = 0.0
    last_opt_bid: float = 0.0
    last_opt_ltp: float = 0.0
    last_opt_ask: float = 0.0


class TerminalEngine:
    def __init__(self):
        self.lock = threading.Lock()
        self.reset_session()

    def reset_session(self) -> None:
        self.mode: str = "LOGGED_OUT"
        self.running: bool = False
        self.stop_evt = threading.Event()
        self.worker_thread: threading.Thread | None = None

        self.client_id: str = ""
        self.user_name: str = ""
        self.login_date: str = ""
        self.fyers = None
        self.raw_token: str = ""
        self.ws = None
        self.ws_connected: bool = False
        self.last_status: str = "Waiting for daily Fyers login."
        self.events: list[str] = []

        self.preset_key: str = "rebal_1_2"
        self.brokerage_per_order: float = 20.0
        self.starting_capital: float = 100000.0
        self.auto_signals_enabled: bool = True
        self.models = None
        self.models_loaded: bool = False
        self.thresholds: dict | None = None

        self.today_str: str = datetime.now(IST).strftime("%Y-%m-%d")
        self.hist_panels: dict | None = None
        self.hist_dates: list[str] = []
        self.prev_day_closes: dict[str, float] = {}
        self.latest_ltp: dict[str, float] = {}
        self.today_bars: dict[str, dict[int, list[float]]] = {t: {} for t in ALL_INDEX_SYMBOLS}
        self.bar_logs: list[dict] = []
        self.last_scored_bar: int = -1

        self.open_positions: list[PaperPosition] = []
        self.pending_1m: list[dict] = []
        self.closed_0m: list[dict] = []
        self.closed_1m: list[dict] = []
        self.d_trades = self.d_am = self.d_pm = self.d_stops = 0
        self.next_free_ep: float = 0.0
        self.trade_seq: int = 0
        self.last_signal_card: dict | None = None

    def log_event(self, msg: str) -> None:
        ts = datetime.now(IST).strftime("%H:%M:%S")
        with self.lock:
            self.events.append(f"[{ts}] {msg}")
            if len(self.events) > 80:
                self.events = self.events[-80:]
            self.last_status = msg

    def try_load_models_from_disk(self) -> tuple[bool, str]:
        if not HAS_ML_LIBS:
            return False, "Install lightgbm & xgboost for live V7b model inference."
        paths = {k: os.path.join(MODELS_DIR, fn) for k, fn in MODEL_FILENAMES.items()}
        missing = [MODEL_FILENAMES[k] for k in paths if not os.path.exists(paths[k])]
        if missing:
            return False, f"Waiting for models in ./models/: {', '.join(missing)}"
        try:
            ml = lgb.Booster(model_file=paths["move_lgb"])
            mx = xgb.Booster(); mx.load_model(paths["move_xgb"])
            dl = lgb.Booster(model_file=paths["dir_lgb"])
            dx = xgb.Booster(); dx.load_model(paths["dir_xgb"])
            assert ml.num_feature() == EXPECTED_N_FEATURES and dl.num_feature() == EXPECTED_N_FEATURES
            with self.lock:
                self.models = {"ml": ml, "mx": mx, "dl": dl, "dx": dx}
                self.models_loaded = True
            return True, "All 4 frozen V7b Track 2 boosters active (175 zero-VIX features)."
        except Exception as ex:
            return False, f"Model load failed: {ex}"

    def _predict_models(self, X: np.ndarray) -> dict:
        m = self.models
        X32 = np.asarray(X, dtype=np.float32)
        dm  = xgb.DMatrix(X32)
        p_move = apply_bin_cal(0.5 * m["ml"].predict(X32) + 0.5 * m["mx"].predict(dm), MOVE_CAL_T, MOVE_CAL_B)
        p_up   = apply_bin_cal(0.5 * m["dl"].predict(X32) + 0.5 * m["dx"].predict(dm), DIR_CAL_T,  DIR_CAL_B)
        return {"p_move": p_move, "p_up": p_up, "p_bo": p_move * p_up, "p_bd": p_move * (1.0 - p_up)}

    def authenticate_fyers(self, client_id: str, secret_key: str, redirect_uri: str, auth_input: str) -> tuple[bool, str]:
        if not HAS_FYERS:
            return False, "fyers-apiv3 is not installed. Add fyers-apiv3>=3.3.0 to requirements.txt"
        auth_code = extract_auth_code(auth_input)
        if not (client_id and secret_key and redirect_uri and auth_code):
            return False, "Enter App ID, Secret Key, Redirect URI, and Auth Code / Redirect URL."
        try:
            sess = fyersModel.SessionModel(
                client_id=client_id.strip(), secret_key=secret_key.strip(),
                redirect_uri=redirect_uri.strip(), response_type="code",
                grant_type="authorization_code",
            )
            sess.set_token(auth_code)
            resp = sess.generate_token()
            if not isinstance(resp, dict) or resp.get("s") != "ok" or not resp.get("access_token"):
                return False, f"Token exchange failed: {resp}"
            token = resp["access_token"]
            fyers = fyersModel.FyersModel(
                client_id=client_id.strip(), token=token, is_async=False, log_path=LOGS_DIR
            )
            prof = fyers.get_profile()
            uname = prof.get("data", {}).get("name", "Trader") if isinstance(prof, dict) else "Trader"
            with self.lock:
                self.fyers = fyers
                self.raw_token = token
                self.client_id = client_id.strip()
                self.user_name = uname
                self.login_date = datetime.now(IST).strftime("%Y-%m-%d")
                self.today_str = self.login_date
                self.mode = "LIVE_PAPER"
            self.log_event(f"Authenticated as {uname} (valid until 06:30 AM IST tomorrow).")
            return True, f"Connected as {uname}!"
        except Exception as ex:
            return False, f"Authentication error: {ex}"

    def resolve_atm_option(self, spot_px: float, direction: int, strike_offset: int = 0) -> dict:
        opt_type = "CE" if direction == 1 else "PE"
        atm = int(round(spot_px / 50.0) * 50) + strike_offset * 50
        if self.mode == "REPLAY" or self.fyers is None:
            base_prem = max(15.0, 145.0 - abs(strike_offset) * 24.0)
            return {
                "symbol": f"NSE:NIFTY_DEMO_{atm}{opt_type}", "expiry": "DEMO_WEEKLY",
                "strike": atm, "bid": round(base_prem - 0.5, 2), "ask": round(base_prem, 2),
                "ltp": round(base_prem - 0.25, 2),
            }
        try:
            resp = self.fyers.optionchain(
                data={"symbol": CORE_SYMBOLS["n50"], "strikecount": max(4, abs(strike_offset) + 2), "timestamp": "", "greeks": "1"}
            )
            if isinstance(resp, dict) and resp.get("s") == "ok":
                data = resp.get("data", {})
                exps = data.get("expiryData", [])
                exp_lbl = exps[0].get("date", "WEEKLY") if exps else "WEEKLY"
                cands = [
                    r for r in data.get("optionsChain", [])
                    if r.get("option_type") == opt_type and int(r.get("strike_price", -1)) > 0
                ]
                if cands:
                    best = min(cands, key=lambda r: abs(int(r["strike_price"]) - atm))
                    ltp = float(best.get("ltp") or 0.0)
                    bid = float(best.get("bid") or ltp)
                    ask = float(best.get("ask") or ltp)
                    return {
                        "symbol": str(best["symbol"]), "expiry": str(exp_lbl),
                        "strike": int(best["strike_price"]),
                        "bid": round(bid if bid > 0 else ltp, 2),
                        "ask": round(ask if ask > 0 else ltp, 2),
                        "ltp": round(ltp, 2),
                    }
        except Exception as ex:
            self.log_event(f"Option chain fallback ({ex})")
        return {
            "symbol": f"NSE:NIFTY_EST_{atm}{opt_type}", "expiry": "ESTIMATED",
            "strike": atm, "bid": 144.25, "ask": 145.00, "ltp": 144.50,
        }

    def open_paper_trade(
        self, direction: int, source: str, tier: str, spot_px: float,
        stop_pct: float, target_pct: float, lots: int = 1, strike_offset: int = 0,
        now_dt: datetime | None = None, mod: int = 180,
    ) -> dict:
        now_dt = now_dt or datetime.now(IST)
        opt = self.resolve_atm_option(spot_px, direction, strike_offset=strike_offset)
        qty = max(1, int(lots)) * OPT_LOT_SIZE
        now_ep = now_dt.timestamp()
        eod_ep = now_dt.replace(hour=15, minute=28, second=0, microsecond=0).timestamp()
        max_exit_ep = min(now_ep + EXIT_HORIZON_MIN * 60.0, max(eod_ep, now_ep + 60.0))

        sig = "BUY CE" if direction == 1 else "BUY PE"
        stp_px = round(spot_px * (1.0 - stop_pct) if direction == 1 else spot_px * (1.0 + stop_pct), 2)
        tgt_px = round(spot_px * (1.0 + target_pct) if direction == 1 else spot_px * (1.0 - target_pct), 2)
        arm_px = round(spot_px * (1.0 + TRAIL_ARM_RR * stop_pct) if direction == 1 else spot_px * (1.0 - TRAIL_ARM_RR * stop_pct), 2)

        with self.lock:
            self.trade_seq += 1
            tid = f"{self.today_str}_{self.trade_seq:02d}"
            pos = PaperPosition(
                trade_id=tid, source=source, ledger="0m_instant",
                direction=direction, signal=sig, tier=tier,
                entry_time_ist=now_dt.strftime("%Y-%m-%d %H:%M:%S"),
                max_exit_ep=max_exit_ep, entry_n50=round(spot_px, 2),
                stop_pct=stop_pct, target_pct=target_pct,
                stop_px=stp_px, target_px=tgt_px, peak_or_trough=round(spot_px, 2),
                trail_armed=False, opt_symbol=opt["symbol"], opt_expiry=opt["expiry"],
                opt_strike=opt["strike"], opt_entry_ask=opt["ask"], qty=qty,
                last_n50=round(spot_px, 2), last_opt_bid=opt["bid"],
                last_opt_ltp=opt["ltp"], last_opt_ask=opt["ask"],
            )
            self.open_positions.append(pos)
            if source == "AUTO_V7B":
                self.pending_1m.append({
                    "fill_ep": now_ep + 60.0, "trade_id": tid, "direction": direction,
                    "signal": sig, "tier": tier, "stop_pct": stop_pct, "target_pct": target_pct,
                    "opt": opt, "qty": qty, "eod_ep": eod_ep,
                })
                self.d_trades += 1
                if mod < 165: self.d_am += 1
                else:         self.d_pm += 1

            card = {
                "trade_id": tid, "time_ist": now_dt.strftime("%H:%M:%S"),
                "source": source, "signal": sig, "tier": tier,
                "spot": round(spot_px, 2), "sl_spot": stp_px,
                "target_spot": tgt_px, "trail_arm_spot": arm_px,
                "opt_symbol": opt["symbol"], "opt_ask": opt["ask"], "qty": qty,
                "max_hold_ist": datetime.fromtimestamp(max_exit_ep, tz=IST).strftime("%H:%M"),
            }
            self.last_signal_card = card

        if self.ws and self.ws_connected and "DEMO" not in opt["symbol"] and "EST" not in opt["symbol"]:
            try: self.ws.subscribe(symbols=[opt["symbol"]], data_type="SymbolUpdate")
            except Exception: pass
        self.log_event(f"OPEN [{source}] {tid} {sig} ({tier}) | {opt['symbol']} Ask ₹{opt['ask']} × {qty}")
        return card

    def _close_position(self, p: PaperPosition, spot_px: float, reason: str, now_dt: datetime) -> dict:
        if "DEMO" in p.opt_symbol or "EST" in p.opt_symbol or (p.last_opt_bid <= 0 and p.last_opt_ltp <= 0):
            move = (spot_px - p.entry_n50) * p.direction
            exit_bid = max(0.05, round(p.opt_entry_ask + move * OPT_APPROX_DELTA, 2))
        else:
            exit_bid = p.last_opt_bid if p.last_opt_bid > 0 else p.last_opt_ltp

        chg = calc_nse_option_charges(p.opt_entry_ask, exit_bid, p.qty, self.brokerage_per_order)
        gross_inr = round((exit_bid - p.opt_entry_ask) * p.qty, 2)
        net_inr   = round(gross_inr - chg["total"], 2)
        spot_bps  = round(((spot_px - p.entry_n50) / p.entry_n50) * p.direction * 10000, 2)
        rec = {
            "trade_id": p.trade_id, "source": p.source, "ledger": p.ledger,
            "date": self.today_str, "signal": p.signal, "tier": p.tier,
            "entry_time": p.entry_time_ist[-8:], "exit_time": now_dt.strftime("%H:%M:%S"),
            "exit_reason": reason, "entry_n50": p.entry_n50, "exit_n50": round(spot_px, 2),
            "spot_bps": spot_bps, "opt_symbol": p.opt_symbol, "qty": p.qty,
            "entry_ask": p.opt_entry_ask, "exit_bid": exit_bid,
            "gross_inr": gross_inr, "charges_inr": chg["total"], "net_inr": net_inr,
        }
        subdir = os.path.join(LOGS_DIR, "replay" if self.mode == "REPLAY" else "live")
        _append_csv(os.path.join(subdir, f"trades_{p.ledger}.csv"), rec)
        return rec

    def step_exits(self, now_dt: datetime, spot_px: float, is_eod: bool = False) -> None:
        now_ep = now_dt.timestamp()
        closed_recs = []
        with self.lock:
            if is_eod:
                self.pending_1m = []
            else:
                keep_p = []
                for req in self.pending_1m:
                    if now_ep >= req["fill_ep"]:
                        d, sp, tp = req["direction"], req["stop_pct"], req["target_pct"]
                        opt = req["opt"]
                        cached = next((x for x in self.open_positions if x.opt_symbol == opt["symbol"] and x.last_opt_ask > 0), None)
                        ask = cached.last_opt_ask if cached else opt["ask"]
                        self.open_positions.append(PaperPosition(
                            trade_id=req["trade_id"], source="AUTO_V7B", ledger="1m_manual",
                            direction=d, signal=req["signal"], tier=req["tier"],
                            entry_time_ist=now_dt.strftime("%Y-%m-%d %H:%M:%S"),
                            max_exit_ep=min(now_ep + EXIT_HORIZON_MIN * 60.0, req["eod_ep"]),
                            entry_n50=round(spot_px, 2), stop_pct=sp, target_pct=tp,
                            stop_px=round(spot_px * (1.0 - sp) if d == 1 else spot_px * (1.0 + sp), 2),
                            target_px=round(spot_px * (1.0 + tp) if d == 1 else spot_px * (1.0 - tp), 2),
                            peak_or_trough=round(spot_px, 2), trail_armed=False,
                            opt_symbol=opt["symbol"], opt_expiry=opt["expiry"], opt_strike=opt["strike"],
                            opt_entry_ask=ask, qty=req["qty"], last_n50=round(spot_px, 2),
                            last_opt_bid=cached.last_opt_bid if cached else opt["bid"],
                            last_opt_ltp=cached.last_opt_ltp if cached else opt["ltp"],
                            last_opt_ask=ask,
                        ))
                    else:
                        keep_p.append(req)
                self.pending_1m = keep_p

            rem = []
            for p in self.open_positions:
                p.last_n50 = round(spot_px, 2)
                reason = None
                if p.direction == 1:
                    if spot_px <= p.stop_px:
                        reason = "TRAIL_STOP" if p.trail_armed else "STOP"
                    elif spot_px >= p.target_px:
                        reason = "TARGET"
                    elif spot_px > p.peak_or_trough:
                        p.peak_or_trough = round(spot_px, 2)
                        if spot_px >= p.entry_n50 * (1.0 + TRAIL_ARM_RR * p.stop_pct):
                            p.trail_armed = True
                            p.stop_px = max(p.stop_px, round(spot_px * (1.0 - TRAIL_DIST_RR * p.stop_pct), 2))
                else:
                    if spot_px >= p.stop_px:
                        reason = "TRAIL_STOP" if p.trail_armed else "STOP"
                    elif spot_px <= p.target_px:
                        reason = "TARGET"
                    elif spot_px < p.peak_or_trough:
                        p.peak_or_trough = round(spot_px, 2)
                        if spot_px <= p.entry_n50 * (1.0 - TRAIL_ARM_RR * p.stop_pct):
                            p.trail_armed = True
                            p.stop_px = min(p.stop_px, round(spot_px * (1.0 + TRAIL_DIST_RR * p.stop_pct), 2))
                if reason is None and (is_eod or now_ep >= p.max_exit_ep):
                    reason = "EOD_EXIT" if is_eod else "TIME_EXIT"

                if reason:
                    rec = self._close_position(p, spot_px, reason, now_dt)
                    if p.ledger == "0m_instant":
                        self.closed_0m.append(rec)
                        if p.source == "AUTO_V7B":
                            if reason == "STOP":
                                self.d_stops += 1
                                self.next_free_ep = now_ep + STOP_COOLDOWN_MIN * 60.0
                            else:
                                self.next_free_ep = now_ep + NORMAL_COOLDOWN_MIN * 60.0
                    else:
                        self.closed_1m.append(rec)
                    closed_recs.append(rec)
                else:
                    rem.append(p)
            self.open_positions = rem

        for r in closed_recs:
            self.log_event(f"EXIT [{r['ledger']}] {r['trade_id']} {r['exit_reason']} | Net ₹{r['net_inr']:+,.0f}")

    def square_off_all(self, reason: str = "MANUAL_EXIT") -> int:
        now_dt = datetime.now(IST)
        spot = self.latest_ltp.get("n50", 0.0)
        with self.lock:
            to_close = list(self.open_positions)
            self.open_positions = []
            self.pending_1m = []
            recs = [self._close_position(p, spot if spot > 0 else p.last_n50, reason, now_dt) for p in to_close]
            for r in recs:
                if r["ledger"] == "0m_instant": self.closed_0m.append(r)
                else:                            self.closed_1m.append(r)
        if recs:
            self.log_event(f"Manual square-off closed {len(recs)} position(s).")
        return len(recs)

    def _on_index_tick(self, tag: str, ltp: float, tick_dt: datetime) -> None:
        if ltp <= 0:
            return
        mod = (tick_dt.hour * 60 + tick_dt.minute) - 555
        if mod < 0 or mod >= 375:
            return
        b = mod // BAR_MIN
        with self.lock:
            self.latest_ltp[tag] = ltp
            slot = self.today_bars[tag].get(b)
            if slot is None:
                self.today_bars[tag][b] = [ltp, ltp, ltp, ltp]
            else:
                if ltp > slot[1]: slot[1] = ltp
                if ltp < slot[2]: slot[2] = ltp
                slot[3] = ltp

    def _build_today_padded(self, upto_bar: int) -> dict:
        out = {}
        with self.lock:
            for tag in ALL_INDEX_SYMBOLS:
                o = np.empty((1, BARS_PER_DAY), dtype=np.float64)
                h = np.empty((1, BARS_PER_DAY), dtype=np.float64)
                l = np.empty((1, BARS_PER_DAY), dtype=np.float64)
                c = np.empty((1, BARS_PER_DAY), dtype=np.float64)
                prev_c = self.prev_day_closes.get(tag, 1.0)
                for b in range(BARS_PER_DAY):
                    if b <= upto_bar and b in self.today_bars[tag]:
                        bo, bh, bl, bc = self.today_bars[tag][b]
                        o[0, b], h[0, b], l[0, b], c[0, b] = bo, bh, bl, bc
                        prev_c = bc
                    else:
                        o[0, b] = h[0, b] = l[0, b] = c[0, b] = prev_c
                out[tag] = (o, h, l, c)
        return out

    def _score_bar(self, bar_idx: int, now_dt: datetime) -> None:
        if not (self.models_loaded and self.thresholds and self.hist_panels):
            return
        today_2d = self._build_today_padded(bar_idx)
        comb = {
            tag: tuple(np.vstack([self.hist_panels[tag][i], today_2d[tag][i]]) for i in range(4))
            for tag in ALL_INDEX_SYMBOLS
        }
        br_5m = {k: comb[k] for k in ["n500", "fin", "nxt", "mid", "sml"]}
        feat_df, fcols = build_v7_features_from_5m_panels(*comb["n50"], *comb["bn"], br_5m, self.hist_dates + [self.today_str])
        row = feat_df.iloc[-BARS_PER_DAY + bar_idx]
        preds = self._predict_models(row[fcols].to_numpy(dtype=np.float32).reshape(1, -1))
        p_bo, p_bd = float(preds["p_bo"][0]), float(preds["p_bd"][0])
        edge_ce, edge_pe = p_bo - p_bd, p_bd - p_bo
        spot_px = float(row["n50_close"])
        stp_pct, tgt_pct = float(row["dyn_stop_pct"]), float(row["dyn_target_pct"])
        mod = int(row["minute_of_day"])

        pr = PRESETS[self.preset_key]
        ce_ok = (bar_idx >= pr["start_bar_ce"]) and (edge_ce >= self.thresholds["tau_ce"]) and (p_bo >= MIN_PROB_CE)
        pe_ok = (bar_idx >= pr["start_bar_pe"]) and (edge_pe >= self.thresholds["tau_pe"]) and (p_bd >= MIN_PROB_PE)
        raw_sig = "BUY CE" if ce_ok else ("BUY PE" if pe_ok else "NEUTRAL")
        tier = "TIER-1 SNIPER CE" if (ce_ok and edge_ce >= self.thresholds["tau_sniper_ce"]) else ("TIER-2 CORE" if raw_sig != "NEUTRAL" else "")
        action = "—"

        if self.auto_signals_enabled and raw_sig != "NEUTRAL" and bar_idx <= ENTRY_END_BAR:
            now_ep = now_dt.timestamp()
            with self.lock:
                has_open = any(p.ledger == "0m_instant" and p.source == "AUTO_V7B" for p in self.open_positions)
                can_go = (not has_open) and (now_ep >= self.next_free_ep) and (self.d_trades < MAX_TRADES_PER_DAY) and (self.d_stops < MAX_STOPS_PER_DAY) and ((self.d_am < MAX_MORNING_TRADES) if mod < 165 else (self.d_pm < MAX_AFTERNOON_TRADES))
            if can_go:
                self.open_paper_trade(1 if ce_ok else -1, "AUTO_V7B", tier, spot_px, stp_pct, tgt_pct, lots=1, now_dt=now_dt, mod=mod)
                action = f"EXECUTED {raw_sig}"
            else:
                action = "SKIPPED_PACING"

        bar_t = (datetime.strptime(self.today_str, "%Y-%m-%d").replace(hour=9, minute=15, tzinfo=IST) + timedelta(minutes=(bar_idx + 1) * 5)).strftime("%H:%M")
        bar_rec = {
            "date": self.today_str, "bar": bar_idx, "time": bar_t,
            "open": round(float(row["n50_open"]), 2), "high": round(float(row["n50_high"]), 2),
            "low": round(float(row["n50_low"]), 2), "close": round(spot_px, 2),
            "p_bo": round(p_bo, 4), "p_bd": round(p_bd, 4),
            "edge_ce": round(edge_ce, 4), "edge_pe": round(edge_pe, 4),
            "tau_ce": round(self.thresholds["tau_ce"], 4), "tau_pe": round(self.thresholds["tau_pe"], 4),
            "tau_sniper": round(self.thresholds["tau_sniper_ce"], 4),
            "signal": raw_sig, "tier": tier, "action": action,
        }
        subdir = os.path.join(LOGS_DIR, "replay" if self.mode == "REPLAY" else "live")
        _append_csv(os.path.join(subdir, "bars_scores_log.csv"), bar_rec)
        with self.lock:
            self.bar_logs.append(bar_rec)

    def _warmup_and_lock_thresholds(self) -> None:
        if self.fyers is None:
            return
        dt_to = datetime.now(IST).date()
        dt_from = dt_to - timedelta(days=WARMUP_CAL_DAYS)
        raw_dfs = {}
        self.log_event("Loading 26-day warmup across 7 NSE indices (7 REST calls)...")
        for tag, sym in ALL_INDEX_SYMBOLS.items():
            df = _fetch_fyers_history_chunked(self.fyers, sym, "5", dt_from, dt_to)
            if df.empty:
                raise RuntimeError(f"Empty history for {sym}")
            df["bar_idx"] = df["mod"] // BAR_MIN
            raw_dfs[tag] = df.drop_duplicates(["trade_date", "bar_idx"])

        n50_df = raw_dfs["n50"]
        cnts = n50_df[n50_df["trade_date"] < self.today_str].groupby("trade_date")["bar_idx"].count()
        valid_days = sorted(cnts[cnts >= 70].index.tolist())[-26:]
        if len(valid_days) < 15:
            raise RuntimeError(f"Need >=15 completed prior trading days for warmup, got {len(valid_days)}.")
        idx_grid = pd.MultiIndex.from_product([valid_days, range(BARS_PER_DAY)], names=["trade_date", "bar_idx"])
        panels = {}
        for tag, df in raw_dfs.items():
            sub = df[df["trade_date"].isin(valid_days)].set_index(["trade_date", "bar_idx"])[["open", "high", "low", "close"]].reindex(idx_grid).ffill().bfill()
            nd = len(valid_days)
            panels[tag] = tuple(sub[c].to_numpy(dtype=np.float64).reshape(nd, BARS_PER_DAY) for c in ["open", "high", "low", "close"])

        with self.lock:
            self.hist_panels = panels
            self.hist_dates  = valid_days
            self.prev_day_closes = {t: float(panels[t][3][-1, -1]) for t in ALL_INDEX_SYMBOLS}
            self.latest_ltp = dict(self.prev_day_closes)
            for tag, df in raw_dfs.items():
                tdf = df[df["trade_date"] == self.today_str]
                for row_t in tdf.itertuples(index=False):
                    b_t = int(row_t.bar_idx)
                    self.today_bars[tag][b_t] = [float(row_t.open), float(row_t.high), float(row_t.low), float(row_t.close)]
                    self.latest_ltp[tag] = float(row_t.close)

        if self.models_loaded:
            br_5m = {k: panels[k] for k in ["n500", "fin", "nxt", "mid", "sml"]}
            hdf, fcols = build_v7_features_from_5m_panels(*panels["n50"], *panels["bn"], br_5m, valid_days)
            clean_df = hdf.iloc[5 * BARS_PER_DAY:].reset_index(drop=True) if len(valid_days) >= 25 else hdf
            preds = self._predict_models(clean_df[fcols].to_numpy(dtype=np.float32))
            pr = PRESETS[self.preset_key]
            self.thresholds = compute_locked_thresholds(clean_df, preds["p_bo"], preds["p_bd"], pr["q_ce"], pr["q_pe"], pr["start_bar_ce"], pr["start_bar_pe"])
            self.log_event(f"Thresholds locked: tau_CE={self.thresholds['tau_ce']:.4f} | tau_PE={self.thresholds['tau_pe']:.4f}")
        else:
            self.log_event("Warmup done. Upload 4 V7b model files for Auto Signals, or trade manually.")

    def start_live_loop(self) -> None:
        if self.running or self.fyers is None:
            return
        self.stop_evt.clear()
        self.running = True
        self.worker_thread = threading.Thread(target=self._live_worker, daemon=True)
        self.worker_thread.start()

    def _live_worker(self) -> None:
        try:
            self._warmup_and_lock_thresholds()
            ws_token = f"{self.client_id}:{self.raw_token}"

            def on_msg(msg):
                if not isinstance(msg, dict): return
                mt, sym = msg.get("type", ""), msg.get("symbol", "")
                if mt == "if" and sym in SYMBOL_TO_TAG:
                    ltp = float(msg.get("ltp") or 0.0)
                    try: eft = int(msg.get("exch_feed_time") or 0)
                    except Exception: eft = 0
                    t_dt = datetime.fromtimestamp(eft, tz=IST) if eft >= 1_000_000_000 else datetime.now(IST)
                    self._on_index_tick(SYMBOL_TO_TAG[sym], ltp, t_dt)
                elif mt == "sf" and sym:
                    with self.lock:
                        for p in self.open_positions:
                            if p.opt_symbol == sym:
                                if float(msg.get("ltp") or 0) > 0: p.last_opt_ltp = float(msg["ltp"])
                                if float(msg.get("bid_price") or 0) > 0: p.last_opt_bid = float(msg["bid_price"])
                                if float(msg.get("ask_price") or 0) > 0: p.last_opt_ask = float(msg["ask_price"])

            def on_open():
                self.ws_connected = True
                syms = list(ALL_INDEX_SYMBOLS.values())
                self.ws.subscribe(symbols=syms, data_type="SymbolUpdate")
                self.ws.keep_running()
                self.log_event(f"Fyers WebSocket streaming {len(syms)} indices live (0 REST polling).")

            def on_close(msg):
                self.ws_connected = False
                self.log_event(f"WebSocket closed: {msg}")

            def on_error(msg):
                self.log_event(f"WebSocket error: {msg}")

            self.ws = data_ws.FyersDataSocket(
                access_token=ws_token, log_path=LOGS_DIR, litemode=False,
                write_to_file=False, reconnect=True,
                on_connect=on_open, on_close=on_close, on_error=on_error, on_message=on_msg,
            )
            threading.Thread(target=self.ws.connect, daemon=True).start()

            while not self.stop_evt.is_set():
                now = datetime.now(IST)
                mod_sec = (now.hour * 60 + now.minute) * 60 + now.second - 555 * 60
                if mod_sec >= 373 * 60:
                    self.step_exits(now, self.latest_ltp.get("n50", 0.0), is_eod=True)
                    self.log_event("15:28 IST — EOD square-off complete.")
                    break
                if mod_sec >= 0:
                    self.step_exits(now, self.latest_ltp.get("n50", 0.0), is_eod=False)
                    closed_bar = (mod_sec - 2) // 300 - 1
                    if 0 <= closed_bar <= ENTRY_END_BAR and closed_bar > self.last_scored_bar:
                        if self.last_scored_bar == -1 and closed_bar > 0:
                            self.last_scored_bar = closed_bar - 1
                        self._score_bar(closed_bar, now)
                        self.last_scored_bar = closed_bar
                time.sleep(1.0)
        except Exception as ex:
            self.log_event(f"Engine error: {ex}")
        finally:
            self.running = False
            self.ws_connected = False

    def start_demo_mode(self) -> None:
        with self.lock:
            self.mode = "REPLAY"
            self.user_name = "Demo Mode"
            self.today_str = datetime.now(IST).strftime("%Y-%m-%d")
            self.prev_day_closes = {"n50": 25820.0, "bn": 56400.0, "n500": 23150.0, "fin": 26350.0, "nxt": 67200.0, "mid": 57400.0, "sml": 18250.0}
            self.latest_ltp = dict(self.prev_day_closes)
            self.thresholds = {"warmup_days": 20, "window": "DEMO-20D", "tau_ce": 0.014, "tau_pe": 0.048, "tau_sniper_ce": 0.036}
            self.ws_connected = True
        self.log_event("Demo Mode ready — test Today / Date-Range Simulator or Live Replay!")

    def stop_engine(self) -> None:
        self.stop_evt.set()
        if self.ws:
            try: self.ws.close_connection()
            except Exception: pass
        self.ws_connected = False
        self.running = False


@st.cache_resource
def get_engine() -> TerminalEngine:
    eng = TerminalEngine()
    eng.try_load_models_from_disk()
    return eng


# ==============================================================================
# 5. PREMIUM DARK TRADING-TERMINAL CSS & UI COMPONENT HELPERS
# ==============================================================================
st.set_page_config(
    page_title="NIFTY 50 · V7b Fyers Paper Terminal",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRO_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

:root {
  --bg-main: #070B14;
  --bg-card: #0F172A;
  --bg-card-2: #111C33;
  --border: rgba(148, 163, 184, 0.14);
  --text: #F1F5F9;
  --muted: #94A3B8;
  --green: #10B981;
  --red: #F43F5E;
  --cyan: #38BDF8;
  --gold: #FBBF24;
}

.stApp {
  background: radial-gradient(circle at 12% 0%, #0F1B33 0%, #070B14 55%);
  color: var(--text);
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

section[data-testid="stSidebar"] {
  background: #0A101F;
  border-right: 1px solid var(--border);
}

.block-container {
  padding-top: 1.4rem !important;
  padding-bottom: 2rem !important;
}

.term-topbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
  padding: 16px 22px;
  border-radius: 14px;
  background: linear-gradient(135deg, rgba(15,23,42,0.96) 0%, rgba(17,28,51,0.92) 100%);
  border: 1px solid rgba(56, 189, 248, 0.22);
  box-shadow: 0 10px 30px rgba(0,0,0,0.35);
  margin-bottom: 18px;
}
.term-brand {
  font-size: 20px;
  font-weight: 800;
  letter-spacing: -0.02em;
  color: #F8FAFC;
}
.term-sub {
  font-size: 12px;
  color: #94A3B8;
  margin-top: 2px;
}
.badge-row {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
  align-items: center;
}
.pill {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  font-weight: 600;
  padding: 5px 11px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: rgba(30, 41, 59, 0.75);
  color: #CBD5E1;
}
.pill-live {
  background: rgba(16, 185, 129, 0.14);
  border-color: rgba(16, 185, 129, 0.45);
  color: #34D399;
}
.pill-demo {
  background: rgba(251, 191, 36, 0.14);
  border-color: rgba(251, 191, 36, 0.45);
  color: #FCD34D;
}
.pill-cyan {
  background: rgba(56, 189, 248, 0.12);
  border-color: rgba(56, 189, 248, 0.35);
  color: #7DD3FC;
}

.kpi-card {
  background: linear-gradient(180deg, rgba(15,23,42,0.95) 0%, rgba(11,18,32,0.95) 100%);
  border: 1px solid var(--border);
  border-top: 3px solid var(--accent, #38BDF8);
  border-radius: 12px;
  padding: 14px 16px;
  box-shadow: 0 6px 18px rgba(0,0,0,0.22);
  margin-bottom: 10px;
}
.kpi-label {
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #94A3B8;
  margin-bottom: 6px;
}
.kpi-val {
  font-family: 'JetBrains Mono', monospace;
  font-size: 22px;
  font-weight: 700;
  color: #F8FAFC;
  line-height: 1.15;
}
.kpi-sub {
  font-size: 12px;
  color: #94A3B8;
  margin-top: 5px;
  font-family: 'JetBrains Mono', monospace;
}

.trade-card {
  background: linear-gradient(135deg, rgba(15,23,42,0.95), rgba(15,23,42,0.78));
  border: 1px solid var(--border);
  border-left: 5px solid #10B981;
  border-radius: 12px;
  padding: 14px 16px;
  margin-bottom: 12px;
}
.trade-card.pe { border-left-color: #F43F5E; }
.trade-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 8px;
}
.trade-title {
  font-weight: 700;
  font-size: 14px;
  color: #F8FAFC;
}
.trade-pnl-pos {
  font-family: 'JetBrains Mono', monospace;
  font-size: 16px;
  font-weight: 700;
  color: #34D399;
}
.trade-pnl-neg {
  font-family: 'JetBrains Mono', monospace;
  font-size: 16px;
  font-weight: 700;
  color: #FB7185;
}
.trade-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 8px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 12px;
  color: #CBD5E1;
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px solid rgba(148,163,184,0.12);
}
.trade-kv span {
  display: block;
  font-size: 10px;
  color: #64748B;
  text-transform: uppercase;
}
.tag-ce { background: rgba(16,185,129,0.18); color: #34D399; padding: 2px 8px; border-radius: 6px; font-size: 11px; font-weight: 700; }
.tag-pe { background: rgba(244,63,94,0.18); color: #FB7185; padding: 2px 8px; border-radius: 6px; font-size: 11px; font-weight: 700; }
.tag-sniper { background: rgba(251,191,36,0.18); color: #FCD34D; padding: 2px 8px; border-radius: 6px; font-size: 11px; font-weight: 700; margin-left: 6px; }
.tag-core { background: rgba(56,189,248,0.16); color: #7DD3FC; padding: 2px 8px; border-radius: 6px; font-size: 11px; font-weight: 600; margin-left: 6px; }
.tag-exit { background: rgba(148,163,184,0.18); color: #E2E8F0; padding: 2px 8px; border-radius: 6px; font-size: 10px; font-weight: 600; margin-left: 6px; }

div[data-testid="stTabs"] button[data-baseweb="tab"] {
  font-weight: 600;
  font-size: 14px;
  padding: 10px 18px;
}
</style>
"""
st.markdown(PRO_CSS, unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, sub: str, accent: str = "#38BDF8") -> None:
    st.markdown(
        f"<div class='kpi-card' style='--accent:{accent};'>"
        f"<div class='kpi-label'>{label}</div>"
        f"<div class='kpi-val'>{value}</div>"
        f"<div class='kpi-sub'>{sub}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_trade_card(tr: dict) -> None:
    is_ce = (int(tr["direction"]) == 1)
    pnl_cls = "trade-pnl-pos" if tr["net_inr"] >= 0 else "trade-pnl-neg"
    sig_tag = "<span class='tag-ce'>▲ BUY CALL (CE)</span>" if is_ce else "<span class='tag-pe'>▼ BUY PUT (PE)</span>"
    tier_tag = "<span class='tag-sniper'>★ SNIPER CE</span>" if "SNIPER" in str(tr["tier"]) else "<span class='tag-core'>CORE</span>"
    exit_tag = f"<span class='tag-exit'>{tr['exit_reason']}</span>"
    st.markdown(
        f"<div class='trade-card {'ce' if is_ce else 'pe'}'>"
        f"  <div class='trade-head'>"
        f"    <div class='trade-title'>{sig_tag}{tier_tag}{exit_tag} &nbsp; <b>{tr['contract']}</b> · {tr['date']} ({tr['entry_time']} → {tr['exit_time']}, {tr['hold_min']}m)</div>"
        f"    <div class='{pnl_cls}'>₹{tr['net_inr']:+,.0f}</div>"
        f"  </div>"
        f"  <div class='trade-grid'>"
        f"    <div class='trade-kv'><span>Spot Entry → Exit</span>{tr['entry_spot']:,.1f} → {tr['exit_spot']:,.1f} ({tr['spot_pts']:+.1f} pts)</div>"
        f"    <div class='trade-kv'><span>ATR SL / Target</span>{tr['sl_spot']:,.1f} / {tr['target_spot']:,.1f}</div>"
        f"    <div class='trade-kv'><span>Model Signal</span>P(Move)={tr['p_move']:.2f} · P(Up)={tr['p_up']:.2f} · Edge={tr['edge']:.3f}</div>"
        f"    <div class='trade-kv'><span>Opt Est (Qty {tr['qty']})</span>₹{tr['opt_entry']:.1f}→₹{tr['opt_exit']:.1f} · Chg ₹{tr['charges_inr']:.0f}</div>"
        f"  </div>"
        f"</div>",
        unsafe_allow_html=True,
    )


ENG = get_engine()

_now_ist = datetime.now(IST)
_today = _now_ist.strftime("%Y-%m-%d")
_past_630 = (_now_ist.hour > 6) or (_now_ist.hour == 6 and _now_ist.minute >= 30)
if ENG.mode == "LIVE_PAPER" and ENG.login_date and ENG.login_date != _today and _past_630:
    ENG.stop_engine()
    ENG.reset_session()


# ==============================================================================
# 6. SCREEN 1 — MODERN DAILY FYERS LOGIN GATE
# ==============================================================================
def render_login_screen():
    st.markdown(
        "<div class='term-topbar'>"
        "  <div>"
        "    <div class='term-brand'>⚡ NIFTY 50 · V7b PRO PAPER TERMINAL</div>"
        "    <div class='term-sub'>Fyers API v3 Live Desk + Today / Date-Range Model Paper-Trade Simulator · Zero Real Orders</div>"
        "  </div>"
        "  <div class='badge-row'>"
        f"    <span class='pill pill-cyan'>IST {_now_ist.strftime('%d %b %Y · %H:%M')}</span>"
        f"    <span class='pill {'pill-live' if ENG.models_loaded else 'pill-demo'}'>{'4/4 V7b MODELS READY' if ENG.models_loaded else 'UPLOAD 4 MODELS OR DEMO'}</span>"
        "  </div>"
        "</div>",
        unsafe_allow_html=True,
    )

    c_login, c_cfg = st.columns([1.2, 1.0], gap="large")

    with c_login:
        st.markdown("### 🔐 Daily Fyers API v3 Login")
        st.caption("Fyers tokens reset every morning at **06:30 AM IST**. Credentials stay strictly in RAM — never saved to disk.")

        client_id = st.text_input("App / Client ID", placeholder="e.g. XXXXXXXXXX-100", key="in_cid")
        secret_key = st.text_input("Secret Key", type="password", placeholder="Paste your Fyers Secret Key", key="in_sec")
        redirect_uri = st.text_input(
            "Redirect URI (must match your Fyers App Dashboard)",
            value="https://trade.fyers.in/api-login/redirect-uri/index.html",
            key="in_red",
        )

        url_code = st.query_params.get("auth_code", "")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("1. Generate Login Link", use_container_width=True):
                if not HAS_FYERS:
                    st.error("`fyers-apiv3` not installed. Add `fyers-apiv3>=3.3.0` to `requirements.txt`.")
                elif not (client_id and secret_key and redirect_uri):
                    st.warning("Fill App ID, Secret Key, and Redirect URI first.")
                else:
                    try:
                        sess = fyersModel.SessionModel(
                            client_id=client_id.strip(), secret_key=secret_key.strip(),
                            redirect_uri=redirect_uri.strip(), response_type="code",
                            grant_type="authorization_code",
                        )
                        st.session_state["login_url"] = sess.generate_authcode()
                    except Exception as ex:
                        st.error(f"Could not generate login link: {ex}")

        if st.session_state.get("login_url"):
            st.link_button("↗ Open Fyers Login Page (New Tab)", st.session_state["login_url"], use_container_width=True)
            st.caption("Log in with PIN/TOTP in the new tab, then copy the full redirected URL containing `?auth_code=...` and paste it below.")

        auth_input = st.text_input(
            "Redirected URL or Auth Code",
            value=url_code if isinstance(url_code, str) else "",
            placeholder="Paste https://...?s=ok&code=200&aut
