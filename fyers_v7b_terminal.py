"""
================================================================================
NIFTY 50 — FYERS API v3 STREAMLIT PAPER-TRADING TERMINAL (Single-File App)
================================================================================
Run:
    pip install "fyers-apiv3>=3.3.0" streamlit plotly pandas numpy scipy lightgbm xgboost
    streamlit run fyers_v7b_terminal.py

Features:
  1. Daily Fyers Login Gate directly in the browser (App ID, Secret Key, Redirect URI
     -> Generate Login Link -> Paste Redirect URL / auth_code OR auto-capture
     ?auth_code=... when redirect_uri is http://localhost:8501).
     Resets automatically every morning at 06:30 AM IST (zero .env editing needed!).
  2. Live Fyers Data WebSocket (SymbolUpdate) streaming all 7 NSE indices (<= 7 REST
     calls for morning warmup — well under Oct 2026 Standard 50 req/min limit).
  3. Dual Paper-Trading Modes inside one UI:
       - Auto V7b Track 2 Signal Engine (loads your 4 saved boosters from ./models/
         OR via in-app upload — 175 zero-VIX features, exact ATR barriers & pacing)
       - Manual Paper Order Ticket (practice ATM CE/PE entries anytime on live quotes)
  4. Offline Demo / Replay Mode (test the entire terminal after market hours!).
  5. Virtual Capital Ledger (default Rs 1,00,000) + parallel 0m-instant & +1m-manual
     fills + exact post-April 2026 NSE charges (65 lot, 0.15% sell STT, 0.03553% NSE,
     Rs 10/cr SEBI, 0.003% stamp, 18% GST). Zero real orders are ever sent to Fyers!
================================================================================
"""
from __future__ import annotations

import csv
import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.special import expit

# Optional ML imports (terminal still works for manual paper trading even without them)
try:
    import lightgbm as lgb
    import xgboost as xgb
    HAS_ML_LIBS = True
except Exception:
    lgb = None
    xgb = None
    HAS_ML_LIBS = False

# Optional Fyers SDK import (Replay/Demo still works without SDK installed)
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

# Exact 7 NSE indices matching V7b training order (Zero India VIX!)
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

# Frozen V7 Track 2 calibration (from Notebook 09 / 09b)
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
        "label": "Rebal 1.2/d — 0.7CE + 0.5PE (PE ≥ 09:50) ★ Recommended",
        "q_ce": 0.0795, "q_pe": 0.9595, "start_bar_ce": 0, "start_bar_pe": 6,
    },
    "rebal_1_5": {
        "label": "Rebal 1.5/d — 0.7CE + 0.75PE (PE ≥ 09:50)",
        "q_ce": 0.0795, "q_pe": 0.9249, "start_bar_ce": 0, "start_bar_pe": 6,
    },
    "sniper_ce_only": {
        "label": "Sniper CE Only — 0.20/d (09:20+ High Conviction)",
        "q_ce": 0.8843, "q_pe": 2.0, "start_bar_ce": 0, "start_bar_pe": 6,
    },
}
SNIPER_CE_Q = 0.8843

# Verified late-2026 NSE Nifty 50 contract & statutory charges
OPT_LOT_SIZE     = 65
OPT_APPROX_DELTA = 0.50
STT_SELL_RATE    = 0.0015       # 0.15% sell premium (from 1 Apr 2026)
EXCH_TXN_RATE    = 0.0003553    # 0.03553% turnover (NSE Nov 2026, incl. IPFT)
SEBI_FEE_RATE    = 10.0 / 1e7   # Rs 10 / crore turnover
STAMP_BUY_RATE   = 0.00003      # 0.003% buy value only
GST_RATE         = 0.18         # 18% on brokerage + exchange txn + SEBI fee

# ATR-scaled Triple Barrier & Pacing (Locked V7b)
ATR_STOP_MULT = 1.50
STOP_MIN_PCT  = 0.0018
STOP_MAX_PCT  = 0.0030
RR_RATIO      = 2.00
EXIT_HORIZON_MIN = 60
TRAIL_ARM_RR     = 1.20
TRAIL_DIST_RR    = 1.00
MIN_PROB_CE = 0.08
MIN_PROB_PE = 0.08
MAX_TRADES_PER_DAY   = 3
MAX_MORNING_TRADES   = 2
MAX_AFTERNOON_TRADES = 2
MAX_STOPS_PER_DAY    = 2
NORMAL_COOLDOWN_MIN  = 5
STOP_COOLDOWN_MIN    = 20

REST_MIN_GAP_SEC = 0.40  # <= 2.5 req/sec (safe vs 5/sec, 50/min Standard limit)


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
        if k > 0:
            out[:, k:] = arr[:, :-k]
        return out

    def ema_2d(arr, span):
        a = 2.0 / (span + 1.0)
        out = np.empty_like(arr, dtype=np.float64)
        out[:, 0] = arr[:, 0]
        for t in range(1, B):
            out[:, t] = a * arr[:, t] + (1.0 - a) * out[:, t - 1]
        return out

    def rma_seeded_2d(arr, period, prev_day_seed=None):
        a = 1.0 / period
        out = np.empty_like(arr, dtype=np.float64)
        out[:, 0] = (a * arr[:, 0] + (1.0 - a) * prev_day_seed) if prev_day_seed is not None else arr[:, 0]
        for t in range(1, B):
            out[:, t] = a * arr[:, t] + (1.0 - a) * out[:, t - 1]
        return out

    def rmean_2d(arr, win):
        cs = np.cumsum(arr, axis=1)
        out = np.empty_like(arr, dtype=np.float64)
        out[:, :win - 1] = cs[:, :win - 1] / np.arange(1, win, dtype=np.float64)
        out[:, win - 1]  = cs[:, win - 1] / win
        out[:, win:]     = (cs[:, win:] - cs[:, :-win]) / win
        return out

    def rsum_2d(arr, win):
        cs = np.cumsum(arr, axis=1)
        out = np.empty_like(arr, dtype=np.float64)
        out[:, :win] = cs[:, :win]
        out[:, win:] = cs[:, win:] - cs[:, :-win]
        return out

    def rstd_2d(arr, win):
        m1 = rmean_2d(arr, win)
        m2 = rmean_2d(arr * arr, win)
        return np.sqrt(np.maximum(m2 - m1 * m1, 0.0))

    def rmax_2d(arr, win):
        out = np.empty_like(arr, dtype=np.float64)
        for t in range(B):
            out[:, t] = np.max(arr[:, max(0, t - win + 1) : t + 1], axis=1)
        return out

    def rmin_2d(arr, win):
        out = np.empty_like(arr, dtype=np.float64)
        for t in range(B):
            out[:, t] = np.min(arr[:, max(0, t - win + 1) : t + 1], axis=1)
        return out

    def tr_2d(h, l, c):
        pc = shift_2d(c, 1); pc[:, 0] = c[:, 0]
        tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
        tr[:, 0] = h[:, 0] - l[:, 0]
        return tr

    def lret_2d(c, k):
        pc = shift_2d(c, k, fill=1.0)
        out = np.zeros_like(c)
        out[:, k:] = np.log(np.maximum(c[:, k:], EPS) / np.maximum(pc[:, k:], EPS))
        return out

    def rsi_2d(c, period):
        d = np.zeros_like(c); d[:, 1:] = c[:, 1:] - c[:, :-1]
        ag = rma_seeded_2d(np.where(d > 0, d, 0.0), period)
        al = rma_seeded_2d(np.where(d < 0, -d, 0.0), period)
        r = 100.0 - (100.0 / (1.0 + ag / (al + EPS)))
        r[:, 0] = 50.0
        return r

    def synth_tf(o, h, l, c, tf_bars):
        o_tf = shift_2d(o, tf_bars - 1, fill=0.0)
        o_tf[:, :tf_bars - 1] = o[:, [0]]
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
    out["n50_close"]      = n50_c.ravel().astype(np.float64)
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
# 3. THREAD-SAFE PAPER-TRADING ENGINE (DECOUPLED FROM STREAMLIT RERUNS)
# ==============================================================================
@dataclass
class PaperPosition:
    trade_id: str
    source: str            # "AUTO_V7B" or "MANUAL"
    ledger: str            # "0m_instant" or "1m_manual"
    direction: int         # +1 CE, -1 PE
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
    """Single thread-safe engine living in @st.cache_resource."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset_session()

    def reset_session(self) -> None:
        self.mode: str = "LOGGED_OUT"     # "LOGGED_OUT" | "LIVE_PAPER" | "REPLAY"
        self.running: bool = False
        self.stop_evt = threading.Event()
        self.worker_thread: threading.Thread | None = None

        # Fyers session (in-memory only — fresh login each market day!)
        self.client_id: str = ""
        self.user_name: str = ""
        self.login_date: str = ""
        self.fyers = None
        self.raw_token: str = ""
        self.ws = None
        self.ws_connected: bool = False
        self.last_status: str = "Waiting for daily Fyers login."
        self.events: list[str] = []

        # Strategy & models
        self.preset_key: str = "rebal_1_2"
        self.brokerage_per_order: float = 20.0
        self.starting_capital: float = 100000.0
        self.auto_signals_enabled: bool = True
        self.models = None
        self.models_loaded: bool = False
        self.thresholds: dict | None = None

        # Market data
        self.today_str: str = datetime.now(IST).strftime("%Y-%m-%d")
        self.hist_panels: dict | None = None
        self.hist_dates: list[str] = []
        self.prev_day_closes: dict[str, float] = {}
        self.latest_ltp: dict[str, float] = {}
        self.today_bars: dict[str, dict[int, list[float]]] = {t: {} for t in ALL_INDEX_SYMBOLS}
        self.bar_logs: list[dict] = []
        self.last_scored_bar: int = -1

        # Paper broker state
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
            return False, "Install lightgbm and xgboost to enable auto V7b signals (manual trading works without them)."
        paths = {k: os.path.join(MODELS_DIR, fn) for k, fn in MODEL_FILENAMES.items()}
        missing = [fn for fn, p in [(MODEL_FILENAMES[k], paths[k]) for k in paths] if not os.path.exists(p)]
        if missing:
            return False, f"Missing in ./models/: {', '.join(missing)}"
        try:
            ml = lgb.Booster(model_file=paths["move_lgb"])
            mx = xgb.Booster(); mx.load_model(paths["move_xgb"])
            dl = lgb.Booster(model_file=paths["dir_lgb"])
            dx = xgb.Booster(); dx.load_model(paths["dir_xgb"])
            assert ml.num_feature() == EXPECTED_N_FEATURES and dl.num_feature() == EXPECTED_N_FEATURES
            with self.lock:
                self.models = {"ml": ml, "mx": mx, "dl": dl, "dx": dx}
                self.models_loaded = True
            return True, "All 4 frozen V7b Track 2 boosters loaded (175 zero-VIX features)."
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
            return False, "fyers-apiv3 is not installed. Run: pip install fyers-apiv3"
        auth_code = extract_auth_code(auth_input)
        if not (client_id and secret_key and redirect_uri and auth_code):
            return False, "Please enter Client ID, Secret Key, Redirect URI, and Auth Code / Redirect URL."
        try:
            sess = fyersModel.SessionModel(
                client_id=client_id.strip(),
                secret_key=secret_key.strip(),
                redirect_uri=redirect_uri.strip(),
                response_type="code",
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
            self.log_event(f"Authenticated as {uname} (token expires 06:30 AM IST tomorrow).")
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
                "ltp": round(base_prem - 0.25, 2), "iv": 13.4, "delta": 0.50 if direction == 1 else -0.50,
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
                    g   = best.get("greeks") or {}
                    return {
                        "symbol": str(best["symbol"]), "expiry": str(exp_lbl),
                        "strike": int(best["strike_price"]),
                        "bid": round(bid if bid > 0 else ltp, 2),
                        "ask": round(ask if ask > 0 else ltp, 2),
                        "ltp": round(ltp, 2),
                        "iv": float(g.get("iv", 0.0) or 0.0),
                        "delta": float(g.get("delta", 0.50 if direction == 1 else -0.50) or 0.50),
                    }
        except Exception as ex:
            self.log_event(f"Option chain fallback ({ex})")
        return {
            "symbol": f"NSE:NIFTY_EST_{atm}{opt_type}", "expiry": "ESTIMATED",
            "strike": atm, "bid": 144.25, "ask": 145.00, "ltp": 144.50, "iv": 0.0,
            "delta": 0.50 if direction == 1 else -0.50,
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

        sig = "BREAKOUT_CE" if direction == 1 else "BREAKDOWN_PE"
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

        # Subscribe option symbol on live WebSocket if available
        if self.ws and self.ws_connected and "DEMO" not in opt["symbol"] and "EST" not in opt["symbol"]:
            try:
                self.ws.subscribe(symbols=[opt["symbol"]], data_type="SymbolUpdate")
            except Exception:
                pass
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
            # Pending +1m manual-lag fills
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

            # Check SL / Target / Trail / Time / EOD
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
            self.log_event(f"EXIT [{r['ledger']}] {r['trade_id']} {r['exit_reason']} | Net ₹{r['net_inr']:+,.0f} (chg ₹{r['charges_inr']})")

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
        raw_sig = "BREAKOUT_CE" if ce_ok else ("BREAKDOWN_PE" if pe_ok else "NEUTRAL")
        tier = "TIER-1 SNIPER CE" if (ce_ok and edge_ce >= self.thresholds["tau_sniper_ce"]) else ("TIER-2 CORE" if raw_sig != "NEUTRAL" else "")
        action = "NONE"

        if self.auto_signals_enabled and raw_sig != "NEUTRAL" and bar_idx <= ENTRY_END_BAR:
            now_ep = now_dt.timestamp()
            with self.lock:
                has_open = any(p.ledger == "0m_instant" and p.source == "AUTO_V7B" for p in self.open_positions)
                can_go = (not has_open) and (now_ep >= self.next_free_ep) and (self.d_trades < MAX_TRADES_PER_DAY) and (self.d_stops < MAX_STOPS_PER_DAY) and ((self.d_am < MAX_MORNING_TRADES) if mod < 165 else (self.d_pm < MAX_AFTERNOON_TRADES))
            if can_go:
                self.open_paper_trade(1 if ce_ok else -1, "AUTO_V7B", tier, spot_px, stp_pct, tgt_pct, lots=1, now_dt=now_dt, mod=mod)
                action = f"ALERT_{raw_sig}"
            else:
                action = "SKIPPED_PACING"

        bar_t = (datetime.strptime(self.today_str, "%Y-%m-%d").replace(hour=9, minute=15, tzinfo=IST) + timedelta(minutes=(bar_idx + 1) * 5)).strftime("%H:%M")
        bar_rec = {
            "date": self.today_str, "bar": bar_idx, "time": bar_t, "n50": round(spot_px, 1),
            "p_bo": round(p_bo, 4), "p_bd": round(p_bd, 4),
            "edge_ce": round(edge_ce, 4), "edge_pe": round(edge_pe, 4),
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
        self.log_event("Downloading 26-day warmup (7 REST calls total)...")
        for tag, sym in ALL_INDEX_SYMBOLS.items():
            time.sleep(REST_MIN_GAP_SEC)
            resp = self.fyers.history(data={
                "symbol": sym, "resolution": "5", "date_format": "1",
                "range_from": dt_from.strftime("%Y-%m-%d"), "range_to": dt_to.strftime("%Y-%m-%d"),
                "cont_flag": "1",
            })
            if not isinstance(resp, dict) or resp.get("s") != "ok":
                raise RuntimeError(f"History failed for {sym}: {resp}")
            df = pd.DataFrame(resp.get("candles", []), columns=["epoch", "open", "high", "low", "close", "volume"])
            dt_s = pd.to_datetime(df["epoch"], unit="s", utc=True).dt.tz_convert(IST)
            df["trade_date"] = dt_s.dt.strftime("%Y-%m-%d")
            df["bar_idx"] = ((dt_s.dt.hour * 60 + dt_s.dt.minute) - 555) // 5
            raw_dfs[tag] = df[(df["bar_idx"] >= 0) & (df["bar_idx"] < BARS_PER_DAY)].drop_duplicates(["trade_date", "bar_idx"])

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
            # Zero extra REST calls: seed today's already-completed bars if logging in after 09:15 IST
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
            self.log_event(f"Thresholds locked ({self.thresholds['window']}): tau_CE={self.thresholds['tau_ce']:.4f} | tau_PE={self.thresholds['tau_pe']:.4f}")
        else:
            self.log_event("Warmup done. Running in LIVE MANUAL PAPER mode (upload 4 V7b models to enable Auto Signals).")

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
                    # Guard against invalid epoch bug on reconnect/initial packets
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
                self.log_event(f"Fyers WebSocket connected ({len(syms)} indices live, 0 REST polling).")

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

    def start_replay_demo(self) -> None:
        if self.running:
            return
        with self.lock:
            self.mode = "REPLAY"
            self.user_name = "Offline Demo"
            self.today_str = datetime.now(IST).strftime("%Y-%m-%d")
            self.bar_logs, self.open_positions, self.pending_1m = [], [], []
            self.closed_0m, self.closed_1m = [], []
            self.d_trades = self.d_am = self.d_pm = self.d_stops = self.trade_seq = 0
            self.last_signal_card = None
            self.ws_connected = True
        self.stop_evt.clear()
        self.running = True
        self.worker_thread = threading.Thread(target=self._replay_worker, daemon=True)
        self.worker_thread.start()

    def _replay_worker(self) -> None:
        try:
            rng = np.random.default_rng(2026)
            px0 = {"n50": 25800.0, "bn": 56500.0, "n500": 23100.0, "fin": 26400.0, "nxt": 67000.0, "mid": 57200.0, "sml": 18200.0}
            with self.lock:
                self.prev_day_closes = dict(px0)
                self.latest_ltp = dict(px0)
                self.thresholds = {"warmup_days": 20, "window": "DEMO-20D", "tau_ce": 0.014, "tau_pe": 0.048, "tau_sniper_ce": 0.036}
            self.log_event("Started Offline Replay Demo (simulating 5-min market bars live).")
            base_dt = datetime.now(IST).replace(hour=9, minute=15, second=0, microsecond=0)
            for b in range(BARS_PER_DAY):
                if self.stop_evt.is_set():
                    break
                b_dt = base_dt + timedelta(minutes=(b + 1) * 5)
                step_r = float(rng.normal(0.00015, 0.0014))
                for tag in ALL_INDEX_SYMBOLS:
                    p = self.latest_ltp[tag] * np.exp(step_r * (1.0 if tag == "n50" else 1.15) + float(rng.normal(0, 0.0002)))
                    self._on_index_tick(tag, float(p), b_dt - timedelta(seconds=5))
                n50 = self.latest_ltp["n50"]
                self.step_exits(b_dt, n50, is_eod=(b == BARS_PER_DAY - 1))

                # Demo synthetic edge if user didn't upload models yet
                p_bo = float(np.clip(0.11 + rng.normal(0, 0.035), 0.04, 0.25))
                p_bd = float(np.clip(0.11 + rng.normal(0, 0.035), 0.04, 0.25))
                ece, epe = p_bo - p_bd, p_bd - p_bo
                ce_ok = (ece >= self.thresholds["tau_ce"]) and (p_bo >= 0.08) and (b <= ENTRY_END_BAR)
                pe_ok = (b >= 6) and (epe >= self.thresholds["tau_pe"]) and (p_bd >= 0.08) and (b <= ENTRY_END_BAR)
                sig = "BREAKOUT_CE" if ce_ok else ("BREAKDOWN_PE" if pe_ok else "NEUTRAL")
                tier = "TIER-1 SNIPER CE" if (ce_ok and ece >= self.thresholds["tau_sniper_ce"]) else ("TIER-2 CORE" if sig != "NEUTRAL" else "")
                act = "NONE"
                if self.auto_signals_enabled and sig != "NEUTRAL" and not any(x.ledger == "0m_instant" and x.source == "AUTO_V7B" for x in self.open_positions) and self.d_trades < MAX_TRADES_PER_DAY:
                    self.open_paper_trade(1 if ce_ok else -1, "AUTO_V7B", tier, n50, 0.0020, 0.0040, lots=1, now_dt=b_dt, mod=b * 5 + 4)
                    act = f"ALERT_{sig}"
                with self.lock:
                    self.bar_logs.append({
                        "bar": b, "time": b_dt.strftime("%H:%M"), "n50": round(n50, 1),
                        "p_bo": round(p_bo, 4), "p_bd": round(p_bd, 4),
                        "edge_ce": round(ece, 4), "edge_pe": round(epe, 4),
                        "signal": sig, "tier": tier, "action": act,
                    })
                time.sleep(0.35)
            self.log_event("Replay finished. Try manual trades or click Logout / Reset.")
        finally:
            self.running = False

    def stop_engine(self) -> None:
        self.stop_evt.set()
        if self.ws:
            try: self.ws.close_connection()
            except Exception: pass
        self.ws_connected = False
        self.running = False
        self.log_event("Scanner stopped.")


@st.cache_resource
def get_engine() -> TerminalEngine:
    eng = TerminalEngine()
    eng.try_load_models_from_disk()
    return eng


# ==============================================================================
# 4. STREAMLIT UI — DAILY LOGIN SCREEN & LIVE PAPER-TRADING TERMINAL
# ==============================================================================
st.set_page_config(page_title="NIFTY 50 — Fyers V7b Paper Terminal", layout="wide")

st.markdown("""
<style>
.sig-ce {background:#0d3b2a;border-left:6px solid #00e676;padding:12px 16px;border-radius:8px;color:#e8fff3;margin-bottom:10px;}
.sig-pe {background:#3c1218;border-left:6px solid #ff5252;padding:12px 16px;border-radius:8px;color:#ffecee;margin-bottom:10px;}
.pill   {display:inline-block;padding:3px 10px;border-radius:12px;font-size:12px;font-weight:600;background:#1e293b;color:#93c5fd;}
</style>
""", unsafe_allow_html=True)

ENG = get_engine()

# Auto-invalidate old-day live token (Fyers resets daily at 06:30 AM IST)
_now_ist = datetime.now(IST)
_today = _now_ist.strftime("%Y-%m-%d")
_past_630 = (_now_ist.hour > 6) or (_now_ist.hour == 6 and _now_ist.minute >= 30)
if ENG.mode == "LIVE_PAPER" and ENG.login_date and ENG.login_date != _today and _past_630:
    ENG.stop_engine()
    ENG.reset_session()


# -------------------- VIEW A: DAILY FYERS LOGIN GATE --------------------
def render_login_screen():
    st.title("NIFTY 50 — Fyers Paper-Trading Terminal")
    st.caption(
        "Signal scanner & paper ledger only — zero real orders are placed on Fyers. "
        "Fyers API v3 tokens expire daily at 06:30 AM IST, so log in fresh each market morning."
    )

    col_left, col_right = st.columns([1.25, 1.0], gap="large")

    with col_left:
        st.subheader("Daily Fyers API v3 Login")
        client_id = st.text_input("App / Client ID", placeholder="e.g. XXXXXXXXXX-100", key="in_cid")
        secret_key = st.text_input("Secret Key", type="password", placeholder="Paste your Fyers App Secret", key="in_sec")
        redirect_uri = st.text_input(
            "Redirect URI (must match Fyers App Dashboard)",
            value="http://localhost:8501",
            key="in_red",
        )

        # Auto-detect ?auth_code=... if user set redirect_uri to http://localhost:8501
        url_code = st.query_params.get("auth_code", "")

        b1, b2 = st.columns(2)
        with b1:
            if st.button("1. Generate Fyers Login Link", use_container_width=True, type="secondary"):
                if not HAS_FYERS:
                    st.error("`fyers-apiv3` not installed. Run: `pip install fyers-apiv3`")
                elif not (client_id and secret_key and redirect_uri):
                    st.warning("Fill Client ID, Secret Key, and Redirect URI first.")
                else:
                    try:
                        sess = fyersModel.SessionModel(
                            client_id=client_id.strip(), secret_key=secret_key.strip(),
                            redirect_uri=redirect_uri.strip(), response_type="code",
                            grant_type="authorization_code",
                        )
                        st.session_state["login_url"] = sess.generate_authcode()
                    except Exception as ex:
                        st.error(f"Could not generate URL: {ex}")

        if st.session_state.get("login_url"):
            st.link_button("Open Fyers Login Page →", st.session_state["login_url"], use_container_width=True)
            st.caption("Opens Fyers PIN/TOTP login in a new tab. Copy the redirected URL containing `?auth_code=...` and paste it below (keeps your Client ID & Secret filled in this tab).")

        auth_input = st.text_input(
            "Auth Code or Full Redirected URL",
            value=url_code if isinstance(url_code, str) else "",
            placeholder="Paste redirected URL containing ?auth_code=... (auto-filled on localhost redirect)",
            key="in_auth",
        )

        with b2:
            connect_clicked = st.button("2. Verify & Open Terminal", use_container_width=True, type="primary")
        if connect_clicked:
            ok, msg = ENG.authenticate_fyers(client_id, secret_key, redirect_uri, auth_input)
            if ok:
                st.query_params.clear()
                ENG.start_live_loop()
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

    with col_right:
        st.subheader("Terminal Setup & Offline Test")
        preset_key = st.selectbox(
            "V7b Strategy Preset",
            list(PRESETS.keys()),
            format_func=lambda k: PRESETS[k]["label"],
            index=0,
        )
        ENG.preset_key = preset_key

        cap = st.number_input("Virtual Paper Capital (₹)", min_value=25000, max_value=5000000, value=100000, step=25000)
        ENG.starting_capital = float(cap)

        brok_opt = st.selectbox(
            "Brokerage Plan (Late-2026 Fyers Rates)",
            [("Standard — ₹20/order", 20.0), ("Prime App/Web — ₹15/order", 15.0), ("Prime API — ₹10/order", 10.0)],
            format_func=lambda x: x[0],
        )
        ENG.brokerage_per_order = brok_opt[1]

        st.markdown("**Optional: Upload 4 Frozen V7b Track 2 Models** *(auto-loaded if already in `./models/`)*")
        if ENG.models_loaded:
            st.success("4/4 V7b Track 2 models loaded — Auto Signals READY.")
        else:
            ups = st.file_uploader(
                "Drop v7_t2_move_lgbm.txt, v7_t2_move_xgb.json, v7_t2_dir_lgbm.txt, v7_t2_dir_xgb.json",
                accept_multiple_files=True,
                type=["txt", "json"],
            )
            if ups:
                for uf in ups:
                    if uf.name in MODEL_FILENAMES.values():
                        with open(os.path.join(MODELS_DIR, uf.name), "wb") as f:
                            f.write(uf.getbuffer())
                ok, mmsg = ENG.try_load_models_from_disk()
                if ok: st.success(mmsg)
                else:  st.info(mmsg)

        st.divider()
        st.caption("Market closed or want to test the UI right now?")
        if st.button("▶ Launch Offline Demo / Replay Mode", use_container_width=True):
            ENG.start_replay_demo()
            st.rerun()


# -------------------- VIEW B: LIVE PAPER-TRADING TERMINAL --------------------
@st.fragment(run_every=2)
def render_live_fragment():
    with ENG.lock:
        ltp = dict(ENG.latest_ltp)
        th  = dict(ENG.thresholds) if ENG.thresholds else {}
        card = dict(ENG.last_signal_card) if ENG.last_signal_card else None
        open_pos = [asdict(p) for p in ENG.open_positions]
        c0 = list(ENG.closed_0m)
        c1 = list(ENG.closed_1m)
        bars = list(ENG.bar_logs)
        evts = list(ENG.events[-18:])
        ws_ok = ENG.ws_connected
        running = ENG.running
        status = ENG.last_status
        d_tr, d_am, d_pm, d_st = ENG.d_trades, ENG.d_am, ENG.d_pm, ENG.d_stops

    realized_0m = sum(r["net_inr"] for r in c0)
    unreal = 0.0
    for p in open_pos:
        if p["ledger"] == "0m_instant":
            mark = p["last_opt_bid"] if p["last_opt_bid"] > 0 else (p["last_opt_ltp"] if p["last_opt_ltp"] > 0 else p["opt_entry_ask"])
            unreal += (mark - p["opt_entry_ask"]) * p["qty"]
    equity = ENG.starting_capital + realized_0m + unreal
    wr0 = (sum(1 for r in c0 if r["net_inr"] > 0) / len(c0) * 100) if c0 else 0.0

    # Top KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Virtual Equity (₹)", f"₹{equity:,.0f}", f"Day Net: ₹{realized_0m + unreal:+,.0f}")
    k2.metric("NIFTY 50 Spot", f"{ltp.get('n50', 0):,.2f}", f"BN: {ltp.get('bn', 0):,.1f}")
    k3.metric("Feed Status", "LIVE WS" if ws_ok else ("STOPPED" if not running else "CONNECTING"), ENG.mode)
    k4.metric("Auto Pacing", f"{d_tr} / {MAX_TRADES_PER_DAY} Trades", f"AM {d_am}/2 · PM {d_pm}/2 · SL {d_st}/2")
    k5.metric("Closed (0m) / Win Rate", f"{len(c0)} trades", f"{wr0:.1f}% WR · Realized ₹{realized_0m:+,.0f}")

    if card:
        cls = "sig-ce" if "CE" in card["signal"] else "sig-pe"
        st.markdown(
            f"<div class='{cls}'><b>LATEST ALERT ({card['time_ist']} IST) — [{card['source']}] {card['signal']} · {card['tier']}</b><br>"
            f"Spot: <b>{card['spot']}</b> | SL: <b>{card['sl_spot']}</b> | Target: <b>{card['target_spot']}</b> | Trail Arm: <b>{card['trail_arm_spot']}</b><br>"
            f"Contract: <b>{card['opt_symbol']}</b> ({card['qty']} qty) | Entry Ask: <b>₹{card['opt_ask']}</b> | Max Hold: <b>{card['max_hold_ist']} IST</b></div>",
            unsafe_allow_html=True,
        )

    tab_pos, tab_chart, tab_journal, tab_feed = st.tabs([
        f"Open Positions ({len(open_pos)})", "Live V7b Edge Chart",
        f"Trade Journal ({len(c0)} / {len(c1)})", "System Log & 7-Index Feed"
    ])

    with tab_pos:
        if open_pos:
            dfp = pd.DataFrame(open_pos)
            dfp["mark_px"] = np.where(dfp["last_opt_bid"] > 0, dfp["last_opt_bid"], np.where(dfp["last_opt_ltp"] > 0, dfp["last_opt_ltp"], dfp["opt_entry_ask"]))
            dfp["unreal_inr"] = ((dfp["mark_px"] - dfp["opt_entry_ask"]) * dfp["qty"]).round(0)
            show = ["trade_id", "source", "ledger", "signal", "tier", "opt_symbol", "qty", "opt_entry_ask", "mark_px", "unreal_inr", "entry_n50", "last_n50", "stop_px", "target_px", "trail_armed"]
            st.dataframe(dfp[show], use_container_width=True, hide_index=True)
        else:
            st.info("No open paper positions. Waiting for a V7b signal — or place a practice trade in the sidebar Order Ticket.")

    with tab_chart:
        if bars:
            bdf = pd.DataFrame(bars)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=bdf["time"], y=bdf["edge_ce"], name="CE Edge (p_bo - p_bd)", line=dict(color="#00c853", width=2)))
            fig.add_trace(go.Scatter(x=bdf["time"], y=bdf["edge_pe"], name="PE Edge (p_bd - p_bo)", line=dict(color="#ff5252", width=2)))
            if th:
                fig.add_hline(y=th.get("tau_ce", 0), line_dash="dash", line_color="#00c853", annotation_text="tau_CE")
                fig.add_hline(y=th.get("tau_pe", 0), line_dash="dash", line_color="#ff5252", annotation_text="tau_PE")
                fig.add_hline(y=th.get("tau_sniper_ce", 0), line_dash="dot", line_color="#ffd600", annotation_text="SNIPER CE")
            fig.update_layout(height=340, margin=dict(l=20, r=20, t=35, b=20), title="Live 5-Min Directional Edge vs. Locked 20-Day Thresholds", legend=dict(orientation="h"))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("First 5-min bar closes at 09:20 IST.")

    with tab_journal:
        sub1, sub2 = st.tabs(["0m Instant Ledger", "+1m Manual-Lag Ledger"])
        with sub1:
            if c0:
                df0 = pd.DataFrame(c0).iloc[::-1]
                st.dataframe(df0, use_container_width=True, hide_index=True)
                st.download_button("Download 0m Journal CSV", df0.to_csv(index=False), "v7b_trades_0m.csv", "text/csv")
            else:
                st.caption("No closed 0m trades yet.")
        with sub2:
            if c1:
                df1 = pd.DataFrame(c1).iloc[::-1]
                st.dataframe(df1, use_container_width=True, hide_index=True)
                st.download_button("Download +1m Journal CSV", df1.to_csv(index=False), "v7b_trades_1m.csv", "text/csv")
            else:
                st.caption("No closed +1m manual-lag trades yet.")

    with tab_feed:
        if ltp:
            idx_rows = [{"Tag": t, "Symbol": ALL_INDEX_SYMBOLS[t], "LTP": round(ltp.get(t, 0.0), 2)} for t in ALL_INDEX_SYMBOLS]
            st.dataframe(pd.DataFrame(idx_rows), use_container_width=True, hide_index=True)
        st.caption(f"Last status: {status}")
        st.code("\n".join(evts) if evts else "No events yet.", language="text")


def render_terminal_screen():
    with st.sidebar:
        st.markdown(f"### 👤 {ENG.user_name}")
        st.markdown(f"<span class='pill'>{ENG.mode} · {ENG.today_str}</span>", unsafe_allow_html=True)
        st.caption(f"Preset: **{PRESETS[ENG.preset_key]['label']}**")
        ENG.auto_signals_enabled = st.toggle("Auto V7b Paper Signals", value=ENG.auto_signals_enabled)

        if ENG.thresholds:
            st.caption(
                f"Locked **tau_CE**: `{ENG.thresholds['tau_ce']:.4f}` | "
                f"**tau_PE**: `{ENG.thresholds['tau_pe']:.4f}` | "
                f"**Sniper CE**: `{ENG.thresholds['tau_sniper_ce']:.4f}`"
            )

        st.divider()
        st.subheader("Quick Manual Paper Ticket")
        m_lots = st.number_input("Lots (×65 qty)", min_value=1, max_value=20, value=1)
        m_off  = st.selectbox("Strike Offset", [-2, -1, 0, 1, 2], index=2, format_func=lambda x: "ATM" if x == 0 else f"{x:+d} strikes")
        m_sl   = st.slider("Spot SL (%)", 0.10, 0.50, 0.20, 0.02) / 100.0
        m_tgt  = st.slider("Spot Target (%)", 0.20, 1.00, 0.40, 0.05) / 100.0

        spot_now = ENG.latest_ltp.get("n50", 25800.0)
        mc1, mc2 = st.columns(2)
        if mc1.button("BUY CE", use_container_width=True, type="primary"):
            ENG.open_paper_trade(1, "MANUAL", "MANUAL", spot_now, m_sl, m_tgt, lots=int(m_lots), strike_offset=int(m_off))
        if mc2.button("BUY PE", use_container_width=True):
            ENG.open_paper_trade(-1, "MANUAL", "MANUAL", spot_now, m_sl, m_tgt, lots=int(m_lots), strike_offset=int(m_off))
        if st.button("Square Off All Open", use_container_width=True):
            ENG.square_off_all("MANUAL_EXIT")

        st.divider()
        if st.button("Logout / End Day Session", use_container_width=True):
            ENG.square_off_all("SESSION_END")
            ENG.stop_engine()
            ENG.reset_session()
            ENG.try_load_models_from_disk()
            st.rerun()

    st.title("NIFTY 50 — Live Paper-Trading Terminal")
    render_live_fragment()


if ENG.mode == "LOGGED_OUT":
    render_login_screen()
else:
    render_terminal_screen()
