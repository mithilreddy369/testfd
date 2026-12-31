"""
Paper Trading Simulation & Live Position Engine for V7b Rebalanced CE/PE Strategy.
Tracks entries, ATR stop/target, 1.2R trailing stop, 60-min time exit, session pacing,
and estimated ATM Nifty option INR P&L (65 qty lot, 0.50 delta, Rs.120 RT cost).
NO real broker orders are ever placed.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from v7b_engine import compute_atr_barriers


@dataclass
class PaperTrade:
    trade_date: str
    entry_time: str
    exit_time: str
    signal: str          # BREAKOUT_CE or BREAKDOWN_PE
    direction: int       # +1 CE, -1 PE
    entry_spot: float
    exit_spot: float
    stop_pct: float
    target_pct: float
    p_bo: float
    p_bd: float
    edge: float
    hold_min: int
    exit_reason: str     # OPEN, TARGET, STOP, TRAIL_STOP, TIME_EXIT, EOD_EXIT
    gross_ret_pct: float
    net_ret_pct: float
    est_opt_inr: float


def estimate_option_pnl_inr(
    entry_spot: float,
    gross_ret: float,
    lot_size: int = 65,
    lots: int = 1,
    approx_delta: float = 0.50,
    rt_cost_inr: float = 120.0,
) -> float:
    """Estimate ATM Nifty option P&L in INR from spot return."""
    spot_pts = entry_spot * gross_ret
    return float(spot_pts * approx_delta * lot_size * lots - rt_cost_inr * lots)


def simulate_paper_session(
    bars_5m: pd.DataFrame,
    preds: pd.DataFrame,
    v7_cfg: dict,
    tau_ce: float,
    tau_pe: float,
    ce_start_hhmm: Optional[str] = "09:20",
    pe_start_hhmm: Optional[str] = "09:50",
    last_entry_hhmm: str = "14:45",
    lots: int = 1,
    lot_size: int = 65,
    rt_cost_inr: float = 120.0,
    cost_bps: float = 1.5,
) -> Tuple[List[PaperTrade], Optional[PaperTrade], dict]:
    """
    Replay today's completed 5-min bars chronologically with V7b pacing & exit rules.
    Returns (closed_trades, open_trade_or_None, status_summary).
    """
    engine_cfg = v7_cfg["oof_locked_engine"]
    pacing = engine_cfg["pacing"]
    max_hold_min = int(engine_cfg.get("exit_h", 60))
    trail_arm_r = float(engine_cfg.get("trail_arm", 1.2))
    cost_frac = cost_bps / 10000.0

    df = pd.concat([bars_5m.reset_index(drop=True), preds.reset_index(drop=True)], axis=1)
    if df.empty:
        return [], None, {"am_trades": 0, "pm_trades": 0, "day_trades": 0, "stops_hit": 0}

    latest_date = df["trade_date"].iloc[-1]
    today = df[df["trade_date"] == latest_date].reset_index(drop=True)

    def hhmm_to_min(s: Optional[str]) -> int:
        if not s:
            return 99999
        h, m = map(int, s.split(":"))
        return h * 60 + m

    ce_start_m = hhmm_to_min(ce_start_hhmm)
    pe_start_m = hhmm_to_min(pe_start_hhmm)
    last_entry_m = hhmm_to_min(last_entry_hhmm)

    closed_trades: List[PaperTrade] = []
    open_pos: Optional[dict] = None

    am_trades = 0
    pm_trades = 0
    day_trades = 0
    stops_hit = 0

    for idx, row in today.iterrows():
        dt = pd.Timestamp(row["datetime_ist"])
        now_m = dt.hour * 60 + dt.minute
        spot_h = float(row["n50_high"])
        spot_l = float(row["n50_low"])
        spot_c = float(row["n50_close"])

        # 1. Manage open position first
        if open_pos is not None:
            d = open_pos["direction"]
            entry = open_pos["entry_spot"]
            stop_p = open_pos["stop_pct"]
            targ_p = open_pos["target_pct"]
            hold_min = int((dt - open_pos["entry_dt"]).total_seconds() // 60)

            fav_hi = (spot_h / entry - 1.0) if d == 1 else (1.0 - spot_l / entry)
            adv_lo = (spot_l / entry - 1.0) if d == 1 else (1.0 - spot_h / entry)
            open_pos["peak_fav"] = max(open_pos["peak_fav"], fav_hi)

            if open_pos["peak_fav"] >= trail_arm_r * stop_p:
                open_pos["trail_armed"] = True
                # Lock breakeven + trail by 0.8 * stop_pct behind peak
                open_pos["trail_level"] = max(
                    open_pos["trail_level"],
                    max(0.0002, open_pos["peak_fav"] - 0.8 * stop_p),
                )

            exit_reason = None
            gross_ret = None

            if adv_lo <= -stop_p:
                exit_reason = "STOP"
                gross_ret = -stop_p
                stops_hit += 1
            elif open_pos["trail_armed"] and adv_lo <= open_pos["trail_level"]:
                exit_reason = "TRAIL_STOP"
                gross_ret = open_pos["trail_level"]
            elif fav_hi >= targ_p:
                exit_reason = "TARGET"
                gross_ret = targ_p
            elif hold_min >= max_hold_min:
                exit_reason = "TIME_EXIT"
                gross_ret = (spot_c / entry - 1.0) * d
            elif now_m >= 15 * 60 + 20:
                exit_reason = "EOD_EXIT"
                gross_ret = (spot_c / entry - 1.0) * d

            if exit_reason is not None:
                net_ret = gross_ret - cost_frac
                exit_spot = entry * (1.0 + d * gross_ret)
                opt_inr = estimate_option_pnl_inr(
                    entry, gross_ret, lot_size=lot_size, lots=lots, rt_cost_inr=rt_cost_inr
                )
                closed_trades.append(
                    PaperTrade(
                        trade_date=latest_date,
                        entry_time=open_pos["entry_dt"].strftime("%H:%M"),
                        exit_time=dt.strftime("%H:%M"),
                        signal=open_pos["signal"],
                        direction=d,
                        entry_spot=round(entry, 2),
                        exit_spot=round(exit_spot, 2),
                        stop_pct=stop_p,
                        target_pct=targ_p,
                        p_bo=open_pos["p_bo"],
                        p_bd=open_pos["p_bd"],
                        edge=open_pos["edge"],
                        hold_min=hold_min,
                        exit_reason=exit_reason,
                        gross_ret_pct=gross_ret * 100.0,
                        net_ret_pct=net_ret * 100.0,
                        est_opt_inr=round(opt_inr, 2),
                    )
                )
                open_pos = None
                continue

        # 2. Check new entry if flat and within pacing limits
        if open_pos is None and now_m <= last_entry_m:
            if day_trades >= pacing["max_day"] or stops_hit >= pacing["max_stops"]:
                continue
            is_am = now_m < 12 * 60
            if is_am and am_trades >= pacing["max_am"]:
                continue
            if (not is_am) and pm_trades >= pacing["max_pm"]:
                continue

            edge_ce = float(row["edge_ce"])
            edge_pe = float(row["edge_pe"])
            ce_ok = (now_m >= ce_start_m) and (edge_ce > 0) and (edge_ce >= tau_ce)
            pe_ok = (now_m >= pe_start_m) and (edge_pe > 0) and (edge_pe >= tau_pe)

            chosen = None
            if ce_ok and (not pe_ok or edge_ce >= edge_pe):
                chosen = ("BREAKOUT_CE", 1, edge_ce)
            elif pe_ok:
                chosen = ("BREAKDOWN_PE", -1, edge_pe)

            if chosen is not None:
                sig, direction, edge_val = chosen
                stop_p, targ_p = compute_atr_barriers(float(row["n50_atr14_pct"]), v7_cfg)
                open_pos = {
                    "entry_dt": dt,
                    "signal": sig,
                    "direction": direction,
                    "entry_spot": spot_c,
                    "stop_pct": stop_p,
                    "target_pct": targ_p,
                    "p_bo": float(row["p_bo"]),
                    "p_bd": float(row["p_bd"]),
                    "edge": edge_val,
                    "peak_fav": 0.0,
                    "trail_armed": False,
                    "trail_level": -stop_p,
                }
                day_trades += 1
                if is_am:
                    am_trades += 1
                else:
                    pm_trades += 1

    # Convert still-open position into PaperTrade snapshot at latest bar close
    open_snapshot: Optional[PaperTrade] = None
    if open_pos is not None:
        last_row = today.iloc[-1]
        last_dt = pd.Timestamp(last_row["datetime_ist"])
        last_c = float(last_row["n50_close"])
        d = open_pos["direction"]
        entry = open_pos["entry_spot"]
        gross_ret = (last_c / entry - 1.0) * d
        net_ret = gross_ret - cost_frac
        hold_min = int((last_dt - open_pos["entry_dt"]).total_seconds() // 60)
        opt_inr = estimate_option_pnl_inr(
            entry, gross_ret, lot_size=lot_size, lots=lots, rt_cost_inr=rt_cost_inr
        )
        open_snapshot = PaperTrade(
            trade_date=latest_date,
            entry_time=open_pos["entry_dt"].strftime("%H:%M"),
            exit_time="LIVE",
            signal=open_pos["signal"],
            direction=d,
            entry_spot=round(entry, 2),
            exit_spot=round(last_c, 2),
            stop_pct=open_pos["stop_pct"],
            target_pct=open_pos["target_pct"],
            p_bo=open_pos["p_bo"],
            p_bd=open_pos["p_bd"],
            edge=open_pos["edge"],
            hold_min=hold_min,
            exit_reason="OPEN",
            gross_ret_pct=gross_ret * 100.0,
            net_ret_pct=net_ret * 100.0,
            est_opt_inr=round(opt_inr, 2),
        )

    status = {
        "trade_date": latest_date,
        "am_trades": am_trades,
        "pm_trades": pm_trades,
        "day_trades": day_trades,
        "stops_hit": stops_hit,
        "pacing_max_day": pacing["max_day"],
        "pacing_max_stops": pacing["max_stops"],
    }
    return closed_trades, open_snapshot, status


def trades_to_dataframe(trades: List[PaperTrade]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(
            columns=[
                "trade_date", "entry_time", "exit_time", "signal", "entry_spot",
                "exit_spot", "stop_pct", "target_pct", "hold_min", "exit_reason",
                "net_ret_pct", "est_opt_inr"
            ]
        )
    return pd.DataFrame([asdict(t) for t in trades])
