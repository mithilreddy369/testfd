"""
Fyers API v3 Authentication & 7-Index 1-Minute Candle Fetcher (No India VIX).
Supports both:
  1. Auto-capture of ?auth_code=... when Redirect URI is set to your Streamlit Cloud URL
  2. Manual paste of the full redirected URL or raw auth_code
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytz

IST = pytz.timezone("Asia/Kolkata")


def extract_auth_code(raw_input: str) -> Optional[str]:
    """Extract auth_code from a full redirected URL or return a raw code string."""
    if not raw_input:
        return None
    text = raw_input.strip()
    if "auth_code=" in text:
        parsed = urlparse(text)
        qs = parse_qs(parsed.query)
        codes = qs.get("auth_code")
        if codes:
            return codes[0].strip()
    # If user pasted just the JWT-like auth_code directly
    if len(text) > 20 and " " not in text and not text.startswith("http"):
        return text
    return None


def generate_login_url(app_id: str, secret_key: str, redirect_uri: str, state: str = "v7b_paper") -> str:
    """Create the Fyers API v3 OAuth login URL."""
    from fyers_apiv3 import fyersModel

    session = fyersModel.SessionModel(
        client_id=app_id.strip(),
        secret_key=secret_key.strip(),
        redirect_uri=redirect_uri.strip(),
        response_type="code",
        grant_type="authorization_code",
        state=state,
    )
    return session.generate_authcode()


def exchange_auth_code(app_id: str, secret_key: str, redirect_uri: str, auth_code: str) -> Tuple[str, dict]:
    """Exchange Fyers v3 auth_code for an intraday access_token."""
    from fyers_apiv3 import fyersModel

    session = fyersModel.SessionModel(
        client_id=app_id.strip(),
        secret_key=secret_key.strip(),
        redirect_uri=redirect_uri.strip(),
        response_type="code",
        grant_type="authorization_code",
    )
    session.set_token(auth_code.strip())
    resp = session.generate_token()
    if "access_token" not in resp:
        raise RuntimeError(f"Fyers token generation failed: {resp}")
    return resp["access_token"], resp


def build_fyers_model(app_id: str, access_token: str):
    """Instantiate authenticated FyersModel client (uses /tmp for Streamlit Cloud safety)."""
    from fyers_apiv3 import fyersModel

    log_dir = Path(tempfile.gettempdir()) / "fyers_v7b_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return fyersModel.FyersModel(
        client_id=app_id.strip(),
        is_async=False,
        token=access_token.strip(),
        log_path=str(log_dir),
    )


def verify_connection(fyers) -> dict:
    """Call get_profile() and return parsed profile dict."""
    resp = fyers.get_profile()
    if resp.get("s") != "ok":
        raise RuntimeError(f"Fyers profile verification failed: {resp}")
    return resp.get("data", {})


def fetch_1min_history(
    fyers,
    symbol: str,
    lookback_calendar_days: int = 35,
    end_dt: Optional[datetime] = None,
) -> pd.DataFrame:
    """
    Fetch 1-minute OHLC candles for a Fyers index symbol across up to ~35 calendar days
    (~22-25 trading days, enough for the V7b 20-day rolling quantile warmup).
    """
    now = end_dt or datetime.now(IST)
    start_dt = now - timedelta(days=lookback_calendar_days)

    payload = {
        "symbol": symbol,
        "resolution": "1",
        "date_format": "1",
        "range_from": start_dt.strftime("%Y-%m-%d"),
        "range_to": now.strftime("%Y-%m-%d"),
        "cont_flag": "1",
    }
    resp = fyers.history(data=payload)
    if resp.get("s") != "ok":
        raise RuntimeError(f"Fyers history error for {symbol}: {resp}")

    candles = resp.get("candles", [])
    if not candles:
        return pd.DataFrame(columns=["datetime_ist", "epoch", "open", "high", "low", "close"])

    df = pd.DataFrame(candles, columns=["epoch", "open", "high", "low", "close", "volume"])
    dt = pd.to_datetime(df["epoch"], unit="s", utc=True).dt.tz_convert(IST).dt.tz_localize(None)
    df.insert(0, "datetime_ist", dt)
    df = df.drop_duplicates(subset=["epoch"]).sort_values("epoch").reset_index(drop=True)
    # Keep standard NSE market session 09:15 to 15:29
    hhmm = df["datetime_ist"].dt.hour * 60 + df["datetime_ist"].dt.minute
    df = df[(hhmm >= 9 * 60 + 15) & (hhmm <= 15 * 60 + 29)].reset_index(drop=True)
    return df[["datetime_ist", "epoch", "open", "high", "low", "close"]]


def fetch_all_indices_1min(
    fyers,
    symbols_map: Dict[str, str],
    lookback_calendar_days: int = 35,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Fetch and align all 7 V7b indices (Nifty 50, Bank Nifty, plus 5 breadth indices)
    on a unified 1-minute timestamp grid. No India VIX is fetched.
    """
    warnings_list: List[str] = []
    frames: Dict[str, pd.DataFrame] = {}

    for key in ["n50", "bn"]:
        sym = symbols_map[key]
        df_i = fetch_1min_history(fyers, sym, lookback_calendar_days=lookback_calendar_days)
        if df_i.empty:
            raise RuntimeError(f"No candle data returned for core index {key} ({sym}).")
        frames[key] = df_i

    for key in ["n500", "fin", "nxt", "mid", "sml"]:
        sym = symbols_map.get(key)
        if not sym:
            warnings_list.append(f"Symbol missing for breadth index '{key}'; will fallback to n50.")
            continue
        try:
            df_i = fetch_1min_history(fyers, sym, lookback_calendar_days=lookback_calendar_days)
            if df_i.empty:
                warnings_list.append(f"Empty candles for {key} ({sym}); using fallback.")
            else:
                frames[key] = df_i
        except Exception as exc:
            warnings_list.append(f"Breadth fetch warning for {key} ({sym}): {exc}")

    base = frames["n50"].rename(
        columns={"open": "n50_open", "high": "n50_high", "low": "n50_low", "close": "n50_close"}
    )
    for key, df_i in frames.items():
        if key == "n50":
            continue
        renamed = df_i[["epoch", "open", "high", "low", "close"]].rename(
            columns={
                "open": f"{key}_open",
                "high": f"{key}_high",
                "low": f"{key}_low",
                "close": f"{key}_close",
            }
        )
        base = base.merge(renamed, on="epoch", how="left")

    # Forward-fill tiny single-minute gaps inside the same trading day
    base["trade_date"] = base["datetime_ist"].dt.strftime("%Y-%m-%d")
    base["minute_of_day"] = (base["datetime_ist"].dt.hour - 9) * 60 + (base["datetime_ist"].dt.minute - 15)

    for key in ["bn", "n500", "fin", "nxt", "mid", "sml"]:
        cols = [f"{key}_open", f"{key}_high", f"{key}_low", f"{key}_close"]
        if all(c in base.columns for c in cols):
            base[cols] = base.groupby("trade_date")[cols].ffill().bfill()
        else:
            # Safe structural fallback if a breadth symbol failed
            base[f"{key}_open"] = base["n50_open"]
            base[f"{key}_high"] = base["n50_high"]
            base[f"{key}_low"] = base["n50_low"]
            base[f"{key}_close"] = base["n50_close"]

    return base.sort_values("epoch").reset_index(drop=True), warnings_list
