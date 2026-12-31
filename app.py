"""
NIFTY 50 V7b Rebalanced Paper Trading Terminal (Streamlit Cloud + Fyers API v3)
- Manual-execution paper trading alerts ONLY (never places real orders)
- Uses frozen Track 2 Decoupled LGBM+XGB models (Move + Direction, No India VIX)
- 1-click Fyers v3 login using Fyers ID, App ID, App Secret, and Redirect Link
"""
from __future__ import annotations

import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytz
import streamlit as st

from feature_pipeline import build_v7b_features, has_exact_notebook_features
from fyers_client import (
    build_fyers_model,
    exchange_auth_code,
    extract_auth_code,
    fetch_all_indices_1min,
    generate_login_url,
    verify_connection,
)
from paper_broker import simulate_paper_session, trades_to_dataframe
from v7b_engine import (
    MODELS_DIR,
    REQUIRED_MODEL_FILES,
    Track2Ensemble,
    check_models_available,
    compute_atr_barriers,
    compute_rolling_thresholds,
    load_configs,
)

IST = pytz.timezone("Asia/Kolkata")
st.set_page_config(
    page_title="NIFTY 50 V7b Paper Trader",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_secret(key: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(key, default))
    except Exception:
        return default


def _init_session_state() -> None:
    defaults = {
        "fyers_id": _get_secret("FYERS_ID", ""),
        "fyers_app_id": _get_secret("FYERS_APP_ID", ""),
        "fyers_secret": _get_secret("FYERS_SECRET_KEY", ""),
        "fyers_redirect": _get_secret(
            "FYERS_REDIRECT_URI",
            "https://trade.fyers.in/api-login/redirect-uri/index.html",
        ),
        "access_token": "",
        "profile_name": "",
        "auth_url": "",
        "uploaded_models_dir": None,
        "last_df_1m": None,
        "last_fetch_time": None,
        "fetch_warnings": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _try_auto_capture_redirect_code() -> None:
    """If Streamlit Cloud URL is set as Fyers Redirect URI, capture ?auth_code=... automatically."""
    if st.session_state.access_token:
        return
    qp = st.query_params
    auth_code = qp.get("auth_code")
    if isinstance(auth_code, list):
        auth_code = auth_code[0] if auth_code else None
    if auth_code and st.session_state.fyers_app_id and st.session_state.fyers_secret:
        try:
            token, _ = exchange_auth_code(
                st.session_state.fyers_app_id,
                st.session_state.fyers_secret,
                st.session_state.fyers_redirect,
                str(auth_code),
            )
            fyers = build_fyers_model(st.session_state.fyers_app_id, token)
            profile = verify_connection(fyers)
            st.session_state.access_token = token
            st.session_state.profile_name = profile.get("name", st.session_state.fyers_id or "Connected")
            st.query_params.clear()
        except Exception as exc:
            st.sidebar.error(f"Auto-login failed: {exc}")


@st.cache_resource(show_spinner="Loading frozen V7b Track 2 models...")
def _load_ensemble(models_dir_str: str) -> Track2Ensemble:
    return Track2Ensemble(Path(models_dir_str))


def _load_warmup_seed() -> Optional[pd.DataFrame]:
    seed_path = Path(__file__).parent / "data" / "warmup_recent_1min.parquet"
    if seed_path.exists():
        return pd.read_parquet(seed_path)
    return None


def _build_demo_data() -> pd.DataFrame:
    """Generate a realistic 25-day 1-min synthetic 7-index dataset for offline UI testing."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(end=pd.Timestamp.now(tz=IST).normalize().tz_localize(None), periods=25)
    rows = []
    n50 = 24000.0
    bn = 51500.0
    others = {"n500": 23500.0, "fin": 23800.0, "nxt": 68000.0, "mid": 21500.0, "sml": 17500.0}
    for d in dates:
        for m in range(375):
            ts = d + pd.Timedelta(hours=9, minutes=15 + m)
            r = rng.normal(0.0, 0.00035)
            n50_o = n50
            n50_c = n50_o * (1.0 + r)
            n50_h = max(n50_o, n50_c) * (1.0 + abs(rng.normal(0, 0.00018)))
            n50_l = min(n50_o, n50_c) * (1.0 - abs(rng.normal(0, 0.00018)))
            n50 = n50_c

            rb = r * 1.15 + rng.normal(0.0, 0.0002)
            bn_o = bn
            bn_c = bn_o * (1.0 + rb)
            bn_h = max(bn_o, bn_c) * (1.0 + abs(rng.normal(0, 0.0002)))
            bn_l = min(bn_o, bn_c) * (1.0 - abs(rng.normal(0, 0.0002)))
            bn = bn_c

            rec = {
                "datetime_ist": ts,
                "epoch": int(ts.timestamp()),
                "trade_date": d.strftime("%Y-%m-%d"),
                "minute_of_day": m,
                "n50_open": n50_o, "n50_high": n50_h, "n50_low": n50_l, "n50_close": n50_c,
                "bn_open": bn_o, "bn_high": bn_h, "bn_low": bn_l, "bn_close": bn_c,
            }
            for k in others:
                rk = r * 0.95 + rng.normal(0.0, 0.0002)
                ko = others[k]
                kc = ko * (1.0 + rk)
                rec[f"{k}_open"] = ko
                rec[f"{k}_high"] = max(ko, kc) * 1.00015
                rec[f"{k}_low"] = min(ko, kc) * 0.99985
                rec[f"{k}_close"] = kc
                others[k] = kc
            rows.append(rec)
    return pd.DataFrame(rows)


def _plot_intraday_chart(bars_today: pd.DataFrame, preds_today: pd.DataFrame, trades_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=bars_today["datetime_ist"],
            open=bars_today["n50_open"],
            high=bars_today["n50_high"],
            low=bars_today["n50_low"],
            close=bars_today["n50_close"],
            name="NIFTY 50 (5m)",
        )
    )
    if not trades_df.empty:
        for _, tr in trades_df.iterrows():
            entry_dt = pd.to_datetime(f"{tr['trade_date']} {tr['entry_time']}")
            color = "#00E676" if tr["signal"] == "BREAKOUT_CE" else "#FF5252"
            symbol = "triangle-up" if tr["signal"] == "BREAKOUT_CE" else "triangle-down"
            fig.add_trace(
                go.Scatter(
                    x=[entry_dt],
                    y=[tr["entry_spot"]],
                    mode="markers+text",
                    marker=dict(size=13, color=color, symbol=symbol),
                    text=[f"{tr['signal'].split('_')[1]}"],
                    textposition="top center" if tr["signal"] == "BREAKOUT_CE" else "bottom center",
                    name=f"{tr['signal']} @ {tr['entry_time']}",
                )
            )
    fig.update_layout(
        template="plotly_dark",
        height=440,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_rangeslider_visible=False,
        title="NIFTY 50 5-Min Spot + V7b Paper Signals",
    )
    return fig


def main() -> None:
    _init_session_state()
    _try_auto_capture_redirect_code()
    v7_cfg, v7b_cfg, sym_cfg = load_configs()

    # ------------------------------------------------------------------
    # Sidebar: Fyers Login + Model Check + Strategy Preset
    # ------------------------------------------------------------------
    st.sidebar.title("🔐 Fyers v3 Login")

    st.session_state.fyers_id = st.sidebar.text_input(
        "Fyers ID (Label)", value=st.session_state.fyers_id, placeholder="e.g. XY12345"
    )
    st.session_state.fyers_app_id = st.sidebar.text_input(
        "App ID (Client ID)", value=st.session_state.fyers_app_id, placeholder="e.g. ABCD1234-100"
    )
    st.session_state.fyers_secret = st.sidebar.text_input(
        "App Secret", value=st.session_state.fyers_secret, type="password", placeholder="Fyers App Secret"
    )
    st.session_state.fyers_redirect = st.sidebar.text_input(
        "Redirect / Reference Link",
        value=st.session_state.fyers_redirect,
        help="Tip: Set this to your Streamlit Cloud URL in Fyers Dashboard for 1-click auto-login.",
    )

    if st.session_state.access_token:
        st.sidebar.success(f"Connected: {st.session_state.profile_name}")
        if st.sidebar.button("Disconnect Fyers", use_container_width=True):
            st.session_state.access_token = ""
            st.session_state.profile_name = ""
            st.rerun()
    else:
        if st.sidebar.button("1️⃣ Generate Fyers Login Link", use_container_width=True):
            if not (st.session_state.fyers_app_id and st.session_state.fyers_secret and st.session_state.fyers_redirect):
                st.sidebar.error("Enter App ID, App Secret, and Redirect Link first.")
            else:
                try:
                    st.session_state.auth_url = generate_login_url(
                        st.session_state.fyers_app_id,
                        st.session_state.fyers_secret,
                        st.session_state.fyers_redirect,
                    )
                except Exception as exc:
                    st.sidebar.error(f"Could not build login URL: {exc}")

        if st.session_state.auth_url:
            st.sidebar.link_button("2️⃣ Open Fyers Login Page", st.session_state.auth_url, use_container_width=True)

        pasted_redirect = st.sidebar.text_input(
            "3️⃣ Paste Redirected URL (or auth_code)",
            placeholder="https://...?s=ok&code=200&auth_code=...",
        )
        if st.sidebar.button("Connect Fyers", type="primary", use_container_width=True):
            code = extract_auth_code(pasted_redirect)
            if not code:
                st.sidebar.error("Could not find auth_code in the pasted link.")
            else:
                try:
                    token, _ = exchange_auth_code(
                        st.session_state.fyers_app_id,
                        st.session_state.fyers_secret,
                        st.session_state.fyers_redirect,
                        code,
                    )
                    fyers = build_fyers_model(st.session_state.fyers_app_id, token)
                    profile = verify_connection(fyers)
                    st.session_state.access_token = token
                    st.session_state.profile_name = profile.get("name", st.session_state.fyers_id or "Verified")
                    st.rerun()
                except Exception as exc:
                    st.sidebar.error(f"Login failed: {exc}")

    st.sidebar.divider()
    st.sidebar.subheader("⚙️ V7b Strategy Preset")
    preset_names = list(v7b_cfg["presets"].keys())
    selected_preset_name = st.sidebar.selectbox("Rebalanced Preset", preset_names, index=0)
    preset = v7b_cfg["presets"][selected_preset_name]

    lots = st.sidebar.number_input("Paper Lots (65 qty/lot)", min_value=1, max_value=20, value=1)
    rt_cost = st.sidebar.number_input("Est. Option RT Cost (₹/lot)", min_value=0, max_value=500, value=120, step=10)
    lookback_days = st.sidebar.slider("Fyers Lookback (Calendar Days)", 25, 45, 35)

    # Check models in repo OR allow direct upload
    active_models_dir = Path(st.session_state.uploaded_models_dir) if st.session_state.uploaded_models_dir else MODELS_DIR
    models_ok, missing_models = check_models_available(active_models_dir)

    st.sidebar.divider()
    st.sidebar.subheader("🧠 Frozen Track 2 Models")
    if models_ok:
        st.sidebar.success("All 4 Track 2 models loaded")
    else:
        st.sidebar.warning(f"Missing {len(missing_models)} model file(s) in `models/`")
        uploaded = st.sidebar.file_uploader(
            "Upload the 4 Track 2 model files from Drive",
            type=["txt", "json"],
            accept_multiple_files=True,
        )
        if uploaded:
            tmp_dir = Path(tempfile.gettempdir()) / "v7b_uploaded_models"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            for uf in uploaded:
                (tmp_dir / uf.name).write_bytes(uf.getvalue())
            ok_up, miss_up = check_models_available(tmp_dir)
            if ok_up:
                st.session_state.uploaded_models_dir = str(tmp_dir)
                st.rerun()
            else:
                st.sidebar.info(f"Still needed: {', '.join(miss_up)}")

    # ------------------------------------------------------------------
    # Main Header & Parity Banner
    # ------------------------------------------------------------------
    st.title("📈 NIFTY 50 V7b Rebalanced — Paper Trading Terminal")
    st.caption(
        f"Track 2 Decoupled Ensemble (LGBM+XGB | No VIX | 175 Features) • "
        f"Preset: **{selected_preset_name}** • Paper Trading Only (No Auto-Execution)"
    )

    if not has_exact_notebook_features():
        st.warning(
            "**Feature Parity Check:** `exact_v7_features.py` is not bundled yet, so the app is using "
            "the built-in 175-feature fallback. Run `colab_bundle_from_drive.py` once in Google Colab "
            "(30 seconds) to pack your 4 Drive model files + exact notebook feature column order into one GitHub ZIP."
        )

    # ------------------------------------------------------------------
    # Data Actions Row
    # ------------------------------------------------------------------
    c1, c2, c3 = st.columns([2, 2, 3])
    with c1:
        fetch_live_clicked = st.button(
            "🔄 Fetch Live Fyers Data & Score",
            type="primary",
            disabled=not bool(st.session_state.access_token),
            use_container_width=True,
        )
    with c2:
        demo_clicked = st.button("🧪 Run Demo Mode (Synthetic Data)", use_container_width=True)
    with c3:
        if st.session_state.last_fetch_time:
            st.info(f"Last updated: {st.session_state.last_fetch_time}")
        else:
            st.info("Log in with Fyers in the left sidebar, then click Fetch Live.")

    if fetch_live_clicked:
        try:
            with st.spinner("Fetching 7 NSE indices (1-min OHLC) from Fyers API v3..."):
                fyers = build_fyers_model(st.session_state.fyers_app_id, st.session_state.access_token)
                df_live, warns = fetch_all_indices_1min(fyers, sym_cfg, lookback_calendar_days=lookback_days)
                seed = _load_warmup_seed()
                if seed is not None and not seed.empty:
                    df_combined = pd.concat([seed, df_live], ignore_index=True)
                    df_combined = df_combined.drop_duplicates(subset=["epoch"], keep="last").sort_values("epoch").reset_index(drop=True)
                else:
                    df_combined = df_live
                st.session_state.last_df_1m = df_combined
                st.session_state.fetch_warnings = warns
                st.session_state.last_fetch_time = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST (LIVE)")
        except Exception as exc:
            st.error(f"Fyers fetch failed: {exc}")

    if demo_clicked:
        st.session_state.last_df_1m = _build_demo_data()
        st.session_state.fetch_warnings = ["Running in synthetic Demo Mode."]
        st.session_state.last_fetch_time = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST (DEMO)")

    if st.session_state.fetch_warnings:
        for w in st.session_state.fetch_warnings:
            st.caption(f"⚠️ {w}")

    if st.session_state.last_df_1m is None:
        st.markdown("---")
        st.markdown(
            "### Quick Start\n"
            "1. Make sure the 4 model files are in `models/` (or upload them in the sidebar).\n"
            "2. Enter your **Fyers ID, App ID, App Secret, and Redirect Link** in the left sidebar and connect.\n"
            "3. Click **Fetch Live Fyers Data & Score** during market hours (09:20–15:20 IST) to monitor live CE/PE paper signals."
        )
        return

    if not models_ok:
        st.error(
            f"Cannot score signals yet — missing model files: `{', '.join(missing_models)}`. "
            "Upload them in the left sidebar or run `colab_bundle_from_drive.py` in Colab."
        )
        return

    # ------------------------------------------------------------------
    # Run Feature Pipeline + Track 2 Inference + Paper Simulation
    # ------------------------------------------------------------------
    df_1m = st.session_state.last_df_1m
    bars_5m, X_df, feat_cols, is_exact = build_v7b_features(df_1m)
    ensemble = _load_ensemble(str(active_models_dir))
    preds = ensemble.predict_frame(X_df)

    tau_ce, tau_pe, n_hist_days = compute_rolling_thresholds(
        bars_5m,
        preds,
        q_ce=preset["q_ce"],
        q_pe=preset["q_pe"],
        rolling_days=int(v7_cfg["oof_locked_engine"]["rolling_q_days"]),
        pe_start_hhmm=preset["pe_start_hhmm"],
    )

    closed_trades, open_trade, status = simulate_paper_session(
        bars_5m=bars_5m,
        preds=preds,
        v7_cfg=v7_cfg,
        tau_ce=tau_ce,
        tau_pe=tau_pe,
        ce_start_hhmm=preset["ce_start_hhmm"],
        pe_start_hhmm=preset["pe_start_hhmm"],
        lots=int(lots),
        rt_cost_inr=float(rt_cost),
    )

    # Latest bar readout
    last_bar = bars_5m.iloc[-1]
    last_pred = preds.iloc[-1]
    stop_pct, target_pct = compute_atr_barriers(float(last_bar["n50_atr14_pct"]), v7_cfg)
    spot_now = float(last_bar["n50_close"])

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("NIFTY 50 Spot", f"{spot_now:,.2f}", f"{pd.Timestamp(last_bar['datetime_ist']).strftime('%H:%M')} IST")
    m2.metric("Breakout CE Prob", f"{last_pred['p_bo']:.2%}", f"Edge {last_pred['edge_ce']:+.4f}")
    m3.metric("Breakdown PE Prob", f"{last_pred['p_bd']:.2%}", f"Edge {last_pred['edge_pe']:+.4f}")
    m4.metric("CE / PE Thresholds", f"{tau_ce:.4f} / {tau_pe:.4f}", f"{n_hist_days}d rolling")
    m5.metric("ATR Stop / Target", f"{stop_pct*100:.2f}% / {target_pct*100:.2f}%", f"{spot_now*stop_pct:.0f} / {spot_now*target_pct:.0f} pts")
    m6.metric(
        "Daily Pacing",
        f"{status['day_trades']} / {status['pacing_max_day']} trades",
        f"Stops: {status['stops_hit']}/{status['pacing_max_stops']}",
    )

    # Active Position Banner
    if open_trade is not None:
        d = open_trade.direction
        sl_lvl = open_trade.entry_spot * (1.0 - d * open_trade.stop_pct)
        tg_lvl = open_trade.entry_spot * (1.0 + d * open_trade.target_pct)
        banner_fn = st.success if open_trade.signal == "BREAKOUT_CE" else st.error
        banner_fn(
            f"**ACTIVE PAPER POSITION: {open_trade.signal}** | "
            f"Entry: **{open_trade.entry_spot:,.2f}** at {open_trade.entry_time} IST | "
            f"Spot SL: **{sl_lvl:,.2f}** | Spot Target: **{tg_lvl:,.2f}** | "
            f"Hold: **{open_trade.hold_min}m / 60m** | "
            f"Unrealized Est. Option P&L: **₹{open_trade.est_opt_inr:+,.0f}**"
        )
    else:
        st.info("Flat — Waiting for next qualifying V7b CE or PE 5-minute close signal.")

    # Chart
    latest_date = status["trade_date"]
    today_mask = bars_5m["trade_date"] == latest_date
    bars_today = bars_5m[today_mask].reset_index(drop=True)
    preds_today = preds[today_mask].reset_index(drop=True)
    all_trades = closed_trades + ([open_trade] if open_trade else [])
    trades_df = trades_to_dataframe(all_trades)

    st.plotly_chart(_plot_intraday_chart(bars_today, preds_today, trades_df), use_container_width=True)

    # Paper P&L Summary & Trade Log
    st.subheader("📋 Today's Paper Trade Ledger")
    total_inr = float(trades_df["est_opt_inr"].sum()) if not trades_df.empty else 0.0
    wins = int((trades_df["net_ret_pct"] > 0).sum()) if not trades_df.empty else 0
    k1, k2, k3 = st.columns(3)
    k1.metric("Closed + Open Trades", len(trades_df))
    k2.metric("Winning Trades", f"{wins} / {len(trades_df)}")
    k3.metric("Est. Option P&L (INR)", f"₹{total_inr:+,.0f}")

    st.dataframe(trades_df, use_container_width=True, hide_index=True)

    if not trades_df.empty:
        st.download_button(
            "⬇️ Download Today's Paper Trades CSV",
            data=trades_df.to_csv(index=False).encode("utf-8"),
            file_name=f"v7b_paper_trades_{latest_date}.csv",
            mime="text/csv",
        )

    with st.expander("🔍 Latest 15 Completed 5-Min Bars & Probabilities"):
        tail_df = pd.concat(
            [
                bars_today[["datetime_ist", "n50_open", "n50_high", "n50_low", "n50_close", "n50_atr14_pct"]],
                preds_today[["p_move", "p_dir", "p_bo", "p_bd", "edge_ce", "edge_pe"]],
            ],
            axis=1,
        ).tail(15)
        st.dataframe(tail_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
