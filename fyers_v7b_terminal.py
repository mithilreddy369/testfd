"""
NIFTY 50 — FYERS V7b PRO PAPER-TRADING TERMINAL (Streamlit UI)
Keep `v7b_engine.py` in the same folder as this file.
Run: streamlit run fyers_v7b_terminal.py
"""
from __future__ import annotations

import os
from dataclasses import asdict
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from v7b_engine import (
    ALL_INDEX_SYMBOLS,
    HAS_FYERS,
    IST,
    MAX_TRADES_PER_DAY,
    MODEL_FILENAMES,
    MODELS_DIR,
    PRESETS,
    TerminalEngine,
    build_pro_candlestick_figure,
    fyersModel,
    run_date_range_simulation,
)

@st.cache_resource
def _load_shared_models_once() -> tuple[dict | None, bool, str]:
    """Caches ONLY read-only ML boosters across sessions to save RAM (never caches Fyers tokens!)."""
    tmp = TerminalEngine()
    ok, msg = tmp.try_load_models_from_disk()
    return (tmp.models if ok else None), ok, msg


def get_engine() -> TerminalEngine:
    """Strictly per-user browser session engine (prevents leaking Fyers tokens on public Streamlit Cloud)."""
    if "_v7b_engine" not in st.session_state:
        eng = TerminalEngine()
        models, ok, _ = _load_shared_models_once()
        if ok and models is not None:
            eng.models = models
            eng.models_loaded = True
        st.session_state["_v7b_engine"] = eng
    return st.session_state["_v7b_engine"]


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

/* Header Bar */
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

/* Pro KPI Cards */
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

/* Trade Execution Signal Cards */
.trade-card {
  background: linear-gradient(135deg, rgba(15,23,42,0.95), rgba(15,23,42,0.78));
  border: 1px solid var(--border);
  border-left: 5px solid #10B981;
  border-radius: 12px;
  padding: 14px 16px;
  margin-bottom: 12px;
  transition: transform 0.15s ease;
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

/* Login Hero Card */
.login-card {
  background: linear-gradient(160deg, rgba(15,23,42,0.96), rgba(10,16,31,0.98));
  border: 1px solid rgba(56, 189, 248, 0.2);
  border-radius: 16px;
  padding: 22px 24px;
  box-shadow: 0 18px 40px rgba(0,0,0,0.4);
}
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

# Auto-reset old-day Fyers session after 06:30 AM IST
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

        def _sec_default(k: str, fallback: str = "") -> str:
            try:
                return str(st.secrets.get(k, fallback))
            except Exception:
                return fallback

        client_id = st.text_input("App / Client ID", value=_sec_default("FYERS_CLIENT_ID"), placeholder="e.g. XXXXXXXXXX-100", key="in_cid")
        secret_key = st.text_input("Secret Key", value=_sec_default("FYERS_SECRET_KEY"), type="password", placeholder="Paste your Fyers Secret Key", key="in_sec")
        redirect_uri = st.text_input(
            "Redirect URI (must match your Fyers App Dashboard)",
            value=_sec_default("FYERS_REDIRECT_URI", "https://trade.fyers.in/api-login/redirect-uri/index.html"),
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
            placeholder="Paste https://...?s=ok&code=200&auth_code=...",
            key="in_auth",
        )

        with b2:
            if st.button("2. Connect & Launch Terminal", use_container_width=True, type="primary"):
                ok, msg = ENG.authenticate_fyers(client_id, secret_key, redirect_uri, auth_input)
                if ok:
                    st.query_params.clear()
                    ENG.start_live_loop()
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    with c_cfg:
        st.markdown("### ⚙️ Desk Configuration & Models")
        ENG.preset_key = st.selectbox(
            "V7b Signal Engine Preset",
            list(PRESETS.keys()),
            format_func=lambda k: PRESETS[k]["label"],
            index=0,
        )
        cc1, cc2 = st.columns(2)
        with cc1:
            ENG.starting_capital = float(st.number_input("Virtual Capital (₹)", min_value=25000, max_value=5000000, value=100000, step=25000))
        with cc2:
            brok = st.selectbox(
                "Fyers Brokerage Plan",
                [("Standard · ₹20", 20.0), ("Prime Web · ₹15", 15.0), ("Prime API · ₹10", 10.0)],
                format_func=lambda x: x[0],
            )
            ENG.brokerage_per_order = brok[1]

        st.markdown("**Frozen V7b Track 2 Model Files** *(auto-loaded if inside `./models/`)*")
        if ENG.models_loaded:
            st.success("4/4 V7b Track 2 boosters loaded (Move LGBM/XGB + Dir LGBM/XGB).")
        else:
            ups = st.file_uploader(
                "Upload v7_t2_move_lgbm.txt, v7_t2_move_xgb.json, v7_t2_dir_lgbm.txt, v7_t2_dir_xgb.json",
                accept_multiple_files=True,
                type=["txt", "json"],
            )
            if ups:
                for uf in ups:
                    if uf.name in MODEL_FILENAMES.values():
                        with open(os.path.join(MODELS_DIR, uf.name), "wb") as f:
                            f.write(uf.getbuffer())
                _load_shared_models_once.clear()
                ok, mmsg = ENG.try_load_models_from_disk()
                if ok: st.success(mmsg)
                else:  st.info(mmsg)

        st.divider()
        st.caption("Market closed or want to explore the new **Today / Date-Range Candlestick Paper Simulator** right now?")
        if st.button("▶ Open Terminal in Demo Mode (No Login Required)", use_container_width=True, type="secondary"):
            ENG.start_demo_mode()
            st.rerun()


# ==============================================================================
# 7. TAB 1 — NEW FEATURE: TODAY / 1-DAY / DATE-RANGE PAPER-TRADE SIMULATOR
# ==============================================================================
def render_day_range_simulator():
    st.markdown("#### 📅 Today / 1-Day / Custom Date-Range Model Paper-Trade Check")
    st.caption(
        "Check exactly how your V7b Track 2 model trades **Today**, any **single past day**, or a **multi-day date range** "
        "— with NIFTY 50 5-min candlesticks, BUY CALL / BUY PUT markers, ATR SL/Target/Trail levels, and 2026 NSE charges."
    )

    today_d = datetime.now(IST).date()
    c_mode, c_d1, c_d2, c_pr, c_lot, c_btn = st.columns([1.25, 1.0, 1.0, 1.35, 0.7, 1.0])

    with c_mode:
        span_mode = st.selectbox("Window", ["Today (Single Day)", "Pick 1 Day", "Date Range"], index=0)
    with c_d1:
        if span_mode == "Today (Single Day)":
            s_date = st.date_input("Date", value=today_d, disabled=True, key="sim_d_today")
        elif span_mode == "Pick 1 Day":
            s_date = st.date_input("Select Day", value=today_d, max_value=today_d, key="sim_d_one")
        else:
            s_date = st.date_input("From Date", value=today_d - timedelta(days=7), max_value=today_d, key="sim_d_from")
    with c_d2:
        if span_mode == "Date Range":
            e_date = st.date_input("To Date", value=today_d, max_value=today_d, key="sim_d_to")
        else:
            e_date = s_date
            st.date_input("To Date", value=s_date, disabled=True, key="sim_d_to_dis")
    with c_pr:
        sim_preset = st.selectbox(
            "Model Strategy",
            list(PRESETS.keys()),
            index=list(PRESETS.keys()).index(ENG.preset_key),
            format_func=lambda k: PRESETS[k]["short"],
            key="sim_preset_sel",
        )
    with c_lot:
        sim_lots = st.number_input("Lots", min_value=1, max_value=20, value=1, key="sim_lots_in")
    with c_btn:
        st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
        run_sim = st.button("⚡ Run Check", use_container_width=True, type="primary")

    # Auto-run once when entering Demo Mode so the screen immediately looks alive & rich
    if run_sim or ("sim_result" not in st.session_state and ENG.mode == "REPLAY"):
        with st.spinner("Fetching spot data across 7 NSE indices & running V7b Track 2 causal predictions..."):
            try:
                res = run_date_range_simulation(
                    ENG, start_d=s_date, end_d=e_date, preset_key=sim_preset,
                    lots=int(sim_lots), brokerage_per_order=ENG.brokerage_per_order,
                    use_demo_data=(ENG.mode != "LIVE_PAPER"),
                )
                st.session_state["sim_result"] = res
            except Exception as ex:
                st.error(f"Simulation failed: {ex}")
                return

    res = st.session_state.get("sim_result")
    if not res:
        st.info("Select **Today**, a **Single Day**, or a **Date Range** above and click **⚡ Run Check** to inspect spot data, CALL/PUT model buys, and paper P&L.")
        return

    t0 = res["trades_0m"]
    t1 = res["trades_1m"]
    bdf = res["bars"]

    if res.get("fallback_note"):
        st.info(f"ℹ️ {res['fallback_note']}")

    st.markdown(
        f"<div style='display:flex;gap:8px;flex-wrap:wrap;margin:4px 0 14px 0;'>"
        f"<span class='pill pill-cyan'>{res['data_source']}</span>"
        f"<span class='pill {'pill-live' if 'FROZEN' in res['model_source'] else 'pill-demo'}'>{res['model_source']}</span>"
        f"<span class='pill'>DAYS EVALUATED: {len(res['target_days'])} ({res['target_days'][0]} → {res['target_days'][-1]})</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Summary KPI Row (5 Beautiful Custom Cards)
    n0 = len(t0)
    net0 = float(t0["net_inr"].sum()) if n0 else 0.0
    chg0 = float(t0["charges_inr"].sum()) if n0 else 0.0
    wr0  = float((t0["net_inr"] > 0).mean() * 100.0) if n0 else 0.0
    ce_n = int((t0["direction"] == 1).sum()) if n0 else 0
    pe_n = int((t0["direction"] == -1).sum()) if n0 else 0
    wins_sum = float(t0.loc[t0["net_inr"] > 0, "net_inr"].sum()) if n0 else 0.0
    loss_sum = float(abs(t0.loc[t0["net_inr"] < 0, "net_inr"].sum())) if n0 else 0.0
    pf0 = (wins_sum / loss_sum) if loss_sum > 0 else (9.99 if wins_sum > 0 else 0.0)
    net1 = float(t1["net_inr"].sum()) if len(t1) else 0.0
    avg_bps = float(t0["spot_bps"].mean()) if n0 else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Net Paper P&L (0m)", f"₹{net0:+,.0f}", f"Gross ₹{net0+chg0:+,.0f} · Chg ₹{chg0:,.0f}", "#10B981" if net0 >= 0 else "#F43F5E")
    with k2:
        render_kpi_card("Signals (CALL / PUT)", f"{n0} Trades", f"CE: {ce_n} · PE: {pe_n} · {n0/max(len(res['target_days']),1):.2f}/day", "#38BDF8")
    with k3:
        render_kpi_card("Win Rate / Profit Factor", f"{wr0:.1f}%", f"Net PF: {pf0:.2f} · Avg {avg_bps:+.1f} bps", "#FBBF24")
    with k4:
        render_kpi_card("+1m Manual Lag P&L", f"₹{net1:+,.0f}", f"{len(t1)} fills (+60s entry test)", "#10B981" if net1 >= 0 else "#F43F5E")
    with k5:
        if not bdf.empty:
            o0, c_last = float(bdf["open"].iloc[0]), float(bdf["close"].iloc[-1])
            chg_pct = (c_last - o0) / max(o0, 1.0) * 100.0
            render_kpi_card("NIFTY 50 Spot Span", f"{c_last:,.1f}", f"Open {o0:,.1f} ({chg_pct:+.2f}%)", "#10B981" if chg_pct >= 0 else "#F43F5E")

    # Candlestick Inspector (pick any day if multi-day range)
    days_list = res["target_days"]
    if len(days_list) > 1:
        sel_col, eq_col = st.columns([1.0, 2.5])
        with sel_col:
            focus_day = st.selectbox("Inspect Specific Day Candlestick Chart", days_list[::-1], index=0)
        with eq_col:
            if not t0.empty:
                t_eq = t0.copy()
                t_eq["cum_inr"] = t_eq["net_inr"].cumsum()
                fig_eq = go.Figure()
                fig_eq.add_trace(go.Scatter(
                    x=t_eq["trade_id"], y=t_eq["cum_inr"], mode="lines+markers",
                    line=dict(color="#38BDF8", width=2.5), fill="tozeroy", fillcolor="rgba(56,189,248,0.12)",
                    name="Cumulative Net ₹",
                ))
                fig_eq.add_hline(y=0, line_color="rgba(148,163,184,0.4)", line_dash="dash")
                fig_eq.update_layout(
                    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.55)",
                    height=180, margin=dict(l=10, r=10, t=28, b=10),
                    title=dict(text="Range Cumulative Paper Equity (₹)", font=dict(size=13)),
                    showlegend=False,
                )
                st.plotly_chart(fig_eq, use_container_width=True)
    else:
        focus_day = days_list[0]

    bars_focus = bdf[bdf["date"] == focus_day].reset_index(drop=True)
    tr_focus   = t0[t0["date"] == focus_day].reset_index(drop=True) if not t0.empty else pd.DataFrame()

    chart_title = f"NIFTY 50 Spot (5-Min) & V7b CALL/PUT Signals — {focus_day} ({PRESETS[res['preset_key']]['short']})"
    fig_main = build_pro_candlestick_figure(bars_focus, tr_focus, chart_title)
    st.plotly_chart(fig_main, use_container_width=True)

    # Sub-tabs inside Simulator: Trade Cards | Day-by-Day Table | 5-Min Prediction Inspector
    st_cards, st_days, st_bars = st.tabs([
        f"🎯 Call & Put Paper Trades ({n0})",
        f"📊 Daily Breakdown ({len(days_list)}d)",
        f"🔬 Spot + Model Predictions ({len(bars_focus)} bars on {focus_day})",
    ])

    with st_cards:
        if t0.empty:
            st.info(f"No V7b trades triggered on {res['start_date']} → {res['end_date']} under `{PRESETS[res['preset_key']]['short']}`.")
        else:
            view_scope = st.radio("Show Trades", ["Selected Day Only", "All Days in Range"], horizontal=True, index=0 if len(days_list) == 1 else 1)
            show_tr = tr_focus if view_scope == "Selected Day Only" else t0
            for rec in show_tr.to_dict(orient="records"):
                render_trade_card(rec)
            with st.expander("View Full Trade Table & Download CSV"):
                st.dataframe(show_tr, use_container_width=True, hide_index=True)
                st.download_button("⬇ Download Paper Trades CSV", show_tr.to_csv(index=False), f"v7b_sim_{res['start_date']}_{res['end_date']}.csv", "text/csv")

    with st_days:
        day_rows = []
        for d in days_list:
            dt = t0[t0["date"] == d] if not t0.empty else pd.DataFrame()
            db = bdf[bdf["date"] == d]
            day_rows.append({
                "Date": d,
                "Spot Open": round(float(db["open"].iloc[0]), 1) if not db.empty else 0.0,
                "Spot Close": round(float(db["close"].iloc[-1]), 1) if not db.empty else 0.0,
                "Trades": len(dt),
                "CE": int((dt["direction"] == 1).sum()) if not dt.empty else 0,
                "PE": int((dt["direction"] == -1).sum()) if not dt.empty else 0,
                "Win Rate %": round(float((dt["net_inr"] > 0).mean() * 100), 1) if not dt.empty else 0.0,
                "Charges (₹)": round(float(dt["charges_inr"].sum()), 0) if not dt.empty else 0.0,
                "Net P&L (₹)": round(float(dt["net_inr"].sum()), 0) if not dt.empty else 0.0,
            })
        st.dataframe(pd.DataFrame(day_rows), use_container_width=True, hide_index=True)

    with st_bars:
        only_sig = st.toggle("Show Signal Candles Only", value=False, key="sim_only_sig")
        b_view = bars_focus[bars_focus["signal"] != "NEUTRAL"] if only_sig else bars_focus
        st.dataframe(
            b_view[["time", "open", "high", "low", "close", "p_move", "p_up", "p_bo", "p_bd", "edge_ce", "edge_pe", "tau_ce", "tau_pe", "signal", "tier", "action"]],
            use_container_width=True,
            hide_index=True,
        )
        st.download_button("⬇ Download 5-Min Predictions CSV", bdf.to_csv(index=False), f"v7b_bars_{focus_day}.csv", "text/csv")


# ==============================================================================
# 8. TAB 2 — LIVE MARKET PAPER DESK (AUTO-REFRESH 2s FRAGMENT)
# ==============================================================================
@st.fragment(run_every=2)
def render_live_desk_fragment():
    with ENG.lock:
        ltp  = dict(ENG.latest_ltp)
        prev = dict(ENG.prev_day_closes)
        th   = dict(ENG.thresholds) if ENG.thresholds else {}
        card = dict(ENG.last_signal_card) if ENG.last_signal_card else None
        open_pos = [asdict(p) for p in ENG.open_positions]
        c0   = list(ENG.closed_0m)
        c1   = list(ENG.closed_1m)
        bars = list(ENG.bar_logs)
        evts = list(ENG.events[-15:])
        ws_ok = ENG.ws_connected
        d_tr, d_am, d_pm, d_st = ENG.d_trades, ENG.d_am, ENG.d_pm, ENG.d_stops

    realized = sum(r["net_inr"] for r in c0)
    unreal = 0.0
    for p in open_pos:
        if p["ledger"] == "0m_instant":
            mark = p["last_opt_bid"] if p["last_opt_bid"] > 0 else (p["last_opt_ltp"] if p["last_opt_ltp"] > 0 else p["opt_entry_ask"])
            unreal += (mark - p["opt_entry_ask"]) * p["qty"]
    equity = ENG.starting_capital + realized + unreal
    n50_px = ltp.get("n50", 0.0)
    n50_chg = ((n50_px - prev.get("n50", n50_px)) / max(prev.get("n50", 1.0), 1.0) * 100.0) if n50_px else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Virtual Equity", f"₹{equity:,.0f}", f"Day P&L: ₹{realized + unreal:+,.0f}", "#10B981" if (realized + unreal) >= 0 else "#F43F5E")
    with k2:
        render_kpi_card("NIFTY 50 Spot", f"{n50_px:,.2f}", f"Chg: {n50_chg:+.2f}% · BN {ltp.get('bn',0):,.1f}", "#10B981" if n50_chg >= 0 else "#F43F5E")
    with k3:
        render_kpi_card("Auto Signal Pacing", f"{d_tr} / {MAX_TRADES_PER_DAY} Trades", f"AM {d_am}/2 · PM {d_pm}/2 · Stops {d_st}/2", "#38BDF8")
    with k4:
        render_kpi_card("Locked 20d Thresholds", f"{th.get('tau_ce',0):.3f} / {th.get('tau_pe',0):.3f}", f"CE / PE · Sniper {th.get('tau_sniper_ce',0):.3f}", "#FBBF24")

    if card:
        is_ce = "CE" in card["signal"]
        st.markdown(
            f"<div class='trade-card {'ce' if is_ce else 'pe'}'>"
            f"  <div class='trade-head'>"
            f"    <div class='trade-title'>{'<span class=tag-ce>▲ LIVE CALL</span>' if is_ce else '<span class=tag-pe>▼ LIVE PUT</span>'} &nbsp; "
            f"    <b>{card['opt_symbol']}</b> ({card['qty']} qty) · {card['tier']} · {card['time_ist']} IST</div>"
            f"    <div class='pill pill-cyan'>Ask ₹{card['opt_ask']}</div>"
            f"  </div>"
            f"  <div class='trade-grid'>"
            f"    <div class='trade-kv'><span>Entry Spot</span>{card['spot']:,.2f}</div>"
            f"    <div class='trade-kv'><span>Stop Loss</span>{card['sl_spot']:,.2f}</div>"
            f"    <div class='trade-kv'><span>Target (2R)</span>{card['target_spot']:,.2f}</div>"
            f"    <div class='trade-kv'><span>Trail Arm / Max Hold</span>{card['trail_arm_spot']:,.1f} / {card['max_hold_ist']}</div>"
            f"  </div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown(f"#### Open Paper Positions ({len(open_pos)})")
    if open_pos:
        dfp = pd.DataFrame(open_pos)
        dfp["mark_px"] = np.where(dfp["last_opt_bid"] > 0, dfp["last_opt_bid"], np.where(dfp["last_opt_ltp"] > 0, dfp["last_opt_ltp"], dfp["opt_entry_ask"]))
        dfp["unreal_inr"] = ((dfp["mark_px"] - dfp["opt_entry_ask"]) * dfp["qty"]).round(0)
        st.dataframe(
            dfp[["trade_id", "source", "ledger", "signal", "tier", "opt_symbol", "qty", "opt_entry_ask", "mark_px", "unreal_inr", "entry_n50", "last_n50", "stop_px", "target_px", "trail_armed"]],
            use_container_width=True, hide_index=True,
        )
    else:
        st.caption("No open live positions. Auto signals fire at 5-min closes (09:20–14:45 IST), or place a practice trade in the sidebar.")

    if bars:
        bdf = pd.DataFrame(bars)
        live_plot_rows = []
        for r in c0:
            live_plot_rows.append({
                "direction": 1 if "CE" in str(r["signal"]) else -1,
                "tier": r.get("tier", ""), "contract": r.get("opt_symbol", ""),
                "entry_time": str(r["entry_time"])[:5], "exit_time": str(r["exit_time"])[:5],
                "entry_spot": r["entry_n50"], "exit_spot": r["exit_n50"],
                "sl_spot": r["entry_n50"], "target_spot": r["entry_n50"],
                "net_inr": r["net_inr"], "exit_reason": r["exit_reason"], "hold_min": 0,
            })
        for p in open_pos:
            if p["ledger"] == "0m_instant":
                mk = p["last_opt_bid"] if p["last_opt_bid"] > 0 else (p["last_opt_ltp"] if p["last_opt_ltp"] > 0 else p["opt_entry_ask"])
                live_plot_rows.append({
                    "direction": p["direction"], "tier": p["tier"], "contract": p["opt_symbol"],
                    "entry_time": str(p["entry_time_ist"])[-8:-3], "exit_time": None,
                    "entry_spot": p["entry_n50"], "exit_spot": np.nan,
                    "sl_spot": p["stop_px"], "target_spot": p["target_px"],
                    "net_inr": round((mk - p["opt_entry_ask"]) * p["qty"], 0),
                    "exit_reason": "OPEN", "hold_min": 0,
                })
        live_tr_df = pd.DataFrame(live_plot_rows) if live_plot_rows else pd.DataFrame()
        fig = build_pro_candlestick_figure(bdf, live_tr_df, f"Live Today 5-Min Candlesticks & Edge ({ENG.today_str})")
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("📡 Live 7-Index Ticker & System Event Log"):
        if ltp:
            rows = [{"Index": t.upper(), "Symbol": ALL_INDEX_SYMBOLS[t], "LTP": round(ltp.get(t, 0.0), 2)} for t in ALL_INDEX_SYMBOLS]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.code("\n".join(evts) if evts else "No events yet.", language="text")


# ==============================================================================
# 9. MAIN TERMINAL SHELL (HEADER + SIDEBAR TICKET + 3 FOCUSED TABS)
# ==============================================================================
def render_terminal_screen():
    now_ist = datetime.now(IST)
    with st.sidebar:
        st.markdown(f"### ⚡ {ENG.user_name}")
        st.markdown(
            f"<span class='pill {'pill-live' if ENG.mode=='LIVE_PAPER' else 'pill-demo'}'>{ENG.mode}</span> "
            f"<span class='pill'>{PRESETS[ENG.preset_key]['short']}</span>",
            unsafe_allow_html=True,
        )
        st.write("")
        ENG.auto_signals_enabled = st.toggle("Auto V7b Paper Signals", value=ENG.auto_signals_enabled)

        if not ENG.models_loaded:
            with st.expander("Upload 4 V7b Model Files"):
                ups = st.file_uploader("Upload 4 boosters", accept_multiple_files=True, type=["txt", "json"], key="sb_up")
                if ups:
                    for uf in ups:
                        if uf.name in MODEL_FILENAMES.values():
                            with open(os.path.join(MODELS_DIR, uf.name), "wb") as f:
                                f.write(uf.getbuffer())
                    _load_shared_models_once.clear()
                    ok, mmsg = ENG.try_load_models_from_disk()
                    if ok: st.success(mmsg); st.rerun()
                    else:  st.info(mmsg)

        st.divider()
        st.markdown("#### 🎯 Quick Manual Paper Ticket")
        m_lots = st.number_input("Lots (×65 qty)", min_value=1, max_value=20, value=1)
        m_off  = st.selectbox("Strike", [-2, -1, 0, 1, 2], index=2, format_func=lambda x: "ATM" if x == 0 else f"{x:+d} strikes")
        m_sl   = st.slider("Spot SL (%)", 0.10, 0.50, 0.20, 0.02) / 100.0
        m_tgt  = st.slider("Spot Target (%)", 0.20, 1.00, 0.40, 0.05) / 100.0

        spot_now = ENG.latest_ltp.get("n50", 25820.0)
        mc1, mc2 = st.columns(2)
        if mc1.button("▲ BUY CE", use_container_width=True, type="primary"):
            ENG.open_paper_trade(1, "MANUAL", "MANUAL", spot_now, m_sl, m_tgt, lots=int(m_lots), strike_offset=int(m_off))
            st.toast("Paper CALL (CE) opened!")
        if mc2.button("▼ BUY PE", use_container_width=True):
            ENG.open_paper_trade(-1, "MANUAL", "MANUAL", spot_now, m_sl, m_tgt, lots=int(m_lots), strike_offset=int(m_off))
            st.toast("Paper PUT (PE) opened!")
        if st.button("Square Off All Open", use_container_width=True):
            cnt = ENG.square_off_all("MANUAL_EXIT")
            st.toast(f"Closed {cnt} open position(s).")

        st.divider()
        if st.button("🚪 Logout / Switch Session", use_container_width=True):
            ENG.square_off_all("SESSION_END")
            ENG.stop_engine()
            ENG.reset_session()
            ENG.try_load_models_from_disk()
            st.session_state.pop("sim_result", None)
            st.rerun()

    # Sleek Hero Topbar
    st.markdown(
        "<div class='term-topbar'>"
        "  <div>"
        "    <div class='term-brand'>⚡ NIFTY 50 · V7b PRO PAPER TERMINAL</div>"
        f"    <div class='term-sub'>Preset: {PRESETS[ENG.preset_key]['label']} · Virtual Capital ₹{ENG.starting_capital:,.0f}</div>"
        "  </div>"
        "  <div class='badge-row'>"
        f"    <span class='pill {'pill-live' if ENG.ws_connected else 'pill-demo'}'>● {'LIVE WS CONNECTED' if (ENG.mode=='LIVE_PAPER' and ENG.ws_connected) else ENG.mode}</span>"
        f"    <span class='pill {'pill-live' if ENG.models_loaded else 'pill-demo'}'>{'4/4 V7b MODELS' if ENG.models_loaded else 'DEMO PROXY'}</span>"
        f"    <span class='pill pill-cyan'>IST {now_ist.strftime('%d %b %Y · %H:%M')}</span>"
        "  </div>"
        "</div>",
        unsafe_allow_html=True,
    )

    tab_sim, tab_live, tab_journal = st.tabs([
        "📅 Today / Date-Range Paper Simulator",
        "⚡ Live Market Desk (09:15–15:30)",
        "📒 Live Trade Journal (0m vs +1m)",
    ])

    with tab_sim:
        render_day_range_simulator()

    with tab_live:
        render_live_desk_fragment()

    with tab_journal:
        with ENG.lock:
            c0, c1 = list(ENG.closed_0m), list(ENG.closed_1m)
        j1, j2 = st.tabs([f"0m Instant ({len(c0)})", f"+1m Manual Lag ({len(c1)})"])
        with j1:
            if c0:
                df0 = pd.DataFrame(c0).iloc[::-1]
                st.dataframe(df0, use_container_width=True, hide_index=True)
                st.download_button("⬇ Download 0m Live Journal CSV", df0.to_csv(index=False), "v7b_live_0m.csv", "text/csv")
            else:
                st.info("No closed live 0m trades yet.")
        with j2:
            if c1:
                df1 = pd.DataFrame(c1).iloc[::-1]
                st.dataframe(df1, use_container_width=True, hide_index=True)
                st.download_button("⬇ Download +1m Live Journal CSV", df1.to_csv(index=False), "v7b_live_1m.csv", "text/csv")
            else:
                st.info("No closed live +1m manual-lag trades yet.")


if ENG.mode == "LOGGED_OUT":
    render_login_screen()
else:
    render_terminal_screen()
