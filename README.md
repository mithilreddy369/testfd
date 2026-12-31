# NIFTY 50 V7b Rebalanced — Streamlit Cloud Paper Trading Terminal

Manual-execution paper trading dashboard for the frozen **V7b Track 2 Decoupled Engine** (LightGBM + XGBoost Move & Direction models, no India VIX, ATR triple-barrier stop/target, 1.2R trailing stop, 60-min max hold, session pacing).

## 3-Step Setup (GitHub + Streamlit Cloud)

### Step 1 — Bundle Your 4 Drive Models into This Folder (2 Options)
* **Easiest (30 sec in Google Colab):** Upload this ZIP to Colab and run:
  ```python
  !unzip -qo nifty_v7b_streamlit_paper_trader.zip
  %run nifty_v7b_streamlit_paper_trader/colab_bundle_from_drive.py
  ```
  It automatically pulls the 4 frozen models (~2.34 MB) from `My Drive/NIFTY50 - EARLY PREDICTION/09_v7_atr_2perday_swing_results/`, creates a tiny 30-day warmup seed, and downloads `github_ready_nifty_v7b_streamlit.zip`.
* **Manual (No Colab):** Unzip this folder and copy these 4 files from `My Drive/NIFTY50 - EARLY PREDICTION/09_v7_atr_2perday_swing_results/` into `models/`:
  1. `v7_t2_move_lgbm.txt`
  2. `v7_t2_move_xgb.json`
  3. `v7_t2_dir_lgbm.txt`
  4. `v7_t2_dir_xgb.json`

### Step 2 — Push to GitHub & Deploy on Streamlit Cloud
1. Create a **private** GitHub repository and upload all files from the unzipped folder.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → select your repo → Main file path: `app.py` → **Deploy**.
3. *(Optional)* Add your Fyers credentials once in **App Settings → Secrets** using `.streamlit/secrets.toml.example` so you never retype them.

### Step 3 — Login with Fyers & Run Paper Trading
1. Open your Streamlit Cloud app URL.
2. Enter your **Fyers ID, App ID, App Secret, and Redirect Link** in the left sidebar.
3. Click **Generate Fyers Login Link** → sign in → paste the redirected link (or set your Streamlit app URL as the Fyers Redirect URI for 1-click auto-login).
4. Click **Fetch Live Fyers Data & Score** to view live Track 2 CE/PE probabilities, ATR stop/target levels, and paper P&L.
