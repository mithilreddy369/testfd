"""
ONE-CLICK GOOGLE COLAB PACKAGER
Run this script in Google Colab to automatically pull from your Google Drive folder
`My Drive/NIFTY50 - EARLY PREDICTION`:
  1. The 4 frozen Track 2 model files (~2.34 MB total):
       - v7_t2_move_lgbm.txt
       - v7_t2_move_xgb.json
       - v7_t2_dir_lgbm.txt
       - v7_t2_dir_xgb.json
  2. Exact v7_config.json and v7b_config.json
  3. Lightweight last-30-trading-day warmup parquet (<300 KB) so Day-1 rolling 20d quantiles work immediately
  4. Feature-order reference dump from `09_V7_ATR_Normalized_2PerDay_Swing_Engine.ipynb`
  5. Bundles EVERYTHING together with the Streamlit app into ONE GitHub-ready ZIP!

HOW TO RUN IN COLAB:
  1. Upload `nifty_v7b_streamlit_paper_trader.zip` to Colab (left Files panel) or Google Drive.
  2. Run:
       !unzip -qo nifty_v7b_streamlit_paper_trader.zip
       %run nifty_v7b_streamlit_paper_trader/colab_bundle_from_drive.py
"""
import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd

try:
    from google.colab import drive, files
    drive.mount("/content/drive")
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

DRIVE_PROJECT = Path("/content/drive/MyDrive/NIFTY50 - EARLY PREDICTION")
V7_DIR = DRIVE_PROJECT / "09_v7_atr_2perday_swing_results"
V7B_DIR = DRIVE_PROJECT / "09b_v7b_ce_audit_and_rebalance_results"
MERGED_DIR = DRIVE_PROJECT / "02_merged_core3_data"
CODES_DIR = DRIVE_PROJECT / "CODES"

APP_DIR = Path(__file__).resolve().parent
MODELS_OUT = APP_DIR / "models"
CONFIG_OUT = APP_DIR / "config"
DATA_OUT = APP_DIR / "data"

MODELS_OUT.mkdir(parents=True, exist_ok=True)
CONFIG_OUT.mkdir(parents=True, exist_ok=True)
DATA_OUT.mkdir(parents=True, exist_ok=True)

# 1. Copy the 4 frozen Track 2 models
required_models = [
    "v7_t2_move_lgbm.txt",
    "v7_t2_move_xgb.json",
    "v7_t2_dir_lgbm.txt",
    "v7_t2_dir_xgb.json",
]
for fname in required_models:
    src = V7_DIR / fname
    if not src.exists():
        raise FileNotFoundError(f"Could not find {src}. Check your Drive folder path.")
    shutil.copy2(src, MODELS_OUT / fname)
    print(f"[OK] Copied {fname} ({src.stat().st_size / 1024:.1f} KB)")

# 2. Copy exact configs (preserving presets inside v7b_config.json)
if (V7_DIR / "v7_config.json").exists():
    shutil.copy2(V7_DIR / "v7_config.json", CONFIG_OUT / "v7_config.json")
    print("[OK] Synced v7_config.json")

if (V7B_DIR / "v7b_config.json").exists():
    existing_v7b = json.loads((CONFIG_OUT / "v7b_config.json").read_text())
    drive_v7b = json.loads((V7B_DIR / "v7b_config.json").read_text())
    drive_v7b["presets"] = existing_v7b.get("presets", {})
    (CONFIG_OUT / "v7b_config.json").write_text(json.dumps(drive_v7b, indent=2))
    print("[OK] Synced v7b_config.json")

# 3. Extract notebook feature-engineering cells into a readable reference script
nb_path = CODES_DIR / "09_V7_ATR_Normalized_2PerDay_Swing_Engine.ipynb"
if nb_path.exists():
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = []
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") == "code":
            src_txt = "".join(cell.get("source", []))
            if any(k in src_txt for k in ["prev_5d_rng_pct", "FULL_COLS", "n50_atr14_pct", "breadth_above_twap_fr"]):
                code_cells.append(f"# === Notebook Cell {i} ===\n{src_txt}\n")
    if code_cells:
        ref_file = APP_DIR / "notebook_v7_feature_cells_reference.py"
        ref_file.write_text("\n\n".join(code_cells), encoding="utf-8")
        print(f"[OK] Extracted {len(code_cells)} feature cell(s) from V7 notebook -> {ref_file.name}")

# 4. Build a tiny last-30-trading-day warmup seed (<300 KB) if merged parquet exists
merged_pq = MERGED_DIR / "core3_nifty50_bank_vix_1min_ml_clean.parquet"
if merged_pq.exists():
    df_m = pd.read_parquet(merged_pq)
    keep_cols = [c for c in ["datetime_ist", "epoch", "trade_date", "minute_of_day",
                             "n50_open", "n50_high", "n50_low", "n50_close",
                             "bn_open", "bn_high", "bn_low", "bn_close"] if c in df_m.columns]
    if "trade_date" in df_m.columns:
        last_dates = sorted(df_m["trade_date"].astype(str).unique())[-30:]
        seed = df_m[df_m["trade_date"].astype(str).isin(last_dates)][keep_cols].copy()
        seed_out = DATA_OUT / "warmup_recent_1min.parquet"
        seed.to_parquet(seed_out, index=False)
        print(f"[OK] Saved 30-day warmup seed: {seed_out.name} ({seed_out.stat().st_size / 1024:.1f} KB)")

# 5. Zip everything into ONE GitHub-ready ZIP (~2.7 MB)
out_zip = DRIVE_PROJECT / "github_ready_nifty_v7b_streamlit.zip" if DRIVE_PROJECT.exists() else Path("github_ready_nifty_v7b_streamlit.zip")
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(APP_DIR.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            zf.write(p, arcname=p.relative_to(APP_DIR))

print(f"\nDONE! GitHub-ready ZIP created: {out_zip} ({out_zip.stat().st_size / (1024*1024):.2f} MB)")
if IN_COLAB:
    files.download(str(out_zip))
