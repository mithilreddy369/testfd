"""
V7b Track 2 Decoupled Inference Engine (Move + Direction LGBM/XGB Ensemble).
Uses exact calibration (T, b) and OOF-locked CE/PE rolling 20-day quantiles
from `config/v7_config.json` and `config/v7b_config.json`.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
CONFIG_DIR = BASE_DIR / "config"

REQUIRED_MODEL_FILES = [
    "v7_t2_move_lgbm.txt",
    "v7_t2_move_xgb.json",
    "v7_t2_dir_lgbm.txt",
    "v7_t2_dir_xgb.json",
]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def apply_temp_bias_calibration(probs: np.ndarray, T: float, b: float) -> np.ndarray:
    """Apply recovered Platt/Temperature scaling from v7b_config.json."""
    return _sigmoid(_logit(probs) / float(T) + float(b))


def load_configs() -> Tuple[dict, dict, dict]:
    v7_cfg = json.loads((CONFIG_DIR / "v7_config.json").read_text())
    v7b_cfg = json.loads((CONFIG_DIR / "v7b_config.json").read_text())
    sym_cfg = json.loads((CONFIG_DIR / "symbols.json").read_text())
    return v7_cfg, v7b_cfg, sym_cfg


def check_models_available(models_dir: Path = MODELS_DIR) -> Tuple[bool, list]:
    missing = [f for f in REQUIRED_MODEL_FILES if not (models_dir / f).exists()]
    return len(missing) == 0, missing


class Track2Ensemble:
    """Loads the 4 frozen V7b Track 2 models and scores 5-minute feature matrices."""

    def __init__(self, models_dir: Path = MODELS_DIR):
        import lightgbm as lgb
        import xgboost as xgb

        self.models_dir = Path(models_dir)
        ok, missing = check_models_available(self.models_dir)
        if not ok:
            raise FileNotFoundError(f"Missing model files in {self.models_dir}: {missing}")

        self.v7_cfg, self.v7b_cfg, _ = load_configs()

        self.move_lgb = lgb.Booster(model_file=str(self.models_dir / "v7_t2_move_lgbm.txt"))
        self.dir_lgb = lgb.Booster(model_file=str(self.models_dir / "v7_t2_dir_lgbm.txt"))

        self.move_xgb = xgb.Booster()
        self.move_xgb.load_model(str(self.models_dir / "v7_t2_move_xgb.json"))

        self.dir_xgb = xgb.Booster()
        self.dir_xgb.load_model(str(self.models_dir / "v7_t2_dir_xgb.json"))

        self.n_expected_features = int(self.v7_cfg.get("n_full_features", 175))

    def predict_frame(self, X_df: pd.DataFrame) -> pd.DataFrame:
        import xgboost as xgb

        X_mat = X_df.to_numpy(dtype=np.float32, copy=False)
        if X_mat.shape[1] != self.n_expected_features:
            raise ValueError(
                f"Expected {self.n_expected_features} features, got {X_mat.shape[1]}."
            )

        dmat = xgb.DMatrix(X_mat)

        p_move_lgb = np.asarray(self.move_lgb.predict(X_mat), dtype=np.float64)
        p_move_xgb = np.asarray(self.move_xgb.predict(dmat), dtype=np.float64)
        p_move_raw = 0.5 * (p_move_lgb + p_move_xgb)

        p_dir_lgb = np.asarray(self.dir_lgb.predict(X_mat), dtype=np.float64)
        p_dir_xgb = np.asarray(self.dir_xgb.predict(dmat), dtype=np.float64)
        p_dir_raw = 0.5 * (p_dir_lgb + p_dir_xgb)

        cal = self.v7b_cfg["calibration_recovered"]
        p_move = apply_temp_bias_calibration(p_move_raw, cal["move"]["T"], cal["move"]["b"])
        p_dir = apply_temp_bias_calibration(p_dir_raw, cal["dir"]["T"], cal["dir"]["b"])

        p_bo = p_move * p_dir
        p_bd = p_move * (1.0 - p_dir)
        edge_ce = p_bo - p_bd
        edge_pe = p_bd - p_bo

        return pd.DataFrame(
            {
                "p_move": p_move,
                "p_dir": p_dir,
                "p_bo": p_bo,
                "p_bd": p_bd,
                "edge_ce": edge_ce,
                "edge_pe": edge_pe,
                "abs_edge": np.abs(edge_ce),
            },
            index=X_df.index,
        )


def compute_rolling_thresholds(
    bars_5m: pd.DataFrame,
    preds: pd.DataFrame,
    q_ce: Optional[float],
    q_pe: Optional[float],
    rolling_days: int = 20,
    pe_start_hhmm: Optional[str] = "09:50",
) -> Tuple[float, float, int]:
    """
    Compute causal prior-20-trading-day CE and PE edge thresholds (strictly using prior days,
    zero look-ahead into today's bars).
    """
    df = pd.concat([bars_5m[["trade_date", "datetime_ist", "bar_idx"]], preds], axis=1)
    unique_dates = sorted(df["trade_date"].unique())
    if len(unique_dates) <= 1:
        hist = df
        n_hist_days = len(unique_dates)
    else:
        prior_dates = unique_dates[-(rolling_days + 1):-1]
        hist = df[df["trade_date"].isin(prior_dates)]
        n_hist_days = len(prior_dates)

    # CE threshold on positive CE edge bars (p_bo > p_bd)
    ce_pool = hist.loc[hist["edge_ce"] > 0, "edge_ce"].to_numpy()
    if q_ce is None or len(ce_pool) == 0:
        tau_ce = 999.0
    else:
        tau_ce = float(np.quantile(ce_pool, np.clip(q_ce, 0.0, 1.0)))

    # PE threshold on positive PE edge bars (p_bd > p_bo) inside PE time window
    pe_mask = hist["edge_pe"] > 0
    if pe_start_hhmm:
        hh, mm = map(int, pe_start_hhmm.split(":"))
        pe_start_min = (hh - 9) * 60 + (mm - 15)
        pe_bar_min = hist["bar_idx"] * 5
        pe_mask = pe_mask & (pe_bar_min >= pe_start_min)
    pe_pool = hist.loc[pe_mask, "edge_pe"].to_numpy()
    if q_pe is None or len(pe_pool) == 0:
        tau_pe = 999.0
    else:
        tau_pe = float(np.quantile(pe_pool, np.clip(q_pe, 0.0, 1.0)))

    return tau_ce, tau_pe, n_hist_days


def compute_atr_barriers(atr14_pct: float, v7_cfg: dict) -> Tuple[float, float]:
    """V7b ATR triple-barrier stop & target percentages."""
    tb = v7_cfg["atr_triple_barrier"]
    stop_pct = float(np.clip(tb["mult"] * float(atr14_pct), tb["stop_min"], tb["stop_max"]))
    target_pct = float(tb["rr"] * stop_pct)
    return stop_pct, target_pct
