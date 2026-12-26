"""Reproducible Kaggle training script for the 14-year SPY options XGBoost surface model."""

from __future__ import annotations

import gc
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

USE_COLS = [
    "[QUOTE_DATE]",
    "[EXPIRE_DATE]",
    "[UNDERLYING_LAST]",
    "[DTE]",
    "[STRIKE]",
    "[C_BID]",
    "[C_ASK]",
    "[C_IV]",
    "[P_BID]",
    "[P_ASK]",
    "[P_IV]",
]
NUM_COLS = [
    "[UNDERLYING_LAST]",
    "[DTE]",
    "[STRIKE]",
    "[C_BID]",
    "[C_ASK]",
    "[C_IV]",
    "[P_BID]",
    "[P_ASK]",
    "[P_IV]",
]
FEATURE_COLS = [
    "moneyness",
    "log_moneyness",
    "time_to_expiry",
    "sqrt_t",
    "is_call",
    "prev_atm_iv_30d",
    "rv_20d",
]
TARGET_COL = "implied_vol"


def main() -> None:
    t_start = time.perf_counter()
    paths = sorted(glob.glob("/kaggle/input/**/spy_eod_*.parquet", recursive=True))
    if not paths:
        raise FileNotFoundError("No spy_eod_*.parquet files found under /kaggle/input/.")

    cleaned_chunks = []
    daily_spot_frames = []
    raw_total = 0

    for fp in paths:
        raw = pd.read_parquet(fp, columns=USE_COLS)
        raw_total += len(raw)
        for col in NUM_COLS:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")
        raw["quote_date"] = raw["[QUOTE_DATE]"].astype(str).str.strip()
        raw["expiry_date"] = raw["[EXPIRE_DATE]"].astype(str).str.strip()

        spot_day = (
            raw[["quote_date", "[UNDERLYING_LAST]"]]
            .dropna()
            .groupby("quote_date", as_index=False)["[UNDERLYING_LAST]"]
            .median()
            .rename(columns={"[UNDERLYING_LAST]": "spot"})
        )
        daily_spot_frames.append(spot_day)

        spot = raw["[UNDERLYING_LAST]"]
        strike = raw["[STRIKE]"]
        dte = raw["[DTE]"]
        moneyness = strike / spot
        base_mask = (
            (spot > 0.0)
            & (strike > 0.0)
            & (dte >= 7.0)
            & (dte <= 365.0)
            & (moneyness >= 0.80)
            & (moneyness <= 1.20)
        )
        sub = raw.loc[base_mask]
        is_call = (sub["[STRIKE]"] >= sub["[UNDERLYING_LAST]"]).to_numpy()

        bid = np.where(is_call, sub["[C_BID]"].to_numpy(), sub["[P_BID]"].to_numpy())
        ask = np.where(is_call, sub["[C_ASK]"].to_numpy(), sub["[P_ASK]"].to_numpy())
        iv = np.where(is_call, sub["[C_IV]"].to_numpy(), sub["[P_IV]"].to_numpy())
        mid = 0.5 * (bid + ask)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel_spread = np.where(mid > 0.0, (ask - bid) / mid, np.inf)

        liquid_mask = (
            np.isfinite(iv)
            & (iv >= 0.03)
            & (iv <= 1.50)
            & np.isfinite(bid)
            & np.isfinite(ask)
            & (bid > 0.05)
            & (ask >= bid)
            & (rel_spread <= 0.25)
        )

        clean = pd.DataFrame(
            {
                "quote_date": sub["quote_date"].to_numpy()[liquid_mask],
                "expiry_date": sub["expiry_date"].to_numpy()[liquid_mask],
                "spot": sub["[UNDERLYING_LAST]"].to_numpy(dtype=np.float32)[liquid_mask],
                "strike": sub["[STRIKE]"].to_numpy(dtype=np.float32)[liquid_mask],
                "dte": sub["[DTE]"].to_numpy(dtype=np.float32)[liquid_mask],
                "is_call": is_call[liquid_mask].astype(np.int8),
                "market_price": mid[liquid_mask].astype(np.float32),
                "implied_vol": iv[liquid_mask].astype(np.float32),
            }
        )
        cleaned_chunks.append(clean)
        del raw, sub
        gc.collect()

    df = pd.concat(cleaned_chunks, ignore_index=True)
    del cleaned_chunks
    gc.collect()

    df = df.drop_duplicates(
        subset=["quote_date", "expiry_date", "strike", "is_call"], keep="last"
    ).reset_index(drop=True)

    df["time_to_expiry"] = (df["dte"] / 365.0).astype(np.float32)
    df["sqrt_t"] = np.sqrt(df["time_to_expiry"]).astype(np.float32)
    df["moneyness"] = (df["strike"] / df["spot"]).astype(np.float32)
    df["log_moneyness"] = np.log(df["moneyness"]).astype(np.float32)

    daily_spot = (
        pd.concat(daily_spot_frames, ignore_index=True)
        .groupby("quote_date", as_index=False)["spot"]
        .median()
        .sort_values("quote_date")
        .reset_index(drop=True)
    )
    daily_spot["log_ret"] = np.log(daily_spot["spot"] / daily_spot["spot"].shift(1))
    daily_spot["rv_20d"] = (
        daily_spot["log_ret"].rolling(20, min_periods=10).std() * np.sqrt(252.0)
    ).shift(1)

    atm_mask = (
        (df["moneyness"] >= 0.97)
        & (df["moneyness"] <= 1.03)
        & (df["dte"] >= 20.0)
        & (df["dte"] <= 45.0)
    )
    daily_atm = (
        df.loc[atm_mask]
        .groupby("quote_date", as_index=False)["implied_vol"]
        .median()
        .rename(columns={"implied_vol": "atm_iv_30d"})
    )
    daily = (
        daily_spot.merge(daily_atm, on="quote_date", how="left")
        .sort_values("quote_date")
        .reset_index(drop=True)
    )
    daily["atm_iv_30d"] = daily["atm_iv_30d"].ffill()
    daily["prev_atm_iv_30d"] = daily["atm_iv_30d"].shift(1)

    regime = daily[["quote_date", "prev_atm_iv_30d", "rv_20d"]].dropna().reset_index(drop=True)
    df = df.merge(regime, on="quote_date", how="inner")
    df["prev_atm_iv_30d"] = df["prev_atm_iv_30d"].astype(np.float32)
    df["rv_20d"] = df["rv_20d"].astype(np.float32)

    cache_path = Path("/kaggle/working/spy_options_clean.parquet")
    df.to_parquet(cache_path, index=False)

    train_df = df.loc[df["quote_date"] <= "2020-12-31"]
    val_df = df.loc[(df["quote_date"] >= "2021-01-01") & (df["quote_date"] <= "2022-06-30")]
    test_df = df.loc[df["quote_date"] >= "2022-07-01"]

    train_dates = set(train_df["quote_date"].unique())
    val_dates = set(val_df["quote_date"].unique())
    test_dates = set(test_df["quote_date"].unique())
    assert train_dates.isdisjoint(val_dates) and train_dates.isdisjoint(test_dates) and val_dates.isdisjoint(test_dates)
    assert max(train_dates) < min(val_dates) and max(val_dates) < min(test_dates)

    xgb_params = {
        "n_estimators": 600,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
        "tree_method": "hist",
        "early_stopping_rounds": 40,
        "random_state": 42,
        "n_jobs": 4,
    }
    model = XGBRegressor(**xgb_params)
    t_train = time.perf_counter()
    model.fit(
        train_df[FEATURE_COLS].to_numpy(dtype=np.float32),
        train_df[TARGET_COL].to_numpy(dtype=np.float32),
        eval_set=[
            (
                val_df[FEATURE_COLS].to_numpy(dtype=np.float32),
                val_df[TARGET_COL].to_numpy(dtype=np.float32),
            )
        ],
        verbose=False,
    )
    train_sec = time.perf_counter() - t_train

    def eval_split(frame: pd.DataFrame) -> dict[str, float]:
        y_true = frame[TARGET_COL].to_numpy(dtype=np.float64)
        y_pred = np.clip(model.predict(frame[FEATURE_COLS].to_numpy(dtype=np.float32)), 0.01, 3.0)
        err = y_pred - y_true
        return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err)))}

    base_err = test_df["prev_atm_iv_30d"].to_numpy(dtype=np.float64) - test_df[TARGET_COL].to_numpy(dtype=np.float64)
    latest_row = test_df.sort_values("quote_date").iloc[-1]
    latest_context = {
        "quote_date": str(latest_row["quote_date"]),
        "spot": float(latest_row["spot"]),
        "prev_atm_iv_30d": float(latest_row["prev_atm_iv_30d"]),
        "rv_20d": float(latest_row["rv_20d"]),
    }

    metrics = {
        "dataset": "dudesurfin/spy-options-eod-volatility-surface-2010-2023",
        "raw_rows_total": int(raw_total),
        "clean_rows_total": int(len(df)),
        "n_trading_days": int(df["quote_date"].nunique()),
        "best_iteration": int(getattr(model, "best_iteration", xgb_params["n_estimators"])),
        "train_sec": round(train_sec, 2),
        "total_sec": round(time.perf_counter() - t_start, 2),
        "metrics": {
            "train": eval_split(train_df),
            "val": eval_split(val_df),
            "test": eval_split(test_df),
            "baseline_prev_atm_test": {
                "rmse": float(np.sqrt(np.mean(base_err ** 2))),
                "mae": float(np.mean(np.abs(base_err))),
            },
        },
        "latest_test_context": latest_context,
    }

    model_path = Path("/kaggle/working/spy_vol_surface_xgb.json")
    meta_path = Path("/kaggle/working/spy_vol_surface_xgb.meta.json")
    model.save_model(str(model_path))
    meta_path.write_text(
        json.dumps(
            {
                "feature_cols": FEATURE_COLS,
                "xgb_params": xgb_params,
                "model_file": model_path.name,
                "extra": metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
