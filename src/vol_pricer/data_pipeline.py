"""Schema inspection, synthetic options chain generation, feature prep, and leak-free splits."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from vol_pricer.black_scholes import bs_greeks, bs_price, implied_volatility_array

CANONICAL_REQUIRED_COLS = (
    "quote_date",
    "expiry_date",
    "option_type",
    "spot",
    "strike",
    "time_to_expiry",
    "rate",
    "dividend_yield",
    "market_price",
)

DEDUP_KEY_COLS = ("quote_date", "expiry_date", "strike", "option_type")


def inspect_schema(df: pd.DataFrame, source_name: str = "dataset", verbose: bool = True) -> dict:
    """Summarize column names, dtypes, null/empty rates, and one sample row."""
    n_rows = len(df)
    null_or_empty_rates: dict[str, float] = {}
    for col in df.columns:
        series = df[col]
        is_missing = series.isna()
        if pd.api.types.is_string_dtype(series) or series.dtype == object:
            is_empty = series.astype(str).str.strip().eq("") & (~is_missing)
            missing_count = int((is_missing | is_empty).sum())
        else:
            missing_count = int(is_missing.sum())
        null_or_empty_rates[col] = (missing_count / n_rows) if n_rows > 0 else 0.0

    sample_row = df.iloc[0].to_dict() if n_rows > 0 else {}
    summary = {
        "source_name": source_name,
        "rows": n_rows,
        "columns": list(df.columns),
        "dtypes": {col: str(df[col].dtype) for col in df.columns},
        "null_or_empty_rates": null_or_empty_rates,
        "sample_row": sample_row,
    }

    if verbose:
        print(f"Schema report for {source_name} ({n_rows} rows, {len(df.columns)} columns):")
        for col in df.columns:
            rate_pct = null_or_empty_rates[col] * 100.0
            print(f"  {col} ({summary['dtypes'][col]}): null/empty={rate_pct:.2f}%")
        print(f"Sample row: {sample_row}")

    return summary


def enrich_options_features(df: pd.DataFrame, recompute_iv: bool = True) -> pd.DataFrame:
    """Validate canonical columns, compute implied vol (if needed), moneyness, and BS Greeks."""
    missing = [c for c in CANONICAL_REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required canonical columns: {missing}")

    out = df.copy()
    out["quote_date"] = pd.to_datetime(out["quote_date"]).dt.strftime("%Y-%m-%d")
    out["expiry_date"] = pd.to_datetime(out["expiry_date"]).dt.strftime("%Y-%m-%d")
    out["option_type"] = out["option_type"].astype(str).str.strip().str.lower()
    out["option_type"] = out["option_type"].replace({"c": "call", "p": "put"})

    valid_mask = (
        out["option_type"].isin(["call", "put"])
        & (out["spot"] > 0.0)
        & (out["strike"] > 0.0)
        & (out["time_to_expiry"] > 0.0)
        & (out["market_price"] > 0.0)
    )
    out = out.loc[valid_mask].reset_index(drop=True)

    if recompute_iv or "implied_vol" not in out.columns:
        out["implied_vol"] = implied_volatility_array(
            market_prices=out["market_price"].to_numpy(),
            spots=out["spot"].to_numpy(),
            strikes=out["strike"].to_numpy(),
            times_to_expiry=out["time_to_expiry"].to_numpy(),
            rates=out["rate"].to_numpy(),
            option_types=out["option_type"].to_numpy(),
            dividend_yields=out["dividend_yield"].to_numpy(),
        )

    out = out.loc[
        np.isfinite(out["implied_vol"])
        & (out["implied_vol"] > 0.01)
        & (out["implied_vol"] < 3.0)
    ].reset_index(drop=True)

    forward = out["spot"] * np.exp((out["rate"] - out["dividend_yield"]) * out["time_to_expiry"])
    out["moneyness"] = out["strike"] / out["spot"]
    out["log_moneyness"] = np.log(out["strike"] / forward)
    out["sqrt_t"] = np.sqrt(out["time_to_expiry"])
    out["is_call"] = (out["option_type"] == "call").astype(int)

    for opt in ("call", "put"):
        mask = out["option_type"] == opt
        if mask.any():
            greeks = bs_greeks(
                spot=out.loc[mask, "spot"].to_numpy(),
                strike=out.loc[mask, "strike"].to_numpy(),
                time_to_expiry=out.loc[mask, "time_to_expiry"].to_numpy(),
                rate=out.loc[mask, "rate"].to_numpy(),
                sigma=out.loc[mask, "implied_vol"].to_numpy(),
                option_type=opt,
                dividend_yield=out.loc[mask, "dividend_yield"].to_numpy(),
            )
            out.loc[mask, "delta"] = greeks["delta"]
            out.loc[mask, "gamma"] = greeks["gamma"]
            out.loc[mask, "vega"] = greeks["vega"]
            out.loc[mask, "theta"] = greeks["theta"]

    return out


def generate_synthetic_options_chain(
    n_dates: int = 24,
    seed: int = 42,
    start_date: str = "2024-01-02",
    price_noise_std: float = 0.002,
) -> pd.DataFrame:
    """Generate a reproducible synthetic equity index options chain with vol smile and term structure."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=n_dates)
    maturities_days = np.array([21, 42, 63, 126, 252], dtype=int)
    moneyness_grid = np.array([0.85, 0.90, 0.95, 0.98, 1.00, 1.02, 1.05, 1.10, 1.15])

    spot = 450.0
    atm_level = 0.19
    rate = 0.045
    dividend_yield = 0.015

    records: list[dict] = []
    for dt in dates:
        spot *= float(np.exp(rng.normal(0.0002, 0.01)))
        atm_level = float(
            np.clip(atm_level + 0.15 * (0.19 - atm_level) + rng.normal(0.0, 0.008), 0.11, 0.40)
        )
        skew_regime = float(rng.normal(-0.22, 0.02))
        curv_regime = float(rng.normal(0.35, 0.03))

        for dte in maturities_days:
            t_yr = float(dte) / 252.0
            expiry = dt + pd.Timedelta(days=int(round(dte * 365.0 / 252.0)))
            forward = spot * np.exp((rate - dividend_yield) * t_yr)

            for m in moneyness_grid:
                strike = round(spot * float(m), 2)
                log_m = float(np.log(strike / forward))
                term_adj = 0.025 * (1.0 - np.exp(-1.5 * t_yr))
                skew_term = (skew_regime / np.sqrt(max(t_yr, 0.05))) * 0.25 * log_m
                curv_term = curv_regime * (log_m ** 2)
                true_iv = float(np.clip(atm_level + term_adj + skew_term + curv_term, 0.07, 1.20))

                for opt in ("call", "put"):
                    theo_price = float(bs_price(spot, strike, t_yr, rate, true_iv, opt, dividend_yield))
                    noisy_price = theo_price * float(np.exp(rng.normal(0.0, price_noise_std)))
                    if noisy_price <= 1e-4:
                        continue
                    records.append(
                        {
                            "quote_date": dt.strftime("%Y-%m-%d"),
                            "expiry_date": expiry.strftime("%Y-%m-%d"),
                            "option_type": opt,
                            "spot": round(spot, 4),
                            "strike": strike,
                            "time_to_expiry": t_yr,
                            "rate": rate,
                            "dividend_yield": dividend_yield,
                            "market_price": round(noisy_price, 6),
                            "true_iv_synthetic": true_iv,
                            "data_source": "synthetic",
                        }
                    )

    raw_df = pd.DataFrame(records)
    return enrich_options_features(raw_df, recompute_iv=True)


def split_train_val_test_by_date(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    date_col: str = "quote_date",
    dedup_keys: tuple[str, ...] = DEDUP_KEY_COLS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deduplicate contracts and split chronologically by quote_date to prevent data leakage."""
    if not (0.0 < train_frac < 1.0) or not (0.0 < val_frac < 1.0) or (train_frac + val_frac >= 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to less than 1.0.")

    deduped = df.drop_duplicates(subset=list(dedup_keys), keep="last").copy()
    unique_dates = sorted(deduped[date_col].unique())
    n_dates = len(unique_dates)
    if n_dates < 3:
        raise ValueError(f"Need at least 3 distinct quote dates for train/val/test split, got {n_dates}.")

    train_end = max(1, int(round(n_dates * train_frac)))
    val_end = max(train_end + 1, int(round(n_dates * (train_frac + val_frac))))
    if val_end >= n_dates:
        val_end = n_dates - 1
        train_end = min(train_end, val_end - 1)

    train_dates = set(unique_dates[:train_end])
    val_dates = set(unique_dates[train_end:val_end])
    test_dates = set(unique_dates[val_end:])

    train_df = deduped.loc[deduped[date_col].isin(train_dates)].reset_index(drop=True)
    val_df = deduped.loc[deduped[date_col].isin(val_dates)].reset_index(drop=True)
    test_df = deduped.loc[deduped[date_col].isin(test_dates)].reset_index(drop=True)
    assert_no_leakage(train_df, val_df, test_df, date_col=date_col, dedup_keys=dedup_keys)
    return train_df, val_df, test_df


def assert_no_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    date_col: str = "quote_date",
    dedup_keys: tuple[str, ...] = DEDUP_KEY_COLS,
) -> None:
    """Verify strict chronological ordering and zero date or contract overlap across splits."""
    train_dates = set(train_df[date_col].unique())
    val_dates = set(val_df[date_col].unique())
    test_dates = set(test_df[date_col].unique())

    if (train_dates & val_dates) or (train_dates & test_dates) or (val_dates & test_dates):
        raise AssertionError("Quote date overlap detected across train/val/test splits.")

    if not (max(train_dates) < min(val_dates) and max(val_dates) < min(test_dates)):
        raise AssertionError("Splits are not strictly chronological.")

    train_keys = set(train_df[list(dedup_keys)].itertuples(index=False, name=None))
    val_keys = set(val_df[list(dedup_keys)].itertuples(index=False, name=None))
    test_keys = set(test_df[list(dedup_keys)].itertuples(index=False, name=None))

    if (train_keys & val_keys) or (train_keys & test_keys) or (val_keys & test_keys):
        raise AssertionError("Duplicate contract keys detected across train/val/test splits.")


def cache_dataframe(df: pd.DataFrame, path: str | Path) -> Path:
    """Cache DataFrame to disk (CSV or Parquet based on suffix)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".parquet":
        df.to_parquet(out_path, index=False)
    else:
        df.to_csv(out_path, index=False)
    return out_path
