"""Train, evaluate, check static arbitrage, and export an XGBoost volatility surface model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vol_pricer.data_pipeline import inspect_schema, split_train_val_test_by_date
from vol_pricer.vol_surface import VolSurfaceModel, check_static_arbitrage, plot_vol_surface


def main() -> None:
    parser = argparse.ArgumentParser(description="Train XGBoost implied volatility surface model.")
    parser.add_argument("--data", type=str, default="data/processed/synthetic_options.csv")
    parser.add_argument("--model-out", type=str, default="models/vol_surface_xgb.json")
    parser.add_argument("--plot-out", type=str, default="data/cache/vol_surface.png")
    args = parser.parse_args()

    data_path = Path(args.data)
    df = pd.read_parquet(data_path) if data_path.suffix.lower() == ".parquet" else pd.read_csv(data_path)
    inspect_schema(df, source_name=str(data_path), verbose=True)

    train_df, val_df, test_df = split_train_val_test_by_date(df)
    model = VolSurfaceModel()
    fit_metrics = model.fit(train_df, val_df=val_df)
    test_metrics = model.evaluate(test_df)

    latest_row = test_df.iloc[-1]
    spot = float(latest_row["spot"])
    rate = float(latest_row["rate"])
    div_y = float(latest_row["dividend_yield"])

    strikes = np.linspace(spot * 0.85, spot * 1.15, 13)
    maturities = np.array([21, 42, 63, 126, 252], dtype=float) / 252.0
    iv_grid = model.predict_surface_grid(spot, strikes, maturities, rate, div_y, option_type="call")
    arb_report = check_static_arbitrage(spot, strikes, maturities, iv_grid, rate, div_y)

    all_metrics = {
        "train": fit_metrics["train"],
        "val": fit_metrics["val"],
        "test": test_metrics,
        "static_arbitrage": arb_report,
        "n_rows": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
    }

    m_path, meta_path = model.save(args.model_out, extra_metadata=all_metrics)
    plot_path = plot_vol_surface(strikes, maturities, iv_grid, spot, args.plot_out)

    print("Evaluation summary:")
    print(json.dumps(all_metrics, indent=2))
    print(f"Saved model to {m_path} and metadata to {meta_path}")
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()
