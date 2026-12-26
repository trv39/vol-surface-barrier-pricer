"""CLI to generate, inspect, and cache a reproducible synthetic options chain."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vol_pricer.data_pipeline import (
    cache_dataframe,
    generate_synthetic_options_chain,
    inspect_schema,
    split_train_val_test_by_date,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic options chain dataset.")
    parser.add_argument("--n-dates", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/processed/synthetic_options.csv")
    args = parser.parse_args()

    df = generate_synthetic_options_chain(n_dates=args.n_dates, seed=args.seed)
    inspect_schema(df, source_name="synthetic_options_chain", verbose=True)
    train_df, val_df, test_df = split_train_val_test_by_date(df)
    print(f"Chronological splits (leakage-checked): train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    out_path = cache_dataframe(df, args.out)
    print(f"Cached dataset to {out_path}")


if __name__ == "__main__":
    main()
