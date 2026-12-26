"""Unit tests for schema inspection, synthetic generation, and leak-free splits."""

import numpy as np
import pandas as pd
import pytest

from vol_pricer.data_pipeline import (
    assert_no_leakage,
    cache_dataframe,
    generate_synthetic_options_chain,
    inspect_schema,
    split_train_val_test_by_date,
)


def test_inspect_schema_detects_nulls_and_empty_strings():
    df = pd.DataFrame({"price": [1.0, np.nan, 3.0, 4.0], "symbol": ["SPX", "", "  ", "SPX"]})
    report = inspect_schema(df, source_name="unit_test", verbose=False)
    assert report["rows"] == 4
    assert report["null_or_empty_rates"]["price"] == pytest.approx(0.25)
    assert report["null_or_empty_rates"]["symbol"] == pytest.approx(0.50)
    assert report["sample_row"]["symbol"] == "SPX"


def test_synthetic_chain_features_and_dedup_split(tmp_path):
    df = generate_synthetic_options_chain(n_dates=6, seed=42)
    assert len(df) > 400
    assert (df["data_source"] == "synthetic").all()
    assert df["implied_vol"].notna().all()
    assert df["delta"].notna().all()

    dup_df = pd.concat([df, df.iloc[:10]], ignore_index=True)
    train_df, val_df, test_df = split_train_val_test_by_date(dup_df)
    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    assert_no_leakage(train_df, val_df, test_df)

    out_file = cache_dataframe(df, tmp_path / "cached.csv")
    assert out_file.exists()


def test_assert_no_leakage_catches_overlap():
    df = generate_synthetic_options_chain(n_dates=6, seed=7)
    train_df, val_df, test_df = split_train_val_test_by_date(df)
    leaked_val = pd.concat([val_df, train_df.iloc[:1]], ignore_index=True)
    with pytest.raises(AssertionError):
        assert_no_leakage(train_df, leaked_val, test_df)
