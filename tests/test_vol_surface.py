"""Unit tests for XGBoost volatility surface training, portable I/O, and static arbitrage checks."""

import numpy as np
import pytest

from vol_pricer.data_pipeline import generate_synthetic_options_chain, split_train_val_test_by_date
from vol_pricer.vol_surface import VolSurfaceModel, check_static_arbitrage, plot_vol_surface


def test_vol_surface_rejects_leaky_features():
    with pytest.raises(ValueError, match="target-leaky"):
        VolSurfaceModel(feature_cols=("moneyness", "delta"))


def test_vol_surface_fit_portable_save_load_and_plot(tmp_path):
    df = generate_synthetic_options_chain(n_dates=12, seed=42)
    train_df, val_df, test_df = split_train_val_test_by_date(df)

    model = VolSurfaceModel(xgb_params={"n_estimators": 80, "max_depth": 4, "n_jobs": 2})
    fit_metrics = model.fit(train_df, val_df=val_df, early_stopping_rounds=15)
    test_metrics = model.evaluate(test_df)

    assert fit_metrics["train"]["rmse"] < 0.05
    assert test_metrics["rmse"] < 0.05

    model_file = tmp_path / "xgb_vol.json"
    saved_model, saved_meta = model.save(model_file, extra_metadata={"test_rmse": test_metrics["rmse"]})
    assert saved_model.exists()
    assert saved_meta.exists()

    reloaded = VolSurfaceModel.load(model_file)
    preds_before = model.predict(test_df)
    preds_after = reloaded.predict(test_df)
    np.testing.assert_allclose(preds_before, preds_after, rtol=1e-6, atol=1e-6)

    spot = float(test_df["spot"].iloc[-1])
    strikes = np.linspace(spot * 0.85, spot * 1.15, 9)
    maturities = np.array([0.1, 0.25, 0.5, 1.0])
    iv_grid = reloaded.predict_surface_grid(spot, strikes, maturities, rate=0.045, dividend_yield=0.015)
    assert iv_grid.shape == (4, 9)

    plot_path = plot_vol_surface(strikes, maturities, iv_grid, spot, tmp_path / "surface.png")
    assert plot_path.exists()
    assert plot_path.stat().st_size > 1000


def test_static_arbitrage_checks_flat_and_injected_violations():
    strikes = np.linspace(80.0, 120.0, 9)
    maturities = np.array([0.1, 0.25, 0.5, 1.0])
    flat_iv = np.full((len(maturities), len(strikes)), 0.20)

    clean = check_static_arbitrage(100.0, strikes, maturities, flat_iv, rate=0.03, dividend_yield=0.01)
    assert clean["total_violations"] == 0

    bad_butterfly = flat_iv.copy()
    bad_butterfly[1, 4] = 0.05
    bf_res = check_static_arbitrage(100.0, strikes, maturities, bad_butterfly, rate=0.03, dividend_yield=0.01)
    assert bf_res["butterfly_violations"] > 0

    bad_calendar = flat_iv.copy()
    bad_calendar[2, :] = 0.05
    cal_res = check_static_arbitrage(100.0, strikes, maturities, bad_calendar, rate=0.03, dividend_yield=0.01)
    assert cal_res["calendar_violations"] > 0
