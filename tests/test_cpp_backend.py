"""Tests for the optional C++17 OpenMP Monte Carlo backend."""

import numpy as np
import pytest

from vol_pricer.local_vol import calibrate_dupire_local_vol
from vol_pricer.mc_cpp_wrapper import CPP_AVAILABLE, price_basket_barrier_cpp
from vol_pricer.monte_carlo import BasketBarrierSpec, price_basket_barrier_mc


@pytest.mark.skipif(not CPP_AVAILABLE, reason="Optional C++ backend not compiled.")
@pytest.mark.parametrize("brownian_bridge", [False, True])
def test_cpp_matches_numpy_basket_barrier_and_is_faster(brownian_bridge):
    spot = 450.0
    strikes = np.linspace(spot * 0.85, spot * 1.15, 13)
    maturities = np.array([21, 42, 63, 126, 252], dtype=float) / 252.0
    k_mesh = strikes[None, :]
    t_mesh = maturities[:, None]
    log_m = np.log(k_mesh / (spot * np.exp(0.03 * t_mesh)))
    iv_grid = np.clip(0.20 - 0.15 * log_m + 0.25 * (log_m ** 2), 0.08, 0.80)
    lv = calibrate_dupire_local_vol(spot, strikes, maturities, iv_grid, 0.045, 0.015, smoothing_std=0.0)

    corr = np.array([[1.0, 0.65, 0.40], [0.65, 1.0, 0.50], [0.40, 0.50, 1.0]])
    spec = BasketBarrierSpec(
        spots=np.array([spot, spot, spot]),
        weights=np.array([0.40, 0.35, 0.25]),
        strike=spot,
        maturity=0.5,
        rate=0.045,
        dividend_yields=np.array([0.015, 0.015, 0.015]),
        corr_matrix=corr,
        option_type="call",
        barrier_level=spot * 1.20,
        barrier_type="up-and-out",
    )

    res_py = price_basket_barrier_mc(
        spec,
        [lv, lv, lv],
        n_paths=50_000,
        n_steps=64,
        antithetic=True,
        seed=42,
        track_correlation=False,
        brownian_bridge=brownian_bridge,
    )
    res_cpp = price_basket_barrier_cpp(
        spec,
        [lv, lv, lv],
        n_paths=50_000,
        n_steps=64,
        antithetic=True,
        seed=42,
        brownian_bridge=brownian_bridge,
    )

    combined_se = float(np.hypot(res_py.std_error, res_cpp.std_error))
    assert abs(res_py.price - res_cpp.price) < 3.5 * combined_se
    assert abs(res_py.knockout_rate - res_cpp.knockout_rate) < 0.01
    assert res_cpp.runtime_sec < res_py.runtime_sec
