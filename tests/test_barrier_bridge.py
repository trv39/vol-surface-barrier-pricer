"""Tests for analytical barrier pricing, Brownian-bridge correction, and dual correlation diagnostics."""

import numpy as np
import pytest

from vol_pricer.black_scholes import bs_price, bs_up_and_out_call
from vol_pricer.monte_carlo import BasketBarrierSpec, price_basket_barrier_mc


def test_analytical_up_and_out_limits():
    vanilla = float(bs_price(100.0, 100.0, 0.5, 0.045, 0.22, "call", 0.015))
    high_barrier = bs_up_and_out_call(100.0, 100.0, 1000.0, 0.5, 0.045, 0.22, 0.015)
    assert high_barrier == pytest.approx(vanilla, rel=1e-10, abs=1e-10)
    assert bs_up_and_out_call(120.0, 100.0, 120.0, 0.5, 0.045, 0.22, 0.015) == 0.0
    assert bs_up_and_out_call(100.0, 110.0, 105.0, 0.5, 0.045, 0.22, 0.015) == 0.0


def test_brownian_bridge_eliminates_discrete_monitoring_bias():
    exact = bs_up_and_out_call(100.0, 100.0, 120.0, 0.5, 0.045, 0.22, 0.015)
    spec = BasketBarrierSpec(
        spots=np.array([100.0]),
        weights=np.array([1.0]),
        strike=100.0,
        maturity=0.5,
        rate=0.045,
        dividend_yields=np.array([0.015]),
        corr_matrix=np.array([[1.0]]),
        option_type="call",
        barrier_level=120.0,
        barrier_type="up-and-out",
    )
    res_disc = price_basket_barrier_mc(
        spec, [0.22], n_paths=40_000, n_steps=64, antithetic=True, seed=42, brownian_bridge=False
    )
    res_bb = price_basket_barrier_mc(
        spec, [0.22], n_paths=40_000, n_steps=64, antithetic=True, seed=42, brownian_bridge=True
    )
    disc_err = abs(res_disc.price - exact)
    bb_err = abs(res_bb.price - exact)
    assert bb_err < 3.5 * res_bb.std_error
    assert bb_err * 5.0 < disc_err
    assert res_bb.knockout_rate > res_disc.knockout_rate


def test_dual_correlation_separates_driver_vs_local_vol_attenuation():
    corr = np.array([[1.0, 0.65, 0.40], [0.65, 1.0, 0.50], [0.40, 0.50, 1.0]])
    spec = BasketBarrierSpec(
        spots=np.array([100.0, 100.0, 100.0]),
        weights=np.array([0.4, 0.35, 0.25]),
        strike=100.0,
        maturity=0.5,
        rate=0.045,
        dividend_yields=np.array([0.015, 0.015, 0.015]),
        corr_matrix=corr,
        option_type="call",
        barrier_level=120.0,
        barrier_type="up-and-out",
    )
    steep_lv = lambda s, t: np.clip(0.18 - 0.55 * np.log(np.clip(s / 100.0, 0.7, 1.3)), 0.06, 0.75)
    res = price_basket_barrier_mc(
        spec, [steep_lv] * 3, n_paths=20_000, n_steps=32, antithetic=True, seed=42, brownian_bridge=True
    )
    assert res.max_driver_corr_error is not None
    assert res.max_corr_error is not None
    assert res.max_driver_corr_error < 0.005
    assert res.max_corr_error > res.max_driver_corr_error
