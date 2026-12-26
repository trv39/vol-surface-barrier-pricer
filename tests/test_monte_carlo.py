"""Unit tests for multi-asset Cholesky Monte Carlo barrier option pricer."""

import numpy as np
import pytest

from vol_pricer.black_scholes import bs_price
from vol_pricer.local_vol import calibrate_dupire_local_vol
from vol_pricer.monte_carlo import (
    BasketBarrierSpec,
    cholesky_factor,
    price_basket_barrier_mc,
    price_basket_barrier_naive,
)


def test_single_asset_european_matches_bs_and_antithetic_reduces_se():
    s0, k0, t0, r0, q0, vol0 = 100.0, 100.0, 0.5, 0.04, 0.01, 0.22
    bs_exact = float(bs_price(s0, k0, t0, r0, vol0, "call", q0))

    spec = BasketBarrierSpec(
        spots=np.array([s0]),
        weights=np.array([1.0]),
        strike=k0,
        maturity=t0,
        rate=r0,
        dividend_yields=np.array([q0]),
        corr_matrix=np.array([[1.0]]),
        option_type="call",
        barrier_level=None,
        barrier_type="none",
    )
    res_std = price_basket_barrier_mc(spec, [vol0], n_paths=12_000, n_steps=32, antithetic=False, seed=42)
    res_anti = price_basket_barrier_mc(spec, [vol0], n_paths=12_000, n_steps=32, antithetic=True, seed=42)

    assert abs(res_anti.price - bs_exact) < 3.0 * res_anti.std_error + 0.05
    assert res_anti.std_error < res_std.std_error


def test_multi_asset_correlation_preservation_and_knockout_bound():
    corr = np.array(
        [
            [1.0, 0.65, 0.35],
            [0.65, 1.0, 0.50],
            [0.35, 0.50, 1.0],
        ]
    )
    spec_ko = BasketBarrierSpec(
        spots=np.array([100.0, 100.0, 100.0]),
        weights=np.array([0.4, 0.35, 0.25]),
        strike=100.0,
        maturity=0.5,
        rate=0.045,
        dividend_yields=np.array([0.015, 0.01, 0.02]),
        corr_matrix=corr,
        option_type="call",
        barrier_level=120.0,
        barrier_type="up-and-out",
    )
    spec_van = BasketBarrierSpec(
        spots=spec_ko.spots,
        weights=spec_ko.weights,
        strike=spec_ko.strike,
        maturity=spec_ko.maturity,
        rate=spec_ko.rate,
        dividend_yields=spec_ko.dividend_yields,
        corr_matrix=corr,
        option_type="call",
        barrier_level=None,
        barrier_type="none",
    )
    vols = [0.22, 0.26, 0.19]
    res_ko = price_basket_barrier_mc(spec_ko, vols, n_paths=8_000, n_steps=40, antithetic=True, seed=42)
    res_van = price_basket_barrier_mc(spec_van, vols, n_paths=8_000, n_steps=40, antithetic=True, seed=42)

    assert 0.0 <= res_ko.price < res_van.price
    assert 0.0 < res_ko.knockout_rate < 1.0
    assert res_ko.max_corr_error is not None
    assert res_ko.max_corr_error < 0.015


def test_local_vol_surface_integration_and_naive_agreement():
    strikes = np.linspace(80.0, 120.0, 13)
    maturities = np.array([0.1, 0.25, 0.5, 1.0])
    flat_iv = np.full((len(maturities), len(strikes)), 0.22)
    lv = calibrate_dupire_local_vol(100.0, strikes, maturities, flat_iv, 0.04, 0.01, smoothing_std=0.0)

    corr = np.array([[1.0, 0.5], [0.5, 1.0]])
    spec = BasketBarrierSpec(
        spots=np.array([100.0, 100.0]),
        weights=np.array([0.5, 0.5]),
        strike=100.0,
        maturity=0.5,
        rate=0.04,
        dividend_yields=np.array([0.01, 0.01]),
        corr_matrix=corr,
        option_type="call",
        barrier_level=120.0,
        barrier_type="up-and-out",
    )
    res_naive = price_basket_barrier_naive(spec, [lv, lv], n_paths=600, n_steps=24, seed=7)
    res_vec = price_basket_barrier_mc(spec, [lv, lv], n_paths=600, n_steps=24, antithetic=False, seed=7)

    assert abs(res_naive.price - res_vec.price) < 4.0 * max(res_naive.std_error, res_vec.std_error)
    assert res_vec.runtime_sec < res_naive.runtime_sec


def test_non_positive_definite_corr_raises():
    bad_corr = np.array([[1.0, 1.2], [1.2, 1.0]])
    with pytest.raises(ValueError, match="positive definite"):
        cholesky_factor(bad_corr)
