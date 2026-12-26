"""Unit tests for Black-Scholes pricing, Greeks, and implied volatility inversion."""

import math
import numpy as np
import pytest

from vol_pricer.black_scholes import (
    bs_greeks,
    bs_price,
    implied_volatility,
    implied_volatility_array,
)


def test_put_call_parity():
    s, k, t, r, sigma, q = 105.0, 100.0, 0.75, 0.04, 0.25, 0.015
    call = bs_price(s, k, t, r, sigma, "call", q)
    put = bs_price(s, k, t, r, sigma, "put", q)
    expected_diff = s * math.exp(-q * t) - k * math.exp(-r * t)
    assert math.isclose(call - put, expected_diff, rel_tol=1e-12, abs_tol=1e-12)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_greeks_match_finite_differences(option_type):
    s, k, t, r, sigma, q = 100.0, 102.0, 0.5, 0.03, 0.22, 0.01
    greeks = bs_greeks(s, k, t, r, sigma, option_type, q)

    ds = 1e-4
    dv = 1e-5
    dt = 1e-5

    delta_fd = (
        bs_price(s + ds, k, t, r, sigma, option_type, q)
        - bs_price(s - ds, k, t, r, sigma, option_type, q)
    ) / (2.0 * ds)
    gamma_fd = (
        bs_price(s + ds, k, t, r, sigma, option_type, q)
        - 2.0 * bs_price(s, k, t, r, sigma, option_type, q)
        + bs_price(s - ds, k, t, r, sigma, option_type, q)
    ) / (ds ** 2)
    vega_fd = (
        bs_price(s, k, t, r, sigma + dv, option_type, q)
        - bs_price(s, k, t, r, sigma - dv, option_type, q)
    ) / (2.0 * dv)
    theta_fd = -(
        bs_price(s, k, t + dt, r, sigma, option_type, q)
        - bs_price(s, k, t - dt, r, sigma, option_type, q)
    ) / (2.0 * dt)

    assert math.isclose(greeks["delta"], delta_fd, rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(greeks["gamma"], gamma_fd, rel_tol=1e-4, abs_tol=1e-6)
    assert math.isclose(greeks["vega"], vega_fd, rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(greeks["theta"], theta_fd, rel_tol=1e-5, abs_tol=1e-5)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("strike", [80.0, 100.0, 125.0])
def test_implied_volatility_round_trip(option_type, strike):
    s, t, r, true_vol, q = 100.0, 0.5, 0.04, 0.28, 0.01
    price = bs_price(s, strike, t, r, true_vol, option_type, q)
    recovered = implied_volatility(price, s, strike, t, r, option_type, q)
    assert math.isclose(recovered, true_vol, rel_tol=1e-8, abs_tol=1e-8)


def test_implied_volatility_arbitrage_and_edge_cases():
    assert math.isnan(implied_volatility(0.0, 100.0, 100.0, 0.5, 0.03, "call"))
    assert math.isnan(implied_volatility(5.0, 100.0, 90.0, 0.5, 0.03, "call"))
    assert math.isnan(implied_volatility(105.0, 100.0, 90.0, 0.5, 0.03, "call"))
    assert math.isnan(implied_volatility(5.0, 100.0, 100.0, 0.0, 0.03, "call"))


def test_bs_price_zero_expiry_returns_intrinsic():
    assert bs_price(110.0, 100.0, 0.0, 0.03, 0.2, "call") == pytest.approx(10.0)
    assert bs_price(90.0, 100.0, 0.0, 0.03, 0.2, "call") == pytest.approx(0.0)
    assert bs_price(90.0, 100.0, 0.0, 0.03, 0.2, "put") == pytest.approx(10.0)


def test_implied_volatility_array_vector_helper():
    strikes = np.array([90.0, 100.0, 110.0])
    vols = np.array([0.30, 0.22, 0.25])
    prices = bs_price(100.0, strikes, 0.5, 0.03, vols, "call")
    recovered = implied_volatility_array(prices, 100.0, strikes, 0.5, 0.03, "call")
    np.testing.assert_allclose(recovered, vols, rtol=1e-8, atol=1e-8)


def test_bs_greeks_vectorized():
    strikes = np.array([90.0, 100.0, 110.0])
    vols = np.array([0.30, 0.22, 0.25])
    greeks = bs_greeks(100.0, strikes, 0.5, 0.03, vols, "call")
    assert greeks["delta"].shape == (3,)
    assert np.all((greeks["delta"] > 0.0) & (greeks["delta"] < 1.0))
    assert np.all(greeks["gamma"] > 0.0)
    assert np.all(greeks["vega"] > 0.0)
