"""Unit tests for Dupire local volatility calibration and evaluation."""

import numpy as np
import pytest

from vol_pricer.black_scholes import bs_price
from vol_pricer.local_vol import calibrate_dupire_local_vol


def test_dupire_flat_vol_exact_recovery():
    spot, rate, div_y, flat = 100.0, 0.04, 0.01, 0.22
    strikes = np.linspace(80.0, 120.0, 15)
    maturities = np.linspace(0.10, 1.00, 8)
    flat_iv = np.full((len(maturities), len(strikes)), flat)

    lv = calibrate_dupire_local_vol(
        spot, strikes, maturities, flat_iv, rate, div_y, smoothing_std=0.0
    )
    assert lv.clamped_fraction == pytest.approx(0.0)
    np.testing.assert_allclose(lv.local_vol_grid, flat, rtol=1e-10, atol=1e-10)
    assert lv(100.0, 0.5) == pytest.approx(flat, abs=1e-10)


def test_dupire_matches_bs_finite_difference_on_skewed_smile():
    spot, rate, div_y = 100.0, 0.04, 0.01
    strikes = np.linspace(80.0, 120.0, 21)
    maturities = np.linspace(0.10, 1.00, 10)
    k_mesh = strikes[None, :]
    t_mesh = maturities[:, None]
    fwd = spot * np.exp((rate - div_y) * t_mesh)
    log_m = np.log(k_mesh / fwd)
    skew_iv = np.clip(
        0.20 + 0.02 * (1.0 - np.exp(-1.5 * t_mesh)) - 0.15 * log_m + 0.25 * (log_m ** 2),
        0.08,
        0.80,
    )

    lv = calibrate_dupire_local_vol(
        spot, strikes, maturities, skew_iv, rate, div_y, smoothing_std=0.0
    )
    assert lv.clamped_fraction == pytest.approx(0.0)

    j, i = 4, 10
    k0, t0 = float(strikes[i]), float(maturities[j])
    dt, dk = 1e-5, 1e-4

    def iv_at(k_val: float, t_val: float) -> float:
        f_val = spot * np.exp((rate - div_y) * t_val)
        lm = np.log(k_val / f_val)
        return float(0.20 + 0.02 * (1.0 - np.exp(-1.5 * t_val)) - 0.15 * lm + 0.25 * (lm ** 2))

    c0 = float(bs_price(spot, k0, t0, rate, iv_at(k0, t0), "call", div_y))
    ctp = float(bs_price(spot, k0, t0 + dt, rate, iv_at(k0, t0 + dt), "call", div_y))
    ctm = float(bs_price(spot, k0, t0 - dt, rate, iv_at(k0, t0 - dt), "call", div_y))
    ckp = float(bs_price(spot, k0 + dk, t0, rate, iv_at(k0 + dk, t0), "call", div_y))
    ckm = float(bs_price(spot, k0 - dk, t0, rate, iv_at(k0 - dk, t0), "call", div_y))

    dc_dt = (ctp - ctm) / (2.0 * dt)
    dc_dk = (ckp - ckm) / (2.0 * dk)
    d2c_dk2 = (ckp - 2.0 * c0 + ckm) / (dk ** 2)
    lv_fd = np.sqrt((dc_dt + (rate - div_y) * k0 * dc_dk + div_y * c0) / (0.5 * k0 * k0 * d2c_dk2))

    assert lv.local_vol_grid[j, i] == pytest.approx(lv_fd, rel=1e-3, abs=1e-4)

    vols = lv(np.array([85.0, 100.0, 115.0]), 0.5)
    assert vols.shape == (3,)
    assert vols[0] > vols[2]
