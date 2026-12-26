"""Black-Scholes pricing, analytical Greeks, barrier pricing, and implied volatility inversion."""

from __future__ import annotations

import math
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _validate_option_type(option_type: str) -> str:
    opt = option_type.strip().lower()
    if opt in ("c", "call"):
        return "call"
    if opt in ("p", "put"):
        return "put"
    raise ValueError(f"Unsupported option_type: {option_type!r}. Use 'call' or 'put'.")


def bs_price(
    spot: float | np.ndarray,
    strike: float | np.ndarray,
    time_to_expiry: float | np.ndarray,
    rate: float | np.ndarray,
    sigma: float | np.ndarray,
    option_type: str = "call",
    dividend_yield: float | np.ndarray = 0.0,
) -> float | np.ndarray:
    """Compute European Black-Scholes option price."""
    opt = _validate_option_type(option_type)
    scalar_input = all(
        np.ndim(x) == 0 for x in (spot, strike, time_to_expiry, rate, sigma, dividend_yield)
    )

    s, k, t, r, vol, q = np.broadcast_arrays(
        np.asarray(spot, dtype=float),
        np.asarray(strike, dtype=float),
        np.asarray(time_to_expiry, dtype=float),
        np.asarray(rate, dtype=float),
        np.asarray(sigma, dtype=float),
        np.asarray(dividend_yield, dtype=float),
    )

    if np.any(s <= 0) or np.any(k <= 0):
        raise ValueError("spot and strike must be strictly positive.")
    if np.any(t < 0) or np.any(vol < 0):
        raise ValueError("time_to_expiry and sigma must be non-negative.")

    disc_s = s * np.exp(-q * t)
    disc_k = k * np.exp(-r * t)
    intrinsic = np.maximum(disc_s - disc_k, 0.0) if opt == "call" else np.maximum(disc_k - disc_s, 0.0)

    positive_mask = np.asarray((t > 0.0) & (vol > 0.0), dtype=bool)
    price = np.array(intrinsic, dtype=float, copy=True)

    if np.any(positive_mask):
        s_m = s[positive_mask]
        k_m = k[positive_mask]
        t_m = t[positive_mask]
        r_m = r[positive_mask]
        v_m = vol[positive_mask]
        q_m = q[positive_mask]

        sqrt_t = np.sqrt(t_m)
        d1 = (np.log(s_m / k_m) + (r_m - q_m + 0.5 * v_m * v_m) * t_m) / (v_m * sqrt_t)
        d2 = d1 - v_m * sqrt_t

        if opt == "call":
            price[positive_mask] = s_m * np.exp(-q_m * t_m) * norm.cdf(d1) - k_m * np.exp(-r_m * t_m) * norm.cdf(d2)
        else:
            price[positive_mask] = k_m * np.exp(-r_m * t_m) * norm.cdf(-d2) - s_m * np.exp(-q_m * t_m) * norm.cdf(-d1)

    return float(price.item()) if scalar_input else price


def bs_greeks(
    spot: float | np.ndarray,
    strike: float | np.ndarray,
    time_to_expiry: float | np.ndarray,
    rate: float | np.ndarray,
    sigma: float | np.ndarray,
    option_type: str = "call",
    dividend_yield: float | np.ndarray = 0.0,
) -> dict[str, float | np.ndarray]:
    """Compute analytical Black-Scholes Delta, Gamma, Vega (per 1.0 vol), and annualized Theta."""
    opt = _validate_option_type(option_type)
    scalar_input = all(
        np.ndim(x) == 0 for x in (spot, strike, time_to_expiry, rate, sigma, dividend_yield)
    )

    s, k, t, r, vol, q = np.broadcast_arrays(
        np.asarray(spot, dtype=float),
        np.asarray(strike, dtype=float),
        np.asarray(time_to_expiry, dtype=float),
        np.asarray(rate, dtype=float),
        np.asarray(sigma, dtype=float),
        np.asarray(dividend_yield, dtype=float),
    )

    if np.any(s <= 0) or np.any(k <= 0) or np.any(t <= 0) or np.any(vol <= 0):
        raise ValueError("spot, strike, time_to_expiry, and sigma must be strictly positive for Greeks.")

    sqrt_t = np.sqrt(t)
    d1 = (np.log(s / k) + (r - q + 0.5 * vol * vol) * t) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t

    exp_qt = np.exp(-q * t)
    exp_rt = np.exp(-r * t)
    pdf_d1 = norm.pdf(d1)

    if opt == "call":
        delta = exp_qt * norm.cdf(d1)
        theta = (
            -(s * exp_qt * pdf_d1 * vol) / (2.0 * sqrt_t)
            - r * k * exp_rt * norm.cdf(d2)
            + q * s * exp_qt * norm.cdf(d1)
        )
    else:
        delta = exp_qt * (norm.cdf(d1) - 1.0)
        theta = (
            -(s * exp_qt * pdf_d1 * vol) / (2.0 * sqrt_t)
            + r * k * exp_rt * norm.cdf(-d2)
            - q * s * exp_qt * norm.cdf(-d1)
        )

    gamma = (exp_qt * pdf_d1) / (s * vol * sqrt_t)
    vega = s * exp_qt * pdf_d1 * sqrt_t

    if scalar_input:
        return {
            "delta": float(np.asarray(delta).item()),
            "gamma": float(np.asarray(gamma).item()),
            "vega": float(np.asarray(vega).item()),
            "theta": float(np.asarray(theta).item()),
        }
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


def implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    option_type: str = "call",
    dividend_yield: float = 0.0,
    vol_lower: float = 1e-6,
    vol_upper: float = 5.0,
    tol: float = 1e-10,
) -> float:
    """Invert Black-Scholes price for implied volatility using Brent's method."""
    opt = _validate_option_type(option_type)
    if (
        not np.isfinite(market_price)
        or not np.isfinite(spot)
        or not np.isfinite(strike)
        or not np.isfinite(time_to_expiry)
        or spot <= 0.0
        or strike <= 0.0
        or time_to_expiry <= 0.0
        or market_price <= 0.0
    ):
        return float("nan")

    disc_s = spot * np.exp(-dividend_yield * time_to_expiry)
    disc_k = strike * np.exp(-rate * time_to_expiry)

    if opt == "call":
        lower_bound = max(0.0, disc_s - disc_k)
        upper_bound = disc_s
    else:
        lower_bound = max(0.0, disc_k - disc_s)
        upper_bound = disc_k

    if market_price <= lower_bound or market_price >= upper_bound:
        return float("nan")

    def objective(vol: float) -> float:
        return float(
            bs_price(spot, strike, time_to_expiry, rate, vol, opt, dividend_yield) - market_price
        )

    f_low = objective(vol_lower)
    f_high = objective(vol_upper)
    if f_low * f_high > 0.0:
        return float("nan")

    return float(brentq(objective, vol_lower, vol_upper, xtol=tol, rtol=tol, maxiter=200))


def implied_volatility_array(
    market_prices: np.ndarray,
    spots: np.ndarray,
    strikes: np.ndarray,
    times_to_expiry: np.ndarray,
    rates: np.ndarray,
    option_types: np.ndarray,
    dividend_yields: np.ndarray | float = 0.0,
    vol_lower: float = 1e-6,
    vol_upper: float = 5.0,
    tol: float = 1e-10,
) -> np.ndarray:
    """Compute implied volatility elementwise across arrays of option quotes."""
    prices, s, k, t, r, q = np.broadcast_arrays(
        np.asarray(market_prices, dtype=float),
        np.asarray(spots, dtype=float),
        np.asarray(strikes, dtype=float),
        np.asarray(times_to_expiry, dtype=float),
        np.asarray(rates, dtype=float),
        np.asarray(dividend_yields, dtype=float),
    )
    opt_arr = np.broadcast_to(np.asarray(option_types, dtype=object), prices.shape)

    out = np.empty(prices.shape, dtype=float)
    for idx in np.ndindex(prices.shape):
        out[idx] = implied_volatility(
            market_price=float(prices[idx]),
            spot=float(s[idx]),
            strike=float(k[idx]),
            time_to_expiry=float(t[idx]),
            rate=float(r[idx]),
            option_type=str(opt_arr[idx]),
            dividend_yield=float(q[idx]),
            vol_lower=vol_lower,
            vol_upper=vol_upper,
            tol=tol,
        )
    return out


def bs_up_and_out_call(
    spot: float,
    strike: float,
    barrier: float,
    time_to_expiry: float,
    rate: float,
    sigma: float,
    dividend_yield: float = 0.0,
) -> float:
    """Analytical continuous-monitoring European up-and-out call price (Reiner-Rubinstein)."""
    if spot <= 0.0 or strike <= 0.0 or barrier <= 0.0:
        raise ValueError("spot, strike, and barrier must be strictly positive.")
    if time_to_expiry < 0.0 or sigma < 0.0:
        raise ValueError("time_to_expiry and sigma must be non-negative.")
    if spot >= barrier or barrier <= strike:
        return 0.0
    if time_to_expiry == 0.0 or sigma == 0.0:
        fwd_end = spot * math.exp((rate - dividend_yield) * time_to_expiry)
        if fwd_end >= barrier:
            return 0.0
        return max(
            spot * math.exp(-dividend_yield * time_to_expiry)
            - strike * math.exp(-rate * time_to_expiry),
            0.0,
        )

    sqrt_t = math.sqrt(time_to_expiry)
    vol_sq = sigma * sigma
    b = rate - dividend_yield
    lam = (b + 0.5 * vol_sq) / vol_sq
    sig_st = sigma * sqrt_t

    x1 = math.log(spot / strike) / sig_st + lam * sig_st
    x2 = math.log(spot / barrier) / sig_st + lam * sig_st
    y1 = math.log((barrier * barrier) / (spot * strike)) / sig_st + lam * sig_st
    y2 = math.log(barrier / spot) / sig_st + lam * sig_st

    hs = barrier / spot
    p_s = hs ** (2.0 * lam)
    p_k = hs ** (2.0 * lam - 2.0)

    disc_s = spot * math.exp(-dividend_yield * time_to_expiry)
    disc_k = strike * math.exp(-rate * time_to_expiry)

    term1 = (
        disc_s * (norm.cdf(x1) - norm.cdf(x2))
        - disc_k * (norm.cdf(x1 - sig_st) - norm.cdf(x2 - sig_st))
    )
    term_reflected = (
        disc_s * p_s * (norm.cdf(-y2) - norm.cdf(-y1))
        - disc_k * p_k * (norm.cdf(-y2 + sig_st) - norm.cdf(-y1 + sig_st))
    )
    return float(max(0.0, term1 - term_reflected))
