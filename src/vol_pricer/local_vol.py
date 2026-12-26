"""Dupire local volatility calibration and fast bilinear surface evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import RectBivariateSpline


@dataclass
class LocalVolSurface:
    """Calibrated Dupire local volatility grid sigma_loc(T, S) with fast bilinear lookup."""

    strikes: np.ndarray
    maturities: np.ndarray
    local_vol_grid: np.ndarray
    iv_grid_used: np.ndarray
    spot_ref: float
    rate: float
    dividend_yield: float
    clamped_fraction: float

    def __call__(self, spots: np.ndarray | float, time_t: float) -> np.ndarray | float:
        """Evaluate local volatility for spot level(s) at time time_t."""
        s = np.asarray(spots, dtype=float)
        scalar = s.ndim == 0
        s_flat = np.atleast_1d(s)

        t_clamped = float(np.clip(time_t, self.maturities[0], self.maturities[-1]))
        t_idx = int(np.searchsorted(self.maturities, t_clamped, side="right")) - 1
        t_idx = max(0, min(t_idx, len(self.maturities) - 2))
        t0 = self.maturities[t_idx]
        t1 = self.maturities[t_idx + 1]
        wt = (t_clamped - t0) / (t1 - t0) if t1 > t0 else 0.0

        row_t = (1.0 - wt) * self.local_vol_grid[t_idx] + wt * self.local_vol_grid[t_idx + 1]
        vols = np.interp(s_flat, self.strikes, row_t)
        return float(vols[0]) if scalar else vols.reshape(s.shape)


def calibrate_dupire_local_vol(
    spot: float,
    strikes: np.ndarray,
    maturities: np.ndarray,
    iv_grid: np.ndarray,
    rate: float,
    dividend_yield: float = 0.0,
    smoothing_std: float = 0.005,
    vol_bounds: tuple[float, float] = (0.05, 1.50),
    min_denom_floor: float = 1e-4,
) -> LocalVolSurface:
    """Calibrate Dupire local volatility from an implied volatility grid via BS inversion.

    Uses a bivariate spline on IV(T, K) and the exact Black-Scholes Dupire identity:
        sigma_loc^2 = (sig^2 + 2*sig*T*(dsig/dT + (r-q)*K*dsig/dK)) /
                      ((1 + K*d1*sqrt(T)*dsig/dK)^2 + sig*K^2*T*(d2sig/dK2 - d1*sqrt(T)*(dsig/dK)^2))
    """
    strikes_arr = np.asarray(strikes, dtype=float)
    maturities_arr = np.asarray(maturities, dtype=float)
    iv_raw = np.asarray(iv_grid, dtype=float)

    if iv_raw.shape != (len(maturities_arr), len(strikes_arr)):
        raise ValueError(
            f"iv_grid shape {iv_raw.shape} must match ({len(maturities_arr)}, {len(strikes_arr)})."
        )
    if len(strikes_arr) < 3 or len(maturities_arr) < 2:
        raise ValueError("Need at least 3 strikes and 2 maturities to calibrate Dupire local volatility.")
    if np.any(np.diff(strikes_arr) <= 0) or np.any(np.diff(maturities_arr) <= 0):
        raise ValueError("strikes and maturities must be strictly increasing.")

    kx = min(3, len(maturities_arr) - 1)
    ky = min(3, len(strikes_arr) - 1)
    s_param = float(iv_raw.size) * (smoothing_std ** 2) if smoothing_std > 0.0 else 0.0
    spline = RectBivariateSpline(maturities_arr, strikes_arr, iv_raw, kx=kx, ky=ky, s=s_param)

    sig = np.clip(spline(maturities_arr, strikes_arr), 0.01, 3.0)
    dsig_dt = spline(maturities_arr, strikes_arr, dx=1, dy=0)
    dsig_dk = spline(maturities_arr, strikes_arr, dx=0, dy=1)
    d2sig_dk2 = spline(maturities_arr, strikes_arr, dx=0, dy=2)

    t_mesh = maturities_arr[:, None]
    k_mesh = strikes_arr[None, :]
    sqrt_t = np.sqrt(t_mesh)
    d1 = (np.log(spot / k_mesh) + (rate - dividend_yield + 0.5 * sig * sig) * t_mesh) / (sig * sqrt_t)

    numerator = sig * sig + 2.0 * sig * t_mesh * (dsig_dt + (rate - dividend_yield) * k_mesh * dsig_dk)
    denominator = (1.0 + k_mesh * d1 * sqrt_t * dsig_dk) ** 2 + sig * (k_mesh ** 2) * t_mesh * (
        d2sig_dk2 - d1 * (dsig_dk ** 2) * sqrt_t
    )

    valid = (numerator > 0.0) & (denominator > min_denom_floor)
    local_var = np.where(valid, numerator / np.where(valid, denominator, 1.0), sig ** 2)
    raw_local_vol = np.sqrt(np.maximum(local_var, 1e-8))

    low_v, high_v = vol_bounds
    clamped = np.clip(raw_local_vol, low_v, high_v)
    clamped_mask = (~valid) | (raw_local_vol < low_v) | (raw_local_vol > high_v)
    clamped_fraction = float(np.mean(clamped_mask))

    return LocalVolSurface(
        strikes=strikes_arr,
        maturities=maturities_arr,
        local_vol_grid=clamped,
        iv_grid_used=sig,
        spot_ref=float(spot),
        rate=float(rate),
        dividend_yield=float(dividend_yield),
        clamped_fraction=clamped_fraction,
    )
