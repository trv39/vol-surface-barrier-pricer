"""Python wrapper for the optional C++17 OpenMP Monte Carlo extension."""

from __future__ import annotations

from typing import Callable, Sequence
import time
import numpy as np

from vol_pricer.monte_carlo import BasketBarrierSpec, MCResult, cholesky_factor

try:
    from vol_pricer import _mc_cpp

    CPP_AVAILABLE = True
except ImportError:
    _mc_cpp = None
    CPP_AVAILABLE = False


def _prepare_vol_grids(
    vol_surfaces: Sequence[Callable[[np.ndarray, float], np.ndarray] | float],
    spots: np.ndarray,
    maturity: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_assets = len(spots)
    if len(vol_surfaces) != n_assets:
        raise ValueError(f"Expected {n_assets} vol surfaces/values, got {len(vol_surfaces)}.")

    first_lv = next((v for v in vol_surfaces if hasattr(v, "local_vol_grid")), None)
    if first_lv is not None:
        strikes = np.ascontiguousarray(first_lv.strikes, dtype=np.float64)
        maturities = np.ascontiguousarray(first_lv.maturities, dtype=np.float64)
    else:
        s_min = float(np.min(spots)) * 0.5
        s_max = float(np.max(spots)) * 1.5
        strikes = np.ascontiguousarray(np.linspace(s_min, s_max, 3), dtype=np.float64)
        maturities = np.ascontiguousarray([0.0, float(maturity)], dtype=np.float64)

    grids = np.empty((n_assets, len(maturities), len(strikes)), dtype=np.float64)
    for a, v in enumerate(vol_surfaces):
        if hasattr(v, "local_vol_grid"):
            if np.array_equal(v.strikes, strikes) and np.array_equal(v.maturities, maturities):
                grids[a] = v.local_vol_grid
            else:
                for j, t_val in enumerate(maturities):
                    grids[a, j] = np.asarray(v(strikes, float(t_val)), dtype=np.float64)
        elif callable(v):
            for j, t_val in enumerate(maturities):
                grids[a, j] = np.asarray(v(strikes, float(t_val)), dtype=np.float64)
        else:
            val = float(v)
            if val <= 0.0:
                raise ValueError("Constant volatilities must be positive.")
            grids[a] = val

    return strikes, maturities, np.ascontiguousarray(grids, dtype=np.float64)


def price_basket_barrier_cpp(
    spec: BasketBarrierSpec,
    vol_surfaces: Sequence[Callable[[np.ndarray, float], np.ndarray] | float],
    n_paths: int = 20_000,
    n_steps: int = 64,
    antithetic: bool = True,
    seed: int = 42,
    brownian_bridge: bool = False,
) -> MCResult:
    """Price a multi-asset knock-out basket option using the compiled C++17 OpenMP backend."""
    if not CPP_AVAILABLE or _mc_cpp is None:
        raise RuntimeError("C++ backend _mc_cpp is not built. Run: zsh scripts/build_cpp.sh")

    t0 = time.perf_counter()
    chol = np.ascontiguousarray(cholesky_factor(spec.corr_matrix), dtype=np.float64)
    strikes, maturities, lv_grids = _prepare_vol_grids(vol_surfaces, spec.spots, spec.maturity)

    barrier_code = 0
    barrier_val = 0.0
    if spec.barrier_level is not None:
        if spec.barrier_type == "up-and-out":
            barrier_code = 1
            barrier_val = float(spec.barrier_level)
        elif spec.barrier_type == "down-and-out":
            barrier_code = 2
            barrier_val = float(spec.barrier_level)

    res = _mc_cpp.price_basket_barrier_cpp(
        np.ascontiguousarray(spec.spots, dtype=np.float64),
        np.ascontiguousarray(spec.weights, dtype=np.float64),
        np.ascontiguousarray(spec.dividend_yields, dtype=np.float64),
        chol,
        strikes,
        maturities,
        lv_grids,
        float(spec.strike),
        float(spec.maturity),
        float(spec.rate),
        spec.option_type == "call",
        barrier_code,
        barrier_val,
        int(n_paths),
        int(n_steps),
        bool(antithetic),
        int(seed),
        bool(brownian_bridge),
    )

    runtime_sec = time.perf_counter() - t0
    price = float(res["price"])
    se = float(res["std_error"])
    return MCResult(
        price=price,
        std_error=se,
        ci_low=price - 1.96 * se,
        ci_high=price + 1.96 * se,
        knockout_rate=float(res["knockout_rate"]),
        n_paths=int(res["actual_paths"]),
        n_steps=int(n_steps),
        runtime_sec=runtime_sec,
    )
