"""Convergence, correlation, speedup, and stress-test evaluation utilities."""

from __future__ import annotations

from dataclasses import replace
from typing import Callable, Sequence
import numpy as np

from vol_pricer.black_scholes import bs_price
from vol_pricer.local_vol import LocalVolSurface
from vol_pricer.monte_carlo import (
    BasketBarrierSpec,
    price_basket_barrier_mc,
    price_basket_barrier_naive,
)


def scale_local_vol_surface(
    surface: LocalVolSurface,
    vol_shift: float = 0.0,
    vol_bounds: tuple[float, float] = (0.05, 1.50),
) -> LocalVolSurface:
    """Return a copy of LocalVolSurface with a parallel volatility shock applied."""
    shifted = np.clip(surface.local_vol_grid + vol_shift, vol_bounds[0], vol_bounds[1])
    return replace(surface, local_vol_grid=shifted)


def make_equicorrelation_matrix(n_assets: int, rho: float) -> np.ndarray:
    """Construct a valid (n_assets, n_assets) equicorrelation matrix."""
    if not (-1.0 / max(n_assets - 1, 1) < rho < 1.0):
        raise ValueError(f"rho={rho} is outside the positive-definite range for n_assets={n_assets}.")
    mat = np.full((n_assets, n_assets), float(rho), dtype=float)
    np.fill_diagonal(mat, 1.0)
    return mat


def run_bs_convergence_study(
    spot: float = 100.0,
    strike: float = 100.0,
    maturity: float = 0.5,
    rate: float = 0.045,
    dividend_yield: float = 0.015,
    sigma: float = 0.22,
    path_counts: Sequence[int] = (1_000, 4_000, 16_000, 64_000),
    n_steps: int = 64,
    seed: int = 42,
) -> dict:
    """Measure Monte Carlo convergence error vs exact Black-Scholes analytical price."""
    exact_price = float(bs_price(spot, strike, maturity, rate, sigma, "call", dividend_yield))
    spec = BasketBarrierSpec(
        spots=np.array([spot]),
        weights=np.array([1.0]),
        strike=strike,
        maturity=maturity,
        rate=rate,
        dividend_yields=np.array([dividend_yield]),
        corr_matrix=np.array([[1.0]]),
        option_type="call",
        barrier_level=None,
        barrier_type="none",
    )

    rows: list[dict] = []
    for n_paths in path_counts:
        res_std = price_basket_barrier_mc(
            spec,
            [sigma],
            n_paths=n_paths,
            n_steps=n_steps,
            antithetic=False,
            seed=seed,
            track_correlation=False,
        )
        res_anti = price_basket_barrier_mc(
            spec,
            [sigma],
            n_paths=n_paths,
            n_steps=n_steps,
            antithetic=True,
            seed=seed,
            track_correlation=False,
        )
        se_reduction_pct = (
            (1.0 - res_anti.std_error / res_std.std_error) * 100.0 if res_std.std_error > 0 else 0.0
        )
        rows.append(
            {
                "n_paths": int(n_paths),
                "std_price": res_std.price,
                "std_abs_error": abs(res_std.price - exact_price),
                "std_se": res_std.std_error,
                "antithetic_price": res_anti.price,
                "antithetic_abs_error": abs(res_anti.price - exact_price),
                "antithetic_se": res_anti.std_error,
                "se_reduction_pct": float(se_reduction_pct),
            }
        )

    return {"bs_exact_price": exact_price, "rows": rows}


def run_speedup_benchmark(
    spec: BasketBarrierSpec,
    vol_surfaces: Sequence[Callable[[np.ndarray, float], np.ndarray] | float],
    n_paths_naive: int = 2_000,
    n_paths_vec: int = 20_000,
    n_steps: int = 64,
    seed: int = 42,
) -> dict:
    """Compare naive scalar Python MC vs vectorized NumPy MC runtime and throughput."""
    res_naive = price_basket_barrier_naive(
        spec, vol_surfaces, n_paths=n_paths_naive, n_steps=n_steps, seed=seed
    )
    res_vec_same = price_basket_barrier_mc(
        spec,
        vol_surfaces,
        n_paths=n_paths_naive,
        n_steps=n_steps,
        antithetic=True,
        seed=seed,
        track_correlation=False,
    )
    res_vec_large = price_basket_barrier_mc(
        spec,
        vol_surfaces,
        n_paths=n_paths_vec,
        n_steps=n_steps,
        antithetic=True,
        seed=seed,
        track_correlation=True,
    )

    naive_paths_per_sec = res_naive.n_paths / max(res_naive.runtime_sec, 1e-9)
    vec_same_paths_per_sec = res_vec_same.n_paths / max(res_vec_same.runtime_sec, 1e-9)
    vec_large_paths_per_sec = res_vec_large.n_paths / max(res_vec_large.runtime_sec, 1e-9)

    return {
        "n_steps": int(n_steps),
        "naive": {
            "n_paths": res_naive.n_paths,
            "price": res_naive.price,
            "std_error": res_naive.std_error,
            "runtime_sec": res_naive.runtime_sec,
            "paths_per_sec": naive_paths_per_sec,
        },
        "vectorized_matched_paths": {
            "n_paths": res_vec_same.n_paths,
            "price": res_vec_same.price,
            "std_error": res_vec_same.std_error,
            "runtime_sec": res_vec_same.runtime_sec,
            "paths_per_sec": vec_same_paths_per_sec,
            "speedup_vs_naive": res_naive.runtime_sec / max(res_vec_same.runtime_sec, 1e-9),
        },
        "vectorized_large": {
            "n_paths": res_vec_large.n_paths,
            "price": res_vec_large.price,
            "std_error": res_vec_large.std_error,
            "knockout_rate": res_vec_large.knockout_rate,
            "runtime_sec": res_vec_large.runtime_sec,
            "paths_per_sec": vec_large_paths_per_sec,
            "throughput_speedup_vs_naive": vec_large_paths_per_sec / max(naive_paths_per_sec, 1e-9),
            "max_corr_error": res_vec_large.max_corr_error,
            "empirical_corr": (
                res_vec_large.empirical_corr.tolist() if res_vec_large.empirical_corr is not None else None
            ),
        },
    }


def run_stress_tests(
    base_spec: BasketBarrierSpec,
    base_surfaces: Sequence[LocalVolSurface],
    n_paths: int = 20_000,
    n_steps: int = 64,
    seed: int = 42,
) -> list[dict]:
    """Run barrier, correlation-regime, and parallel volatility-shock stress tests."""
    n_assets = len(base_spec.spots)
    base_basket = float(np.dot(base_spec.spots, base_spec.weights))

    scenarios: list[tuple[str, BasketBarrierSpec, Sequence[LocalVolSurface]]] = [
        ("base", base_spec, base_surfaces),
        (
            "tight_barrier_110pct",
            replace(base_spec, barrier_level=round(base_basket * 1.10, 4)),
            base_surfaces,
        ),
        (
            "wide_barrier_130pct",
            replace(base_spec, barrier_level=round(base_basket * 1.30, 4)),
            base_surfaces,
        ),
        (
            "low_corr_0.20",
            replace(base_spec, corr_matrix=make_equicorrelation_matrix(n_assets, 0.20)),
            base_surfaces,
        ),
        (
            "crisis_corr_0.85",
            replace(base_spec, corr_matrix=make_equicorrelation_matrix(n_assets, 0.85)),
            base_surfaces,
        ),
        (
            "vol_shock_plus_0.05",
            base_spec,
            [scale_local_vol_surface(s, vol_shift=0.05) for s in base_surfaces],
        ),
        (
            "vol_shock_plus_0.10",
            base_spec,
            [scale_local_vol_surface(s, vol_shift=0.10) for s in base_surfaces],
        ),
    ]

    results: list[dict] = []
    for name, spec, surfs in scenarios:
        res = price_basket_barrier_mc(
            spec,
            surfs,
            n_paths=n_paths,
            n_steps=n_steps,
            antithetic=True,
            seed=seed,
            track_correlation=True,
        )
        results.append(
            {
                "scenario": name,
                "barrier_level": spec.barrier_level,
                "price": res.price,
                "std_error": res.std_error,
                "knockout_rate": res.knockout_rate,
                "max_corr_error": res.max_corr_error,
            }
        )
    return results
