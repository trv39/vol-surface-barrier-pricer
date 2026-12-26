"""Multi-asset Cholesky Gaussian copula Monte Carlo pricer for knock-out basket options."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence
import time
import numpy as np


@dataclass
class BasketBarrierSpec:
    """Contract specification for a multi-asset knock-out basket option."""

    spots: np.ndarray
    weights: np.ndarray
    strike: float
    maturity: float
    rate: float
    dividend_yields: np.ndarray
    corr_matrix: np.ndarray
    option_type: str = "call"
    barrier_level: float | None = None
    barrier_type: str = "up-and-out"

    def __post_init__(self) -> None:
        self.spots = np.asarray(self.spots, dtype=float)
        self.weights = np.asarray(self.weights, dtype=float)
        self.dividend_yields = np.asarray(self.dividend_yields, dtype=float)
        self.corr_matrix = np.asarray(self.corr_matrix, dtype=float)

        n = len(self.spots)
        if n < 1:
            raise ValueError("At least one asset is required.")
        if self.weights.shape != (n,) or self.dividend_yields.shape != (n,):
            raise ValueError("weights and dividend_yields must match spots length.")
        if self.corr_matrix.shape != (n, n):
            raise ValueError("corr_matrix must be (n_assets, n_assets).")
        if not np.allclose(self.corr_matrix, self.corr_matrix.T, atol=1e-10):
            raise ValueError("corr_matrix must be symmetric.")
        if np.any(self.spots <= 0.0) or self.strike <= 0.0 or self.maturity <= 0.0:
            raise ValueError("spots, strike, and maturity must be strictly positive.")
        if not np.isclose(np.sum(self.weights), 1.0, atol=1e-6):
            raise ValueError("weights must sum to 1.0.")

        opt = self.option_type.strip().lower()
        if opt not in ("call", "put"):
            raise ValueError("option_type must be 'call' or 'put'.")
        self.option_type = opt

        btype = self.barrier_type.strip().lower()
        if btype not in ("up-and-out", "down-and-out", "none"):
            raise ValueError("barrier_type must be 'up-and-out', 'down-and-out', or 'none'.")
        self.barrier_type = btype


@dataclass
class MCResult:
    """Monte Carlo pricing output and diagnostics."""

    price: float
    std_error: float
    ci_low: float
    ci_high: float
    knockout_rate: float
    n_paths: int
    n_steps: int
    runtime_sec: float
    empirical_corr: np.ndarray | None = None
    max_corr_error: float | None = None
    driver_corr: np.ndarray | None = None
    max_driver_corr_error: float | None = None


def cholesky_factor(corr_matrix: np.ndarray) -> np.ndarray:
    """Compute lower-triangular Cholesky factor of a positive-definite correlation matrix."""
    corr = np.asarray(corr_matrix, dtype=float)
    try:
        return np.linalg.cholesky(corr)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Correlation matrix is not positive definite.") from exc


def _resolve_vol_callables(
    vol_surfaces: Sequence[Callable[[np.ndarray, float], np.ndarray] | float],
    n_assets: int,
) -> list[Callable[[np.ndarray, float], np.ndarray]]:
    if len(vol_surfaces) != n_assets:
        raise ValueError(f"Expected {n_assets} vol surfaces/values, got {len(vol_surfaces)}.")
    callables: list[Callable[[np.ndarray, float], np.ndarray]] = []
    for v in vol_surfaces:
        if callable(v):
            callables.append(v)
        else:
            val = float(v)
            if val <= 0.0:
                raise ValueError("Constant volatilities must be positive.")
            callables.append(
                lambda s, t, c=val: np.full_like(np.asarray(s, dtype=float), c, dtype=float)
            )
    return callables


def _basket_payoff(
    basket_terminal: np.ndarray,
    alive_prob: np.ndarray,
    strike: float,
    option_type: str,
) -> np.ndarray:
    if option_type == "call":
        intrinsic = np.maximum(basket_terminal - strike, 0.0)
    else:
        intrinsic = np.maximum(strike - basket_terminal, 0.0)
    return alive_prob * intrinsic


def _corr_from_sums(
    sum_x: np.ndarray, sum_xx: np.ndarray, count: int, target_corr: np.ndarray
) -> tuple[np.ndarray, float]:
    mean_x = sum_x / float(count)
    cov = (sum_xx / float(count)) - np.outer(mean_x, mean_x)
    std = np.sqrt(np.maximum(np.diag(cov), 1e-16))
    corr = cov / np.outer(std, std)
    np.fill_diagonal(corr, 1.0)
    return corr, float(np.max(np.abs(corr - target_corr)))


def price_basket_barrier_mc(
    spec: BasketBarrierSpec,
    vol_surfaces: Sequence[Callable[[np.ndarray, float], np.ndarray] | float],
    n_paths: int = 20_000,
    n_steps: int = 64,
    antithetic: bool = True,
    seed: int = 42,
    track_correlation: bool = True,
    brownian_bridge: bool = False,
) -> MCResult:
    """Price a multi-asset knock-out basket option using vectorized local-vol Monte Carlo.

    When brownian_bridge=True, applies conditional Brownian-bridge survival probability weighting
    between discrete steps to reduce discrete barrier monitoring bias.
    """
    if n_paths < 2 or n_steps < 1:
        raise ValueError("n_paths must be >= 2 and n_steps must be >= 1.")

    t0 = time.perf_counter()
    n_assets = len(spec.spots)
    chol = cholesky_factor(spec.corr_matrix)
    vol_fns = _resolve_vol_callables(vol_surfaces, n_assets)

    dt = spec.maturity / float(n_steps)
    sqrt_dt = float(np.sqrt(dt))
    rng = np.random.default_rng(seed)

    if antithetic:
        half_paths = (n_paths + 1) // 2
        actual_paths = half_paths * 2
    else:
        half_paths = n_paths
        actual_paths = n_paths

    spots = np.broadcast_to(spec.spots[None, :], (actual_paths, n_assets)).copy()
    alive_prob = np.ones(actual_paths, dtype=float)

    check_up = spec.barrier_level is not None and spec.barrier_type == "up-and-out"
    check_down = spec.barrier_level is not None and spec.barrier_type == "down-and-out"
    has_barrier = check_up or check_down
    barrier = float(spec.barrier_level) if has_barrier else 0.0

    basket_prev = spots @ spec.weights if has_barrier else None
    if has_barrier:
        init_basket = float(np.dot(spec.spots, spec.weights))
        if (check_up and init_basket >= barrier) or (check_down and init_basket <= barrier):
            alive_prob[:] = 0.0

    sum_r = np.zeros(n_assets, dtype=float)
    sum_rr = np.zeros((n_assets, n_assets), dtype=float)
    sum_dw = np.zeros(n_assets, dtype=float)
    sum_dwdw = np.zeros((n_assets, n_assets), dtype=float)
    corr_count = 0

    for step in range(n_steps):
        t_cur = step * dt
        z_base = rng.standard_normal((half_paths, n_assets))
        z = np.vstack((z_base, -z_base)) if antithetic else z_base
        dw = (z @ chol.T) * sqrt_dt

        s_prev = spots.copy() if (brownian_bridge and has_barrier) else None
        sigs = np.empty_like(spots) if (brownian_bridge and has_barrier) else None
        log_rets = np.empty_like(spots) if (track_correlation and n_assets > 1) else None

        for a in range(n_assets):
            sig = np.asarray(vol_fns[a](spots[:, a], t_cur), dtype=float)
            if sigs is not None:
                sigs[:, a] = sig
            drift = (spec.rate - spec.dividend_yields[a] - 0.5 * sig * sig) * dt
            lr = drift + sig * dw[:, a]
            if log_rets is not None:
                log_rets[:, a] = lr
            spots[:, a] *= np.exp(lr)

        if track_correlation and n_assets > 1 and log_rets is not None:
            sum_r += np.sum(log_rets, axis=0)
            sum_rr += log_rets.T @ log_rets
            sum_dw += np.sum(dw, axis=0)
            sum_dwdw += dw.T @ dw
            corr_count += actual_paths

        if has_barrier:
            basket_cur = spots @ spec.weights
            if check_up:
                alive_prob[basket_cur >= barrier] = 0.0
                if brownian_bridge and basket_prev is not None and s_prev is not None and sigs is not None:
                    ok = (alive_prob > 0.0) & (basket_prev < barrier) & (basket_cur < barrier)
                    if np.any(ok):
                        u = (s_prev[ok] * sigs[ok] * spec.weights[None, :]) / basket_prev[ok, None]
                        u_chol = u @ chol
                        var_dt = np.maximum(np.sum(u_chol * u_chol, axis=1) * dt, 1e-16)
                        p_hit = np.exp(
                            -2.0
                            * np.log(barrier / basket_prev[ok])
                            * np.log(barrier / basket_cur[ok])
                            / var_dt
                        )
                        alive_prob[ok] *= np.clip(1.0 - p_hit, 0.0, 1.0)
            elif check_down:
                alive_prob[basket_cur <= barrier] = 0.0
                if brownian_bridge and basket_prev is not None and s_prev is not None and sigs is not None:
                    ok = (alive_prob > 0.0) & (basket_prev > barrier) & (basket_cur > barrier)
                    if np.any(ok):
                        u = (s_prev[ok] * sigs[ok] * spec.weights[None, :]) / basket_prev[ok, None]
                        u_chol = u @ chol
                        var_dt = np.maximum(np.sum(u_chol * u_chol, axis=1) * dt, 1e-16)
                        p_hit = np.exp(
                            -2.0
                            * np.log(basket_prev[ok] / barrier)
                            * np.log(basket_cur[ok] / barrier)
                            / var_dt
                        )
                        alive_prob[ok] *= np.clip(1.0 - p_hit, 0.0, 1.0)
            basket_prev = basket_cur

    basket_terminal = spots @ spec.weights
    disc = float(np.exp(-spec.rate * spec.maturity))
    disc_payoffs = disc * _basket_payoff(basket_terminal, alive_prob, spec.strike, spec.option_type)

    if antithetic:
        paired = 0.5 * (disc_payoffs[:half_paths] + disc_payoffs[half_paths:])
        price = float(np.mean(paired))
        std_error = float(np.std(paired, ddof=1) / np.sqrt(half_paths))
    else:
        price = float(np.mean(disc_payoffs))
        std_error = float(np.std(disc_payoffs, ddof=1) / np.sqrt(actual_paths))

    empirical_corr = None
    max_corr_error = None
    driver_corr = None
    max_driver_corr_error = None
    if track_correlation and n_assets > 1 and corr_count > 1:
        empirical_corr, max_corr_error = _corr_from_sums(sum_r, sum_rr, corr_count, spec.corr_matrix)
        driver_corr, max_driver_corr_error = _corr_from_sums(sum_dw, sum_dwdw, corr_count, spec.corr_matrix)

    runtime_sec = time.perf_counter() - t0
    return MCResult(
        price=price,
        std_error=std_error,
        ci_low=price - 1.96 * std_error,
        ci_high=price + 1.96 * std_error,
        knockout_rate=float(1.0 - np.mean(alive_prob)),
        n_paths=actual_paths,
        n_steps=n_steps,
        runtime_sec=runtime_sec,
        empirical_corr=empirical_corr,
        max_corr_error=max_corr_error,
        driver_corr=driver_corr,
        max_driver_corr_error=max_driver_corr_error,
    )


def price_basket_barrier_naive(
    spec: BasketBarrierSpec,
    vol_surfaces: Sequence[Callable[[np.ndarray, float], np.ndarray] | float],
    n_paths: int = 2_000,
    n_steps: int = 64,
    seed: int = 42,
) -> MCResult:
    """Naive scalar Python loop Monte Carlo baseline for runtime speedup benchmarking."""
    if n_paths < 2 or n_steps < 1:
        raise ValueError("n_paths must be >= 2 and n_steps must be >= 1.")

    t0 = time.perf_counter()
    n_assets = len(spec.spots)
    chol = cholesky_factor(spec.corr_matrix)
    vol_fns = _resolve_vol_callables(vol_surfaces, n_assets)

    dt = spec.maturity / float(n_steps)
    sqrt_dt = float(np.sqrt(dt))
    rng = np.random.default_rng(seed)
    disc = float(np.exp(-spec.rate * spec.maturity))

    check_up = spec.barrier_level is not None and spec.barrier_type == "up-and-out"
    check_down = spec.barrier_level is not None and spec.barrier_type == "down-and-out"

    disc_payoffs = np.empty(n_paths, dtype=float)
    knockouts = 0

    for p in range(n_paths):
        s = spec.spots.copy()
        ko = False
        if check_up or check_down:
            init_b = float(np.dot(s, spec.weights))
            if (check_up and init_b >= spec.barrier_level) or (
                check_down and init_b <= spec.barrier_level
            ):
                ko = True

        for step in range(n_steps):
            t_cur = step * dt
            z = rng.standard_normal(n_assets)
            dw = chol @ z * sqrt_dt
            for a in range(n_assets):
                sig = float(np.asarray(vol_fns[a](s[a], t_cur)).item())
                drift = (spec.rate - spec.dividend_yields[a] - 0.5 * sig * sig) * dt
                s[a] *= float(np.exp(drift + sig * dw[a]))

            if not ko and (check_up or check_down):
                b_val = float(np.dot(s, spec.weights))
                if (check_up and b_val >= spec.barrier_level) or (
                    check_down and b_val <= spec.barrier_level
                ):
                    ko = True

        if ko:
            knockouts += 1
            disc_payoffs[p] = 0.0
        else:
            b_term = float(np.dot(s, spec.weights))
            payoff = (
                max(b_term - spec.strike, 0.0)
                if spec.option_type == "call"
                else max(spec.strike - b_term, 0.0)
            )
            disc_payoffs[p] = disc * payoff

    price = float(np.mean(disc_payoffs))
    std_error = float(np.std(disc_payoffs, ddof=1) / np.sqrt(n_paths))
    runtime_sec = time.perf_counter() - t0
    return MCResult(
        price=price,
        std_error=std_error,
        ci_low=price - 1.96 * std_error,
        ci_high=price + 1.96 * std_error,
        knockout_rate=knockouts / float(n_paths),
        n_paths=n_paths,
        n_steps=n_steps,
        runtime_sec=runtime_sec,
    )
