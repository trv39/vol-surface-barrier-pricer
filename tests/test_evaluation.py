"""Unit tests for convergence, speedup, and stress-test evaluation helpers."""

import numpy as np

from vol_pricer.evaluation import (
    run_bs_convergence_study,
    run_speedup_benchmark,
    run_stress_tests,
)
from vol_pricer.local_vol import calibrate_dupire_local_vol
from vol_pricer.monte_carlo import BasketBarrierSpec


def test_convergence_reduces_standard_error_and_matches_bs():
    conv = run_bs_convergence_study(path_counts=(1_000, 4_000), n_steps=24, seed=42)
    r0, r1 = conv["rows"]
    assert r1["antithetic_se"] < r0["antithetic_se"]
    assert r1["se_reduction_pct"] > 0.0
    assert r1["antithetic_abs_error"] < 4.0 * r1["antithetic_se"] + 0.05


def test_speedup_and_stress_tests_ordering():
    spot = 100.0
    strikes = np.linspace(80.0, 120.0, 11)
    maturities = np.array([0.1, 0.25, 0.5, 1.0])
    flat_iv = np.full((len(maturities), len(strikes)), 0.20)
    lv = calibrate_dupire_local_vol(spot, strikes, maturities, flat_iv, 0.04, 0.01, smoothing_std=0.0)

    corr = np.array([[1.0, 0.5], [0.5, 1.0]])
    spec = BasketBarrierSpec(
        spots=np.array([spot, spot]),
        weights=np.array([0.5, 0.5]),
        strike=spot,
        maturity=0.5,
        rate=0.04,
        dividend_yields=np.array([0.01, 0.01]),
        corr_matrix=corr,
        option_type="call",
        barrier_level=120.0,
        barrier_type="up-and-out",
    )

    spd = run_speedup_benchmark(spec, [lv, lv], n_paths_naive=300, n_paths_vec=2_000, n_steps=24, seed=42)
    assert spd["vectorized_matched_paths"]["speedup_vs_naive"] > 2.0
    assert spd["vectorized_large"]["max_corr_error"] < 0.02

    stress = run_stress_tests(spec, [lv, lv], n_paths=3_000, n_steps=24, seed=42)
    by_name = {row["scenario"]: row for row in stress}
    assert by_name["wide_barrier_130pct"]["price"] > by_name["tight_barrier_110pct"]["price"]
    assert by_name["wide_barrier_130pct"]["knockout_rate"] < by_name["tight_barrier_110pct"]["knockout_rate"]
