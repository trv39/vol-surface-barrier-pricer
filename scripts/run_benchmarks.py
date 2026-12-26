"""End-to-end pipeline benchmark: XGBoost surface, Dupire local vol, MC convergence, speedup, and stress tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vol_pricer.evaluation import (
    run_bs_convergence_study,
    run_speedup_benchmark,
    run_stress_tests,
)
from vol_pricer.local_vol import calibrate_dupire_local_vol
from vol_pricer.monte_carlo import BasketBarrierSpec
from vol_pricer.vol_surface import VolSurfaceModel, check_static_arbitrage


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end volatility surface and MC benchmarks.")
    parser.add_argument("--model", type=str, default="models/vol_surface_xgb.json")
    parser.add_argument("--out", type=str, default="data/cache/benchmark_metrics.json")
    parser.add_argument("--n-paths-naive", type=int, default=2_000)
    parser.add_argument("--n-paths-vec", type=int, default=50_000)
    parser.add_argument("--n-steps", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model = VolSurfaceModel.load(args.model)

    spot = 450.0
    rate = 0.045
    div_y = 0.015
    strikes = np.linspace(spot * 0.85, spot * 1.15, 13)
    maturities = np.array([21, 42, 63, 126, 252], dtype=float) / 252.0

    raw_iv = model.predict_surface_grid(spot, strikes, maturities, rate, div_y, option_type="call")
    lv_surface = calibrate_dupire_local_vol(
        spot, strikes, maturities, raw_iv, rate, div_y, smoothing_std=0.005
    )

    raw_arb = check_static_arbitrage(spot, strikes, maturities, raw_iv, rate, div_y)
    smooth_arb = check_static_arbitrage(spot, strikes, maturities, lv_surface.iv_grid_used, rate, div_y)

    corr = np.array(
        [
            [1.0, 0.65, 0.40],
            [0.65, 1.0, 0.50],
            [0.40, 0.50, 1.0],
        ]
    )
    spec = BasketBarrierSpec(
        spots=np.array([spot, spot, spot]),
        weights=np.array([0.40, 0.35, 0.25]),
        strike=spot,
        maturity=0.5,
        rate=rate,
        dividend_yields=np.array([div_y, div_y, div_y]),
        corr_matrix=corr,
        option_type="call",
        barrier_level=round(spot * 1.20, 4),
        barrier_type="up-and-out",
    )

    convergence = run_bs_convergence_study(n_steps=args.n_steps, seed=args.seed)
    speedup = run_speedup_benchmark(
        spec,
        [lv_surface, lv_surface, lv_surface],
        n_paths_naive=args.n_paths_naive,
        n_paths_vec=args.n_paths_vec,
        n_steps=args.n_steps,
        seed=args.seed,
    )
    stress = run_stress_tests(
        spec,
        [lv_surface, lv_surface, lv_surface],
        n_paths=20_000,
        n_steps=args.n_steps,
        seed=args.seed,
    )

    report = {
        "model_path": args.model,
        "surface_arbitrage": {
            "raw_xgb": raw_arb,
            "smoothed_spline": smooth_arb,
        },
        "local_vol_calibration": {
            "min_local_vol": float(lv_surface.local_vol_grid.min()),
            "max_local_vol": float(lv_surface.local_vol_grid.max()),
            "clamped_fraction": lv_surface.clamped_fraction,
        },
        "bs_convergence": convergence,
        "speedup_benchmark": speedup,
        "stress_tests": stress,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved benchmark report to {out_path}")


if __name__ == "__main__":
    main()
