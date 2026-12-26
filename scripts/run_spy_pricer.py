"""Load the Kaggle-trained SPY XGBoost JSON model, calibrate Dupire local vol, and benchmark MC pricing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vol_pricer.evaluation import run_stress_tests
from vol_pricer.local_vol import calibrate_dupire_local_vol
from vol_pricer.mc_cpp_wrapper import CPP_AVAILABLE, price_basket_barrier_cpp
from vol_pricer.monte_carlo import (
    BasketBarrierSpec,
    price_basket_barrier_mc,
    price_basket_barrier_naive,
)
from vol_pricer.vol_surface import VolSurfaceModel, check_static_arbitrage, plot_vol_surface


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real SPY surface calibration and exotic pricer benchmark.")
    parser.add_argument("--model", type=str, default="models/spy_vol_surface_xgb.json")
    parser.add_argument("--plot-out", type=str, default="data/cache/spy_vol_surface.png")
    parser.add_argument("--out", type=str, default="data/cache/spy_benchmark_metrics.json")
    parser.add_argument("--n-paths-naive", type=int, default=2_000)
    parser.add_argument("--n-paths-fast", type=int, default=200_000)
    parser.add_argument("--n-steps", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model = VolSurfaceModel.load(args.model)
    ctx = model.metadata.get("extra", {}).get("latest_test_context", {})
    spot = float(ctx.get("spot", 475.31))
    prev_atm = float(ctx.get("prev_atm_iv_30d", 0.108))
    rv_20d = float(ctx.get("rv_20d", 0.097))
    quote_date = str(ctx.get("quote_date", "2023-12-29"))

    rate = 0.05
    div_y = 0.015
    strikes = np.linspace(spot * 0.85, spot * 1.15, 13)
    maturities = np.array([21, 42, 63, 126, 252], dtype=float) / 365.0

    raw_iv = model.predict_surface_grid(
        spot=spot,
        strikes=strikes,
        maturities=maturities,
        rate=rate,
        dividend_yield=div_y,
        option_type="otm",
        extra_features={"prev_atm_iv_30d": prev_atm, "rv_20d": rv_20d},
        use_forward_moneyness=False,
    )
    lv_surface = calibrate_dupire_local_vol(
        spot, strikes, maturities, raw_iv, rate, div_y, smoothing_std=0.005
    )

    raw_arb = check_static_arbitrage(spot, strikes, maturities, raw_iv, rate, div_y)
    smooth_arb = check_static_arbitrage(spot, strikes, maturities, lv_surface.iv_grid_used, rate, div_y)

    plot_path = plot_vol_surface(
        strikes,
        maturities,
        lv_surface.iv_grid_used,
        spot,
        args.plot_out,
        title=f"SPY Smoothed Implied Vol Surface ({quote_date})",
    )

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
        strike=round(spot, 2),
        maturity=0.5,
        rate=rate,
        dividend_yields=np.array([div_y, div_y, div_y]),
        corr_matrix=corr,
        option_type="call",
        barrier_level=round(spot * 1.15, 2),
        barrier_type="up-and-out",
    )

    res_naive = price_basket_barrier_naive(
        spec, [lv_surface] * 3, n_paths=args.n_paths_naive, n_steps=args.n_steps, seed=args.seed
    )
    res_numpy = price_basket_barrier_mc(
        spec,
        [lv_surface] * 3,
        n_paths=args.n_paths_fast,
        n_steps=args.n_steps,
        antithetic=True,
        seed=args.seed,
        track_correlation=False,
    )
    res_corr = price_basket_barrier_mc(
        spec,
        [lv_surface] * 3,
        n_paths=50_000,
        n_steps=args.n_steps,
        antithetic=True,
        seed=args.seed,
        track_correlation=True,
    )

    naive_pps = res_naive.n_paths / max(res_naive.runtime_sec, 1e-9)
    numpy_pps = res_numpy.n_paths / max(res_numpy.runtime_sec, 1e-9)

    cpp_report = None
    if CPP_AVAILABLE:
        res_cpp = price_basket_barrier_cpp(
            spec,
            [lv_surface] * 3,
            n_paths=args.n_paths_fast,
            n_steps=args.n_steps,
            antithetic=True,
            seed=args.seed,
        )
        cpp_pps = res_cpp.n_paths / max(res_cpp.runtime_sec, 1e-9)
        cpp_report = {
            "n_paths": res_cpp.n_paths,
            "price": res_cpp.price,
            "std_error": res_cpp.std_error,
            "knockout_rate": res_cpp.knockout_rate,
            "runtime_sec": res_cpp.runtime_sec,
            "paths_per_sec": cpp_pps,
            "throughput_speedup_vs_naive": cpp_pps / max(naive_pps, 1e-9),
            "throughput_speedup_vs_numpy": cpp_pps / max(numpy_pps, 1e-9),
        }

    stress = run_stress_tests(
        spec, [lv_surface] * 3, n_paths=20_000, n_steps=args.n_steps, seed=args.seed
    )

    report = {
        "model_path": args.model,
        "quote_date": quote_date,
        "spot": spot,
        "barrier_level": spec.barrier_level,
        "surface_arbitrage": {
            "raw_xgb": raw_arb,
            "smoothed_spline": smooth_arb,
        },
        "local_vol_calibration": {
            "min_local_vol": float(lv_surface.local_vol_grid.min()),
            "max_local_vol": float(lv_surface.local_vol_grid.max()),
            "clamped_fraction": lv_surface.clamped_fraction,
        },
        "pricing_benchmark": {
            "n_steps": args.n_steps,
            "naive": {
                "n_paths": res_naive.n_paths,
                "price": res_naive.price,
                "std_error": res_naive.std_error,
                "runtime_sec": res_naive.runtime_sec,
                "paths_per_sec": naive_pps,
            },
            "numpy_vectorized": {
                "n_paths": res_numpy.n_paths,
                "price": res_numpy.price,
                "std_error": res_numpy.std_error,
                "knockout_rate": res_numpy.knockout_rate,
                "runtime_sec": res_numpy.runtime_sec,
                "paths_per_sec": numpy_pps,
                "throughput_speedup_vs_naive": numpy_pps / max(naive_pps, 1e-9),
            },
            "cpp_openmp": cpp_report,
            "correlation_check_50k": {
                "max_corr_error": res_corr.max_corr_error,
                "empirical_corr": res_corr.empirical_corr.tolist() if res_corr.empirical_corr is not None else None,
            },
        },
        "stress_tests": stress,
        "plot_path": str(plot_path),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved SPY benchmark report to {out_path}")


if __name__ == "__main__":
    main()
