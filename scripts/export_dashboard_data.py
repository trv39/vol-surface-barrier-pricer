"""Export verified SPY surfaces, model comparisons, and benchmarks for the GitHub Pages dashboard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vol_pricer.black_scholes import bs_up_and_out_call
from vol_pricer.local_vol import calibrate_dupire_local_vol
from vol_pricer.mc_cpp_wrapper import CPP_AVAILABLE, price_basket_barrier_cpp
from vol_pricer.monte_carlo import BasketBarrierSpec, price_basket_barrier_mc
from vol_pricer.vol_surface import VolSurfaceModel, check_static_arbitrage


def _round_grid(arr: np.ndarray, digits: int = 5) -> list[list[float]]:
    return [[round(float(v), digits) for v in row] for row in arr]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export static JSON/JS payload for docs/index.html.")
    parser.add_argument("--comparison-json", type=str, default="data/cache/spy_model_comparison.json")
    parser.add_argument("--bench-json", type=str, default="data/cache/benchmark_metrics.json")
    parser.add_argument("--spy-bench-json", type=str, default="data/cache/spy_benchmark_metrics.json")
    parser.add_argument("--model", type=str, default="models/spy_vol_surface_xgb.json")
    parser.add_argument("--out-dir", type=str, default="docs/data")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    comp = json.loads(Path(args.comparison_json).read_text(encoding="utf-8"))
    bench = json.loads(Path(args.bench_json).read_text(encoding="utf-8"))
    spy_bench = json.loads(Path(args.spy_bench_json).read_text(encoding="utf-8"))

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
        spot,
        strikes,
        maturities,
        rate=rate,
        dividend_yield=div_y,
        option_type="otm",
        extra_features={"prev_atm_iv_30d": prev_atm, "rv_20d": rv_20d},
        use_forward_moneyness=False,
    )
    lv = calibrate_dupire_local_vol(spot, strikes, maturities, raw_iv, rate, div_y, smoothing_std=0.005)
    raw_arb = check_static_arbitrage(spot, strikes, maturities, raw_iv, rate, div_y)
    smooth_arb = check_static_arbitrage(spot, strikes, maturities, lv.iv_grid_used, rate, div_y)

    exact_1d = bs_up_and_out_call(100.0, 100.0, 120.0, 0.5, 0.045, 0.22, 0.015)
    spec_1d = BasketBarrierSpec(
        spots=np.array([100.0]),
        weights=np.array([1.0]),
        strike=100.0,
        maturity=0.5,
        rate=0.045,
        dividend_yields=np.array([0.015]),
        corr_matrix=np.array([[1.0]]),
        option_type="call",
        barrier_level=120.0,
        barrier_type="up-and-out",
    )
    r_1d_disc = price_basket_barrier_mc(
        spec_1d, [0.22], n_paths=100_000, n_steps=64, antithetic=True, seed=42, track_correlation=False, brownian_bridge=False
    )
    r_1d_bb = price_basket_barrier_mc(
        spec_1d, [0.22], n_paths=100_000, n_steps=64, antithetic=True, seed=42, track_correlation=False, brownian_bridge=True
    )

    corr = np.array([[1.0, 0.65, 0.40], [0.65, 1.0, 0.50], [0.40, 0.50, 1.0]])
    spec_spy = BasketBarrierSpec(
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
    r_np_bb = price_basket_barrier_mc(
        spec_spy, [lv] * 3, n_paths=200_000, n_steps=64, antithetic=True, seed=42, track_correlation=False, brownian_bridge=True
    )
    np_bb_pps = r_np_bb.n_paths / max(r_np_bb.runtime_sec, 1e-9)

    cpp_bb_rec = None
    if CPP_AVAILABLE:
        r_cpp_bb = price_basket_barrier_cpp(
            spec_spy, [lv] * 3, n_paths=200_000, n_steps=64, antithetic=True, seed=42, brownian_bridge=True
        )
        cpp_bb_rec = {
            "price": round(r_cpp_bb.price, 4),
            "std_error": round(r_cpp_bb.std_error, 4),
            "knockout_rate": round(r_cpp_bb.knockout_rate, 4),
            "runtime_sec": round(r_cpp_bb.runtime_sec, 4),
            "paths_per_sec": round(r_cpp_bb.n_paths / max(r_cpp_bb.runtime_sec, 1e-9), 1),
        }

    pb = spy_bench["pricing_benchmark"]
    payload = {
        "meta": {
            "quote_date": quote_date,
            "spot": round(spot, 2),
            "rate": rate,
            "dividend_yield": div_y,
            "prev_atm_iv_30d": round(prev_atm, 5),
            "rv_20d": round(rv_20d, 5),
            "raw_rows_total": 9468584,
            "clean_rows_total": 4138342,
            "n_trading_days": 3489,
            "test_rows": 654740,
        },
        "surface": {
            "strikes": [round(float(k), 2) for k in strikes],
            "moneyness": [round(float(k / spot), 4) for k in strikes],
            "maturities": [round(float(t), 5) for t in maturities],
            "maturities_days": [21, 42, 63, 126, 252],
            "raw_iv": _round_grid(raw_iv, 5),
            "smoothed_iv": _round_grid(lv.iv_grid_used, 5),
            "local_vol": _round_grid(lv.local_vol_grid, 5),
            "raw_arbitrage_violations": int(raw_arb["total_violations"]),
            "smoothed_arbitrage_violations": int(smooth_arb["total_violations"]),
            "total_arbitrage_checks": int(raw_arb["total_checks"]),
            "clamped_fraction": round(float(lv.clamped_fraction), 4),
        },
        "model_comparison": comp["model_comparison"],
        "xgb_gain_importance_share": comp["xgb_gain_importance_share"],
        "error_breakdown_test": comp["error_breakdown_test"]["xgboost"],
        "smile_slices_latest_date": comp["smile_slices_latest_date"],
        "bs_convergence": bench["bs_convergence"],
        "barrier_validation_1d": {
            "exact": round(exact_1d, 5),
            "discrete": round(r_1d_disc.price, 5),
            "brownian_bridge": round(r_1d_bb.price, 5),
            "discrete_bias": round(r_1d_disc.price - exact_1d, 5),
            "bb_bias": round(r_1d_bb.price - exact_1d, 5),
            "bb_se": round(r_1d_bb.std_error, 5),
            "bias_reduction_pct": round((1.0 - abs(r_1d_bb.price - exact_1d) / abs(r_1d_disc.price - exact_1d)) * 100.0, 1),
        },
        "throughput": {
            "naive_discrete_pps": round(float(pb["naive"]["paths_per_sec"]), 1),
            "numpy_discrete_pps": round(float(pb["numpy_vectorized"]["paths_per_sec"]), 1),
            "numpy_bb_pps": round(float(np_bb_pps), 1),
            "cpp_bb_pps": cpp_bb_rec["paths_per_sec"] if cpp_bb_rec else None,
            "cpp_discrete_pps": round(float(pb["cpp_openmp"]["paths_per_sec"]), 1) if pb.get("cpp_openmp") else None,
            "numpy_bb_price": round(r_np_bb.price, 4),
            "cpp_bb_price": cpp_bb_rec["price"] if cpp_bb_rec else None,
        },
        "stress_tests": spy_bench["stress_tests"],
    }

    json_str = json.dumps(payload, indent=2)
    json_path = out_dir / "dashboard_data.json"
    js_path = out_dir / "dashboard_data.js"
    json_path.write_text(json_str, encoding="utf-8")
    js_path.write_text(f"window.DASHBOARD_DATA = {json_str};\n", encoding="utf-8")
    print(f"Exported {json_path} ({json_path.stat().st_size / 1024:.1f} KB)")
    print(f"Exported {js_path} ({js_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
