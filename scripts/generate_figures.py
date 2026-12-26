"""Generate publication-grade figures under docs/figures/ from verified benchmark outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vol_pricer.black_scholes import bs_up_and_out_call
from vol_pricer.local_vol import calibrate_dupire_local_vol
from vol_pricer.mc_cpp_wrapper import CPP_AVAILABLE, price_basket_barrier_cpp
from vol_pricer.monte_carlo import BasketBarrierSpec, price_basket_barrier_mc
from vol_pricer.vol_surface import VolSurfaceModel, plot_vol_surface


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate repo figures from verified metrics.")
    parser.add_argument("--comparison-json", type=str, default="data/cache/spy_model_comparison.json")
    parser.add_argument("--bench-json", type=str, default="data/cache/benchmark_metrics.json")
    parser.add_argument("--spy-bench-json", type=str, default="data/cache/spy_benchmark_metrics.json")
    parser.add_argument("--model", type=str, default="models/spy_vol_surface_xgb.json")
    parser.add_argument("--out-dir", type=str, default="docs/figures")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    comp_path = Path(args.comparison_json)
    bench_path = Path(args.bench_json)
    spy_bench_path = Path(args.spy_bench_json)

    for req_p in (comp_path, bench_path, spy_bench_path):
        if not req_p.exists():
            raise FileNotFoundError(f"Required metrics JSON not found: {req_p}")

    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    spy_bench = json.loads(spy_bench_path.read_text(encoding="utf-8"))

    model = VolSurfaceModel.load(args.model)
    ctx = model.metadata.get("extra", {}).get("latest_test_context", {})
    spot = float(ctx.get("spot", 475.31))
    prev_atm = float(ctx.get("prev_atm_iv_30d", 0.108))
    rv_20d = float(ctx.get("rv_20d", 0.097))
    quote_date = str(ctx.get("quote_date", "2023-12-29"))
    strikes = np.linspace(spot * 0.85, spot * 1.15, 13)
    maturities = np.array([21, 42, 63, 126, 252], dtype=float) / 365.0
    raw_iv = model.predict_surface_grid(
        spot,
        strikes,
        maturities,
        rate=0.05,
        dividend_yield=0.015,
        option_type="otm",
        extra_features={"prev_atm_iv_30d": prev_atm, "rv_20d": rv_20d},
        use_forward_moneyness=False,
    )
    lv = calibrate_dupire_local_vol(spot, strikes, maturities, raw_iv, 0.05, 0.015, smoothing_std=0.005)
    p_surf = plot_vol_surface(
        strikes,
        maturities,
        lv.iv_grid_used,
        spot,
        out_dir / "spy_vol_surface_3d.png",
        title=f"SPY Smoothed Implied Vol Surface ({quote_date})",
    )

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
    res_1d_disc = price_basket_barrier_mc(
        spec_1d, [0.22], n_paths=100_000, n_steps=64, antithetic=True, seed=42, track_correlation=False, brownian_bridge=False
    )
    res_1d_bb = price_basket_barrier_mc(
        spec_1d, [0.22], n_paths=100_000, n_steps=64, antithetic=True, seed=42, track_correlation=False, brownian_bridge=True
    )

    corr = np.array([[1.0, 0.65, 0.40], [0.65, 1.0, 0.50], [0.40, 0.50, 1.0]])
    spec_spy = BasketBarrierSpec(
        spots=np.array([spot, spot, spot]),
        weights=np.array([0.40, 0.35, 0.25]),
        strike=round(spot, 2),
        maturity=0.5,
        rate=0.05,
        dividend_yields=np.array([0.015, 0.015, 0.015]),
        corr_matrix=corr,
        option_type="call",
        barrier_level=round(spot * 1.15, 2),
        barrier_type="up-and-out",
    )
    r_np_bb = price_basket_barrier_mc(
        spec_spy, [lv] * 3, n_paths=200_000, n_steps=64, antithetic=True, seed=42, track_correlation=False, brownian_bridge=True
    )
    np_bb_pps = r_np_bb.n_paths / max(r_np_bb.runtime_sec, 1e-9)
    cpp_bb_pps = None
    if CPP_AVAILABLE:
        r_cpp_bb = price_basket_barrier_cpp(
            spec_spy, [lv] * 3, n_paths=200_000, n_steps=64, antithetic=True, seed=42, brownian_bridge=True
        )
        cpp_bb_pps = r_cpp_bb.n_paths / max(r_cpp_bb.runtime_sec, 1e-9)

    fig = Figure(figsize=(12, 4.8))
    FigureCanvasAgg(fig)
    ax1 = fig.add_subplot(1, 2, 1)
    order = ["flat_atm_baseline", "parametric_svi", "ridge_poly", "xgboost", "lightgbm"]
    labels = ["Flat ATM", "Parametric\nSVI", "Ridge\nPoly", "XGBoost", "LightGBM"]
    rmses = [comp["model_comparison"][k]["test"]["rmse"] for k in order]
    maes = [comp["model_comparison"][k]["test"]["mae"] for k in order]
    x = np.arange(len(order))
    w = 0.36
    b1 = ax1.bar(x - w / 2, rmses, width=w, label="Test RMSE", color="#1f77b4")
    ax1.bar(x + w / 2, maes, width=w, label="Test MAE", color="#ff7f0e")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Implied Volatility Error")
    ax1.set_title("Out-of-Sample SPY Test Error (2022-07 to 2023-12)")
    ax1.legend(fontsize=9)
    ax1.grid(True, axis="y", alpha=0.3)
    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.001, f"{h:.4f}", ha="center", va="bottom", fontsize=7.5)

    ax2 = fig.add_subplot(1, 2, 2)
    xgb_bd = comp["error_breakdown_test"]["xgboost"]
    slice_labels = (
        [f"M:{k}" for k in xgb_bd["moneyness"]]
        + [f"DTE:{k}" for k in xgb_bd["maturity_dte"]]
        + ["H2 2022", "2023"]
    )
    slice_rmses = (
        [v["rmse"] for v in xgb_bd["moneyness"].values()]
        + [v["rmse"] for v in xgb_bd["maturity_dte"].values()]
        + [xgb_bd["regime"]["H2_2022_high_vol"]["rmse"], xgb_bd["regime"]["2023_calm_vol"]["rmse"]]
    )
    colors = (
        ["#2ca02c"] * len(xgb_bd["moneyness"])
        + ["#9467bd"] * len(xgb_bd["maturity_dte"])
        + ["#d62728", "#17becf"]
    )
    y_pos = np.arange(len(slice_labels))
    ax2.barh(y_pos, slice_rmses, color=colors, alpha=0.85)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(slice_labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("XGBoost Test RMSE (IV units)")
    ax2.set_title("XGBoost Error by Moneyness, Maturity & Regime")
    ax2.grid(True, axis="x", alpha=0.3)
    for i, val in enumerate(slice_rmses):
        ax2.text(val + 0.0004, i, f"{val:.4f}", va="center", fontsize=7.5)
    ax2.set_xlim(0, max(slice_rmses) * 1.18)
    fig.tight_layout()
    p_comp = out_dir / "model_comparison_and_regimes.png"
    fig.savefig(p_comp, dpi=150)

    slices = comp["smile_slices_latest_date"]
    fig = Figure(figsize=(12, 4.0))
    FigureCanvasAgg(fig)
    for idx, (_, sl) in enumerate(slices.items(), start=1):
        ax = fig.add_subplot(1, len(slices), idx)
        ax.scatter(sl["moneyness"], sl["actual_iv"], color="black", s=14, label="Market IV", zorder=5)
        ax.plot(sl["moneyness"], sl["xgb_iv"], color="#1f77b4", lw=1.8, label="XGBoost")
        ax.plot(sl["moneyness"], sl["lgbm_iv"], color="#2ca02c", lw=1.5, ls="--", label="LightGBM")
        ax.plot(sl["moneyness"], sl["svi_iv"], color="#d62728", lw=1.3, ls=":", label="Parametric SVI")
        ax.set_xlabel("Moneyness (K / S)")
        if idx == 1:
            ax.set_ylabel("Implied Volatility")
            ax.legend(fontsize=8)
        ax.set_title(f"SPY Smile ({comp['latest_date']}, {int(round(sl['dte']))}d)")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p_smile = out_dir / "spy_smile_actual_vs_predicted.png"
    fig.savefig(p_smile, dpi=150)

    fig = Figure(figsize=(12, 4.5))
    FigureCanvasAgg(fig)
    ax1 = fig.add_subplot(1, 2, 1)
    rows = bench["bs_convergence"]["rows"]
    ns = np.array([r["n_paths"] for r in rows], dtype=float)
    se_std = np.array([r["std_se"] for r in rows], dtype=float)
    se_anti = np.array([r["antithetic_se"] for r in rows], dtype=float)
    ref = se_std[0] * np.sqrt(ns[0] / ns)
    ax1.loglog(ns, se_std, marker="o", label="Standard MC SE", color="#d62728")
    ax1.loglog(ns, se_anti, marker="s", label="Antithetic MC SE (~25% lower)", color="#1f77b4")
    ax1.loglog(ns, ref, ls="--", color="gray", alpha=0.7, label=r"$O(N^{-1/2})$ reference")
    ax1.set_xlabel("Number of Paths (log scale)")
    ax1.set_ylabel("Standard Error (log scale)")
    ax1.set_title("Monte Carlo Convergence (BS Analytical Benchmark)")
    ax1.legend(fontsize=8.5)
    ax1.grid(True, which="both", alpha=0.3)

    ax2 = fig.add_subplot(1, 2, 2)
    pb = spy_bench["pricing_benchmark"]
    eng_labels = ["Naive\nPython", "NumPy\n(Discrete)", "NumPy\n(Bridge)"]
    eng_pps = [pb["naive"]["paths_per_sec"], pb["numpy_vectorized"]["paths_per_sec"], np_bb_pps]
    eng_colors = ["#7f7f7f", "#ff7f0e", "#ffbb78"]
    if cpp_bb_pps is not None:
        eng_labels.append("C++17\n(Bridge)")
        eng_pps.append(cpp_bb_pps)
        eng_colors.append("#2ca02c")
    if pb.get("cpp_openmp"):
        eng_labels.append("C++17\n(Discrete)")
        eng_pps.append(pb["cpp_openmp"]["paths_per_sec"])
        eng_colors.append("#1f77b4")
    bars = ax2.bar(eng_labels, eng_pps, color=eng_colors)
    ax2.set_yscale("log")
    ax2.set_ylabel("Throughput (paths / sec, log scale)")
    ax2.set_title("3-Asset SPY Barrier Pricer Throughput (macOS arm64)")
    ax2.grid(True, axis="y", alpha=0.3)
    for bar, pps in zip(bars, eng_pps):
        lbl = f"{pps/1e3:.1f}k" if pps < 1e6 else f"{pps/1e6:.2f}M"
        ax2.text(bar.get_x() + bar.get_width() / 2, pps * 1.15, lbl, ha="center", va="bottom", fontsize=8)
    ax2.set_ylim(top=max(eng_pps) * 3.0)
    fig.tight_layout()
    p_mc = out_dir / "mc_convergence_and_speedup.png"
    fig.savefig(p_mc, dpi=150)

    fig = Figure(figsize=(12, 4.6))
    FigureCanvasAgg(fig)
    ax1 = fig.add_subplot(1, 2, 1)
    b_labels = ["Analytical\n(Exact)", "Discrete MC\n(64 steps)", "Brownian Bridge\n(64 steps)"]
    b_vals = [exact_1d, res_1d_disc.price, res_1d_bb.price]
    bars = ax1.bar(b_labels, b_vals, color=["#2ca02c", "#d62728", "#1f77b4"], width=0.55)
    ax1.axhline(exact_1d, ls="--", color="black", alpha=0.6)
    ax1.set_ylabel("Up-and-Out Call Price")
    ax1.set_title("1D Barrier Bias: Discrete vs Brownian Bridge (100k paths)")
    ax1.grid(True, axis="y", alpha=0.3)
    for bar, v in zip(bars, b_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_ylim(0, max(b_vals) * 1.18)

    ax2 = fig.add_subplot(1, 2, 2)
    st = spy_bench["stress_tests"]
    st_names = [r["scenario"].replace("_", "\n") for r in st]
    st_prices = [r["price"] for r in st]
    st_ko = [r["knockout_rate"] * 100.0 for r in st]
    x_st = np.arange(len(st))
    ax2.bar(x_st, st_prices, color="#1f77b4", alpha=0.85)
    ax2.set_xticks(x_st)
    ax2.set_xticklabels(st_names, fontsize=7.5)
    ax2.set_ylabel("Basket Barrier Price ($)", color="#1f77b4")
    ax2.set_title("SPY 3-Asset Basket Stress Tests (Price vs Knock-Out %)")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2_r = ax2.twinx()
    ax2_r.plot(x_st, st_ko, color="#d62728", marker="o", lw=1.8)
    ax2_r.set_ylabel("Knock-Out Probability (%)", color="#d62728")
    fig.tight_layout()
    p_stress = out_dir / "barrier_bias_and_stress_tests.png"
    fig.savefig(p_stress, dpi=150)

    for p in (p_surf, p_comp, p_smile, p_mc, p_stress):
        print(f"Generated {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
