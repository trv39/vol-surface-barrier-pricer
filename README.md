# XGBoost-Calibrated Volatility Surface and Exotic Barrier Option Pricer

[![CI](https://github.com/trv39/vol-surface-barrier-pricer/actions/workflows/ci.yml/badge.svg)](https://github.com/trv39/vol-surface-barrier-pricer/actions/workflows/ci.yml)
[![Live Dashboard](https://img.shields.io/badge/Live_Dashboard-GitHub_Pages-38bdf8)](https://trv39.github.io/vol-surface-barrier-pricer/)

**Live Interactive Dashboard (zero-sleep):** https://trv39.github.io/vol-surface-barrier-pricer/

A modular quantitative finance and machine learning project combining:

1. **Implied Volatility Surface Modeling (2010 to 2023 SPY Options):** analytical Black-Scholes pricing, Greeks (Delta, Gamma, Vega, Theta), Brent IV inversion, strict chronological leak-free splits across `4.14M` cleaned liquid SPY contracts (`9.47M` raw), a 5-model benchmark (Flat ATM, Parametric SVI, Ridge Polynomial, XGBoost, LightGBM), static arbitrage verification, and bivariate spline smoothing.
2. **Dupire Local Volatility & C++17 OpenMP Exotic Barrier Pricing:** Black-Scholes Dupire local volatility calibration, Cholesky Gaussian copula Monte Carlo simulation for multi-asset knock-out basket options, antithetic variance reduction, continuous-monitoring Brownian-bridge barrier correction (validated against analytical Reiner-Rubinstein pricing), and an optional C++17 OpenMP (`pybind11`) acceleration backend.

## Key Verified Results

* **Out-of-sample SPY IV accuracy (`2022-07` to `2023-12`, `654,740` contracts):** XGBoost achieved `0.01860` RMSE (`0.01373` MAE), cutting RMSE by `70.7%` vs Flat ATM (`0.06349`), `47.1%` vs Parametric SVI (`0.03519`), and `15.0%` vs Ridge Polynomial (`0.02188`), closely matching LightGBM (`0.01841`).
* **Arbitrage elimination:** Bivariate spline smoothing reduced predicted surface static arbitrage violations from `2/167` (`1.20%`) to `0/167` (`0.00%`) on SPY and from `7/167` (`4.19%`) to `0/167` on synthetic data.
* **Barrier bias & variance reduction:** Antithetic variates cut standard error by `25.8%` (`0.0092` error vs BS exact at `64k` paths), and Brownian-bridge monitoring reduced 1D discrete up-and-out call bias by `92.9%` (`+0.2672` to `-0.0190` vs Reiner-Rubinstein exact `1.8243`).
* **C++17 OpenMP acceleration (macOS arm64):** Reached `1.08M` paths/s discrete (`946x` vs naive Python, `4.4x` vs NumPy) and `733k` paths/s with Brownian-bridge monitoring (`642x` vs naive Python, `4.7x` vs NumPy BB) on the 3-asset SPY basket.

![Model Comparison and Regime Error Breakdown](docs/figures/model_comparison_and_regimes.png)

![SPY Actual vs Predicted Volatility Smiles](docs/figures/spy_smile_actual_vs_predicted.png)

![SPY Smoothed 3D Volatility Surface](docs/figures/spy_vol_surface_3d.png)

![Monte Carlo Convergence and C++17 Speedup](docs/figures/mc_convergence_and_speedup.png)

![Barrier Bias Reduction and SPY Stress Tests](docs/figures/barrier_bias_and_stress_tests.png)

## Repository Structure

* `src/vol_pricer/black_scholes.py`: European Black-Scholes prices, analytical Greeks, Reiner-Rubinstein analytical up-and-out call, and Brent IV solver.
* `src/vol_pricer/data_pipeline.py`: schema inspection, synthetic options chain generator, feature/Greek enrichment, and chronological leak-free splitting.
* `src/vol_pricer/vol_surface.py`: XGBoost surface regressor, portable JSON model I/O, static arbitrage checks, and headless 3D/slice plotting.
* `src/vol_pricer/local_vol.py`: spline-smoothed Dupire local volatility calibration and fast bilinear evaluation.
* `src/vol_pricer/monte_carlo.py`: naive Python and vectorized NumPy multi-asset Cholesky Monte Carlo barrier pricers with Brownian-bridge monitoring and dual driver/return correlation diagnostics.
* `src/vol_pricer/mc_cpp_wrapper.py`: Python wrapper for the optional C++17 OpenMP backend (`cpp/mc_barrier_core.hpp`, `cpp/mc_barrier_bind.cpp`).
* `src/vol_pricer/evaluation.py`: convergence, runtime speedup, correlation preservation, and stress-test routines.
* `scripts/`: reproducible CLI entrypoints (`generate_synthetic_data.py`, `train_vol_surface.py`, `train_kaggle_spy.py`, `run_benchmarks.py`, `run_spy_pricer.py`, `generate_figures.py`, `build_cpp.sh`).
* `tests/`: fast, offline, $0 API cost `pytest` suite (`32` tests) wired into GitHub Actions CI.
* `METRICS.md`: full verified tables, error breakdowns, stress tests, and honest limitations.

## Quickstart (macOS Apple Silicon arm64 or Linux)

Activate your Python 3.12 virtual environment and install dependencies:

```zsh
pip install -r requirements.txt
```

macOS arm64 notes: XGBoost and the optional C++ OpenMP backend require Homebrew `libomp` (`brew install libomp`). Setting `OMP_NUM_THREADS=4` prevents thread oversubscription.

Run the offline test suite (`32` tests):

```zsh
OMP_NUM_THREADS=4 pytest -v
```

Generate synthetic data, train a local XGBoost model, and run the end-to-end benchmark:

```zsh
python scripts/generate_synthetic_data.py --n-dates 24 --seed 42
OMP_NUM_THREADS=4 python scripts/train_vol_surface.py --data data/processed/synthetic_options.csv
OMP_NUM_THREADS=4 python scripts/run_benchmarks.py --model models/vol_surface_xgb.json
```

Build the optional C++17 OpenMP acceleration module:

```zsh
pip install pybind11
zsh scripts/build_cpp.sh
OMP_NUM_THREADS=4 pytest -v
```

## Real 14-Year SPY Training Workflow (Kaggle, Zero Local Raw Storage)

1. Attach `dudesurfin/spy-options-eod-volatility-surface-2010-2023` to a Kaggle Notebook and run `scripts/train_kaggle_spy.py`.
2. Download only the portable JSON artifacts (`spy_vol_surface_xgb.json` and `spy_vol_surface_xgb.meta.json`, ~`973 KB` total) into `models/`.
3. Run `OMP_NUM_THREADS=4 python scripts/run_spy_pricer.py` locally and `OMP_NUM_THREADS=4 python scripts/generate_figures.py` to regenerate charts.

## Limitations

See `METRICS.md` for full details on American-style OptionsDX IV conventions, single-asset surface proxying across basket legs, Dupire wing clamping (`6.15%` on SPY), local-vol return correlation attenuation, and the multi-asset Brownian-bridge local-diffusion approximation.
