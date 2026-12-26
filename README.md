# XGBoost-Calibrated Volatility Surface and Exotic Barrier Option Pricer

A modular quantitative finance and machine learning project combining:

1. **Black-Scholes analytics and implied volatility surface modeling:** analytical pricing, Greeks (Delta, Gamma, Vega, Theta), Brent implied volatility inversion, leak-free chronological data splits, XGBoost volatility surface prediction, static arbitrage checks, and bivariate spline smoothing.
2. **Dupire local volatility and multi-asset exotic pricing:** Black-Scholes Dupire local volatility calibration, Cholesky-decomposed Gaussian copula Monte Carlo simulation for knock-out basket options, antithetic variance reduction, and an optional C++17 OpenMP (`pybind11`) acceleration module.

## Repository Structure

* `src/vol_pricer/black_scholes.py`: European Black-Scholes prices, analytical Greeks, and Brent IV solver.
* `src/vol_pricer/data_pipeline.py`: schema inspection, synthetic options chain generator, feature/Greek enrichment, and chronological leak-free splitting.
* `src/vol_pricer/vol_surface.py`: XGBoost surface regressor, portable JSON model I/O, static arbitrage checks, and headless 3D/slice plotting.
* `src/vol_pricer/local_vol.py`: spline-smoothed Dupire local volatility calibration and fast bilinear evaluation.
* `src/vol_pricer/monte_carlo.py`: naive Python and vectorized NumPy multi-asset Cholesky Monte Carlo barrier pricers.
* `src/vol_pricer/mc_cpp_wrapper.py`: Python wrapper for the optional C++17 OpenMP backend (`cpp/mc_barrier_core.hpp`, `cpp/mc_barrier_bind.cpp`).
* `src/vol_pricer/evaluation.py`: convergence, runtime speedup, correlation preservation, and stress-test routines.
* `scripts/`: reproducible CLI entrypoints (`generate_synthetic_data.py`, `train_vol_surface.py`, `train_kaggle_spy.py`, `run_benchmarks.py`, `run_spy_pricer.py`, `build_cpp.sh`).
* `tests/`: fast, offline, $0 API cost `pytest` suite (`28` tests).
* `METRICS.md`: verified Kaggle and macOS arm64 evaluation metrics and honest limitations.

## Quickstart (macOS Apple Silicon arm64 or Linux)

Activate your Python 3.12 virtual environment and install dependencies:

```zsh
pip install -r requirements.txt
```

macOS arm64 notes: XGBoost and the optional C++ OpenMP backend require Homebrew `libomp` (`brew install libomp`). Setting `OMP_NUM_THREADS=4` prevents thread oversubscription.

Run the offline test suite:

```zsh
OMP_NUM_THREADS=4 pytest -v
```

Generate synthetic data, train a local XGBoost model, and run the end-to-end benchmark:

```zsh
python scripts/generate_synthetic_data.py --n-dates 24 --seed 42
OMP_NUM_THREADS=4 python scripts/train_vol_surface.py --data data/processed/synthetic_options.csv
OMP_NUM_THREADS=4 python scripts/run_benchmarks.py --model models/vol_surface_xgb.json
```

Optional C++17 OpenMP speedup build:

```zsh
pip install pybind11
zsh scripts/build_cpp.sh
OMP_NUM_THREADS=4 pytest -v
```

## Real 14-Year SPY Training Workflow (Kaggle, Zero Local Raw Storage)

To reproduce the real-market model without storing multi-GB Parquet files locally:

1. Create a Kaggle Notebook attached to `dudesurfin/spy-options-eod-volatility-surface-2010-2023`.
2. Run `scripts/train_kaggle_spy.py` on Kaggle.
3. Download only the portable JSON artifacts (`spy_vol_surface_xgb.json` and `spy_vol_surface_xgb.meta.json`, ~`973 KB` total) into `models/`.
4. Run `OMP_NUM_THREADS=4 python scripts/run_spy_pricer.py` locally to calibrate Dupire local volatility and benchmark Naive vs NumPy vs C++17 OpenMP pricing.

## Key Verified Results and Limitations

Full tables, stress tests, and honest limitations (American-style OptionsDX IV convention, discrete barrier monitoring bias, spline smoothing/clamping on Dupire wings, and state-dependent local-vol correlation attenuation) are documented in `METRICS.md`.
