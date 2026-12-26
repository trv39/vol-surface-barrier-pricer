# Verified Evaluation Metrics and Limitations

All metrics below were measured directly during execution on Kaggle Linux (14-year SPY options modeling) and macOS Apple Silicon arm64 (Dupire calibration, NumPy/C++17 Monte Carlo pricing, and pytest).

## 1. Real Historical SPY Volatility Surface Benchmark (Kaggle, 2010 to 2023)

* **Dataset:** `dudesurfin/spy-options-eod-volatility-surface-2010-2023` (14 yearly Parquet files, OptionsDX EOD chains)
* **Cleaning and leakage controls:** `9,468,584` raw quotes filtered to `4,138,342` liquid OTM contracts across `3,489` trading days (`0.80 <= K/S <= 1.20`, `7 <= DTE <= 365`, `bid > $0.05`, relative spread `<= 25%`, deduplicated by contract key). Lagged regime features (`prev_atm_iv_30d`, `rv_20d`) are strictly shifted by 1 trading day.
* **Chronological split sizes:**
  * Train (`2010-01-20` to `2020-12-31`): `2,572,399` rows
  * Validation (`2021-01-04` to `2022-06-30`): `911,203` rows
  * Test (`2022-07-01` to `2023-12-29`): `654,740` rows

| Model | Test RMSE | Test MAE | Raw Arb (`2023-12-29`) | Smoothed Arb | Train Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Flat ATM Persistence (`prev_atm_iv_30d`) | `0.06349` | `0.04725` | N/A | N/A | `0.00` |
| Regime-Scaled Parametric SVI | `0.03519` | `0.02552` | `0 / 167` | `0 / 167` | `1.59` |
| Ridge Polynomial Surface | `0.02188` | `0.01531` | `0 / 167` | `0 / 167` | `1.72` |
| XGBoost (`hist`, early-stopped at iter 90) | `0.01860` | `0.01373` | `2 / 167` | `0 / 167` | `18.12` |
| LightGBM (`num_leaves=63`) | `0.01841` | `0.01362` | `2 / 167` | `0 / 167` | `11.72` |

* **Relative gains:** XGBoost reduced out-of-sample test RMSE by `70.7%` vs Flat ATM, `47.1%` vs Parametric SVI, and `15.0%` vs Ridge Polynomial. LightGBM was slightly lower (`0.01841` vs `0.01860`), while XGBoost exported cleanly as a `971.3 KB` portable JSON model (`+ 1.8 KB` metadata) loaded natively on macOS arm64.
* **XGBoost gain importance share:** `log_moneyness` (`37.4%`), `prev_atm_iv_30d` (`28.8%`), `moneyness` (`20.7%`), `time_to_expiry` (`5.3%`), `rv_20d` (`4.9%`), `sqrt_t` (`2.5%`), `is_call` (`0.4%`).

### XGBoost Out-of-Sample Error Breakdown (Test `654,740` contracts)

* **By moneyness (`K / S`):** `0.80-0.90` RMSE `0.02392` (`133,963` rows), `0.90-0.97` RMSE `0.01947` (`174,489`), `0.97-1.03` RMSE `0.01612` (`166,711`), `1.03-1.10` RMSE `0.01532` (`118,867`), `1.10-1.20` RMSE `0.01441` (`60,710`).
* **By maturity (DTE):** `7-30d` RMSE `0.02386` (`231,843`), `30-90d` RMSE `0.01629` (`184,553`), `90-180d` RMSE `0.01403` (`119,235`), `180-365d` RMSE `0.01364` (`119,109`).
* **By volatility regime:** `H2 2022` high-vol RMSE `0.02327` (`259,261` rows, MAE `0.01800`) vs `2023` calm-vol RMSE `0.01477` (`395,479` rows, MAE `0.01093`).

## 2. Static Arbitrage Checks and Dupire Local Volatility Calibration

Evaluated on a 5-maturity by 13-strike grid (`167` total checks: `60` vertical call spread, `55` butterfly convexity, `52` calendar total variance):

* **Real SPY surface (`2023-12-29`, spot `475.31`):** Raw XGBoost `2 / 167` (`1.20%`, 2 butterfly) reduced to `0 / 167` (`0.00%`) after bivariate spline smoothing (`smoothing_std=0.005`); calibrated Dupire local vol spans `0.0609` to `0.7319` (`6.15%` clamped wing nodes).
* **Synthetic options chain (`2,141` rows, test IV RMSE `0.0092`, MAE `0.0068`):** Raw XGBoost `7 / 167` (`4.19%`, 7 butterfly) reduced to `0 / 167` (`0.00%`); calibrated Dupire local vol spans `0.1010` to `0.3147` (`1.54%` clamped).

## 3. Monte Carlo Convergence and Barrier Monitoring Validation

* **European BS convergence (`S=100`, `K=100`, `T=0.5`, `r=0.045`, `q=0.015`, `sigma=0.22`, `64` steps, analytical price `6.8749`):**
  * `1,000` paths: Standard SE `0.3183` vs Antithetic SE `0.2270` (`28.7%` SE reduction)
  * `4,000` paths: Standard SE `0.1648` vs Antithetic SE `0.1262` (`23.4%` SE reduction)
  * `16,000` paths: Standard SE `0.0817` vs Antithetic SE `0.0613` (`25.1%` SE reduction)
  * `64,000` paths: Standard `6.9328` (error `0.0579`, SE `0.0413`) vs Antithetic `6.8657` (error `0.0092`, SE `0.0307`, `25.8%` SE reduction)
* **1D Continuous Barrier Validation (Reiner-Rubinstein analytical up-and-out call `S=100`, `K=100`, `H=120`, `T=0.5`, `sigma=0.22`, `100k` paths, `64` steps):**
  * Analytical exact price: `1.82433`
  * Discrete-monitoring MC: `2.09152` (bias `+0.26718`)
  * Brownian-bridge MC: `1.80530` (bias `-0.01903`, SE `0.01015`, `92.9%` bias reduction vs discrete monitoring)

## 4. Exotic 3-Asset Knock-Out Basket Pricing, Correlation, and Speedup (macOS arm64)

3-asset up-and-out basket call (`weights=[0.40, 0.35, 0.25]`, `T=0.5`, `64` steps, target correlation `[[1.0, 0.65, 0.40], [0.65, 1.0, 0.50], [0.40, 0.50, 1.0]]`, SPY calibrated surface `K=475.31`, `B=546.61`):

| Engine | Monitoring | Paths | Price | Std Error | KO Rate | Time (s) | Paths/sec | Speedup vs Naive |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Python | Discrete | `2,000` | `16.0997` | `0.4122` | N/A | `1.7513` | `1,142` | `1.0x` |
| Vectorized NumPy | Discrete | `200,000` | `16.5986` | `0.0239` | `4.84%` | `0.8139` | `245,745` | `215.2x` |
| C++17 OpenMP | Discrete | `200,000` | `16.5941` | `0.0239` | `4.90%` | `0.1851` | `1,080,527` | `946.2x` (`4.4x` vs NumPy) |
| Vectorized NumPy | Brownian Bridge | `200,000` | `16.0781` | `0.0233` | `5.75%` | `1.2916` | `154,847` | `135.6x` |
| C++17 OpenMP | Brownian Bridge | `200,000` | `16.0783` | `0.0234` | `5.80%` | `0.2729` | `732,857` | `641.7x` (`4.7x` vs NumPy BB) |

* **Synthetic surface discrete benchmark (`200k` paths):** C++17 OpenMP reached `1,296,326 paths/s` (`0.1543s`, `1,106.8x` vs naive Python `1,171 paths/s`, `5.3x` vs NumPy `246,301 paths/s`).
* **Dual correlation diagnostics (`50,000` paths on SPY surface):** Brownian driver max correlation error is `0.00077` (verifying exact Cholesky Gaussian copula sampling), while realized log-return max difference is `0.05278` due to state-dependent local volatility scaling across paths (vs `0.0030` on the smoother synthetic local-vol surface).

## 5. SPY Basket Stress Tests (`20,000` paths, base price `16.6742`, KO `4.81%`)

* Tight barrier (`110%`, `522.84`): price `9.0147` (SE `0.0804`), KO `21.86%`
* Wide barrier (`130%`, `617.90`): price `20.2192` (SE `0.0798`), KO `0.03%`
* Low correlation (`0.20`): price `16.4023` (SE `0.0657`), KO `2.10%`
* Crisis correlation (`0.85`): price `16.5890` (SE `0.0841`), KO `7.33%`
* Parallel vol shock `+0.05`: price `12.6685` (SE `0.1051`), KO `18.17%`
* Parallel vol shock `+0.10`: price `8.3101` (SE `0.1047`), KO `30.89%`

## 6. Honest Limitations

* **OptionsDX IV convention:** Real SPY training uses vendor-provided OptionsDX implied volatilities (`[C_IV]`/`[P_IV]`), which reflect American-style SPY options rather than pure European Black-Scholes inversion.
* **Single-asset surface proxy for basket legs:** The multi-asset SPY benchmark applies the calibrated SPY local-vol surface across all three basket legs because the public Kaggle dataset covers SPY only.
* **Tree smoothness and wing clamping:** Both XGBoost and LightGBM produce minor butterfly kinks (`2 / 167` raw violations on SPY) before bivariate spline smoothing, and extreme Dupire wing nodes (`6.15%` on SPY) are clamped to `[0.05, 1.50]` for numerical stability.
* **Local-vol correlation attenuation:** Under steep local volatility, instantaneous Brownian shocks match the target Cholesky correlation matrix (`0.00077` max error), whereas multi-step realized log-return correlation attenuates (`0.05278` max difference).
* **Brownian-bridge basket approximation:** For multi-asset baskets, the Brownian-bridge exit probability uses the local instantaneous basket diffusion variance at the start of each step (an exact formula for single-asset GBM and a high-accuracy local-diffusion approximation for multi-asset local-vol baskets).
