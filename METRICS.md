# Verified Evaluation Metrics and Limitations

All numbers below were measured directly during execution on Kaggle Linux (XGBoost training) and macOS Apple Silicon arm64 (Dupire calibration, NumPy/C++17 Monte Carlo pricing, and pytest).

## 1. Real Historical SPY Volatility Surface Model (Kaggle, 2010 to 2023)

* **Dataset:** `dudesurfin/spy-options-eod-volatility-surface-2010-2023` (14 yearly Parquet files, OptionsDX EOD chains)
* **Data cleaning & leakage controls:** `9,468,584` raw quotes filtered to `4,138,342` liquid OTM contracts across `3,489` trading days (`0.80 <= K/S <= 1.20`, `7 <= DTE <= 365`, `bid > $0.05`, relative spread `<= 25%`, deduplicated by contract key). Lagged regime features (`prev_atm_iv_30d`, `rv_20d`) are strictly shifted by 1 trading day.
* **Chronological split sizes:**
  * Train (`2010-01-20` to `2020-12-31`): `2,572,399` rows
  * Validation (`2021-01-04` to `2022-06-30`): `911,203` rows
  * Test (`2022-07-01` to `2023-12-29`): `654,740` rows
* **Implied volatility prediction accuracy:**
  * Train: RMSE `0.0189`, MAE `0.0129`
  * Validation: RMSE `0.0270`, MAE `0.0212`
  * Test (out-of-sample): RMSE `0.0186`, MAE `0.0137`
  * Prior-day flat ATM baseline (test): RMSE `0.0635`, MAE `0.0472`
  * Improvement vs baseline: `70.7%` lower RMSE (`70.9%` lower MAE)
* **Runtime and portability:** Trained in `18.12s` (`best_iteration=90`, full pipeline `44.58s`). Exported as portable XGBoost JSON (`971.3 KB` + `1.8 KB` metadata), loaded cleanly on macOS arm64.

## 2. Static Arbitrage Checks and Dupire Local Volatility Calibration

Evaluated on a 5-maturity by 13-strike grid (`167` total checks: `60` vertical call spread, `55` butterfly convexity, `52` calendar total variance):

* **Real SPY surface (`2023-12-29`, spot `475.31`):**
  * Raw XGBoost grid: `2 / 167` violations (`1.20%`, 2 butterfly, 0 vertical, 0 calendar)
  * After bivariate spline smoothing (`smoothing_std=0.005`): `0 / 167` violations (`0.00%`)
  * Calibrated Dupire local vol range: `0.0609` to `0.7319` (`6.15%` clamped nodes)
* **Synthetic options chain (`2,141` rows, test IV RMSE `0.0092`, MAE `0.0068`):**
  * Raw XGBoost grid: `7 / 167` violations (`4.19%`, 7 butterfly)
  * After spline smoothing: `0 / 167` violations (`0.00%`)
  * Calibrated Dupire local vol range: `0.1010` to `0.3147` (`1.54%` clamped nodes)

## 3. Monte Carlo Convergence and Antithetic Variance Reduction

Single-asset European call (`S=100`, `K=100`, `T=0.5`, `r=0.045`, `q=0.015`, `sigma=0.22`, `64` steps, analytical Black-Scholes price `6.8749`):

* `1,000` paths: Standard MC `6.8505` (SE `0.3183`) vs Antithetic `6.6598` (SE `0.2270`, `28.7%` SE reduction)
* `4,000` paths: Standard MC `6.9294` (SE `0.1648`) vs Antithetic `6.9761` (SE `0.1262`, `23.4%` SE reduction)
* `16,000` paths: Standard MC `6.8935` (SE `0.0817`) vs Antithetic `6.8764` (SE `0.0613`, `25.1%` SE reduction)
* `64,000` paths: Standard MC `6.9328` (abs error `0.0579`, SE `0.0413`) vs Antithetic `6.8657` (abs error `0.0092`, SE `0.0307`, `25.8%` SE reduction)

## 4. Exotic 3-Asset Knock-Out Basket Pricing and Speedup (macOS Apple Silicon arm64)

3-asset up-and-out basket call (`weights=[0.40, 0.35, 0.25]`, `T=0.5`, `64` steps, target correlation `[[1.0, 0.65, 0.40], [0.65, 1.0, 0.50], [0.40, 0.50, 1.0]]`):

* **Real SPY local-vol surface (`K=475.31`, `B=546.61`):**
  * Naive Python (`2,000` paths): price `16.0997` (SE `0.4122`), `1.7513s` (`1,142 paths/s`)
  * Vectorized NumPy (`200,000` paths): price `16.5986` (SE `0.0239`, KO `4.84%`), `0.8139s` (`245,745 paths/s`, `215.2x` vs naive)
  * C++17 OpenMP (`200,000` paths): price `16.5941` (SE `0.0239`, KO `4.90%`), `0.1851s` (`1,080,527 paths/s`, `946.2x` vs naive, `4.4x` vs NumPy)
* **Synthetic local-vol surface (`K=450.0`, `B=540.0`):**
  * Naive Python (`2,000` paths): `1,171 paths/s` (`1.7076s`)
  * Vectorized NumPy (`200,000` paths): `246,301 paths/s` (`0.8120s`, `210.3x` vs naive)
  * C++17 OpenMP (`200,000` paths): `1,296,326 paths/s` (`0.1543s`, `1,106.8x` vs naive, `5.3x` vs NumPy)

## 5. Correlation Preservation and Stress Tests

* **Correlation preservation (`50,000` paths):**
  * Synthetic smooth local-vol surface: max realized correlation error `0.0030` across all pairs.
  * Real SPY steep local-vol surface (`0.0609` to `0.7319`): realized log-return max correlation error `0.0528` (`0.5993` vs `0.65`, `0.3517` vs `0.40`, `0.4472` vs `0.50`), caused by state-dependent local volatility scaling across paths while Brownian drivers follow the exact Cholesky factor.
* **Real SPY basket stress tests (`20,000` paths, base price `16.6742`, KO `4.81%`):**
  * Tight barrier (`110%`, `522.84`): price `9.0147` (SE `0.0804`), KO `21.86%`
  * Wide barrier (`130%`, `617.90`): price `20.2192` (SE `0.0798`), KO `0.03%`
  * Low correlation (`0.20`): price `16.4023` (SE `0.0657`), KO `2.10%`
  * Crisis correlation (`0.85`): price `16.5890` (SE `0.0841`), KO `7.33%`
  * Vol shock `+0.05`: price `12.6685` (SE `0.1051`), KO `18.17%`
  * Vol shock `+0.10`: price `8.3101` (SE `0.1047`), KO `30.89%`

## 6. Honest Limitations

* **OptionsDX IV convention:** Real SPY training uses vendor-provided OptionsDX implied volatilities (`[C_IV]`/`[P_IV]`), which reflect American-style SPY options rather than pure European Black-Scholes inversion.
* **Single-asset surface proxy for basket legs:** The multi-asset SPY benchmark applies the calibrated SPY local-vol surface across all three basket legs because the public Kaggle dataset covers SPY only.
* **Discrete barrier monitoring:** Barriers are checked at discrete simulation steps (`64` steps), which slightly underestimates continuous-monitoring knock-out probability compared to Brownian-bridge correction.
* **Tree smoothness and local-vol clamping:** Raw XGBoost predictions are piecewise constant and produce minor butterfly convexity kinks (`1.20%` on SPY, `4.19%` on synthetic). Spline smoothing removes static arbitrage violations on the grid, and extreme wing nodes (`6.15%` on SPY) are clamped to `[0.05, 1.50]` for numerical stability.
* **Local-vol correlation attenuation:** Under steep local volatility, instantaneous Brownian shocks preserve the exact Cholesky correlation matrix, whereas realized multi-step log-return correlation attenuates slightly (`0.0528` max difference on SPY).
