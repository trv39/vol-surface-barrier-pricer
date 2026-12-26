// Core C++17 multi-asset local-volatility Cholesky Monte Carlo barrier option pricer.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace vol_pricer {

struct MCOutput {
    double price;
    double std_error;
    double knockout_rate;
    int actual_paths;
};

struct Xoshiro256StarStar {
    uint64_t s[4];

    static uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    explicit Xoshiro256StarStar(uint64_t seed) {
        uint64_t x = seed;
        for (int i = 0; i < 4; ++i) {
            s[i] = splitmix64(x);
        }
    }

    static inline uint64_t rotl(const uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next_u64() {
        const uint64_t result = rotl(s[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    inline double next_uniform() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    inline double next_normal(bool& has_spare, double& spare) {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        double u = 0.0, v = 0.0, s_sq = 0.0;
        do {
            u = 2.0 * next_uniform() - 1.0;
            v = 2.0 * next_uniform() - 1.0;
            s_sq = u * u + v * v;
        } while (s_sq >= 1.0 || s_sq == 0.0);
        const double mul = std::sqrt(-2.0 * std::log(s_sq) / s_sq);
        spare = v * mul;
        has_spare = true;
        return u * mul;
    }
};

inline double interp_1d(double x, const double* xs, const double* ys, int n) {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    int lo = 0;
    int hi = n - 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (xs[mid] <= x) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const double dx = xs[hi] - xs[lo];
    const double w = (dx > 0.0) ? (x - xs[lo]) / dx : 0.0;
    return ys[lo] + w * (ys[hi] - ys[lo]);
}

inline double basket_step_var_dt(
    const double* s_prev,
    const double* sigs,
    const double* weights,
    const double* chol_row_major,
    int n_assets,
    double basket_prev,
    double dt
) {
    double var_sum = 0.0;
    const double inv_b = 1.0 / std::max(basket_prev, 1e-16);
    for (int j = 0; j < n_assets; ++j) {
        double v_j = 0.0;
        for (int a = j; a < n_assets; ++a) {
            const double u_a = s_prev[a] * sigs[a] * weights[a] * inv_b;
            v_j += u_a * chol_row_major[static_cast<size_t>(a) * n_assets + j];
        }
        var_sum += v_j * v_j;
    }
    return std::max(var_sum * dt, 1e-16);
}

inline MCOutput price_basket_barrier_cpp_core(
    const double* spots_init,
    const double* weights,
    const double* div_yields,
    const double* chol_row_major,
    const double* strikes,
    const double* maturities,
    const double* local_vol_grids,
    int n_assets,
    int n_maturities,
    int n_strikes,
    double strike,
    double maturity,
    double rate,
    bool is_call,
    int barrier_type,
    double barrier_level,
    int n_paths,
    int n_steps,
    bool antithetic,
    uint64_t seed,
    bool brownian_bridge = false
) {
    const int half_paths = antithetic ? ((n_paths + 1) / 2) : n_paths;
    const int actual_paths = antithetic ? (half_paths * 2) : n_paths;

    const double dt = maturity / static_cast<double>(n_steps);
    const double sqrt_dt = std::sqrt(dt);
    const double disc = std::exp(-rate * maturity);

    std::vector<double> lv_step_slices(static_cast<size_t>(n_steps) * n_assets * n_strikes);
    for (int step = 0; step < n_steps; ++step) {
        const double t_cur = step * dt;
        const double t_clamped = std::min(std::max(t_cur, maturities[0]), maturities[n_maturities - 1]);
        int t_idx = 0;
        while (t_idx < n_maturities - 2 && maturities[t_idx + 1] <= t_clamped) {
            ++t_idx;
        }
        const double t0 = maturities[t_idx];
        const double t1 = maturities[t_idx + 1];
        const double wt = (t1 > t0) ? ((t_clamped - t0) / (t1 - t0)) : 0.0;

        for (int a = 0; a < n_assets; ++a) {
            const size_t base_a = static_cast<size_t>(a) * n_maturities * n_strikes;
            const double* row0 = local_vol_grids + base_a + static_cast<size_t>(t_idx) * n_strikes;
            const double* row1 = local_vol_grids + base_a + static_cast<size_t>(t_idx + 1) * n_strikes;
            double* dst = lv_step_slices.data() + (static_cast<size_t>(step) * n_assets + a) * n_strikes;
            for (int k = 0; k < n_strikes; ++k) {
                dst[k] = (1.0 - wt) * row0[k] + wt * row1[k];
            }
        }
    }

    double init_basket = 0.0;
    for (int a = 0; a < n_assets; ++a) {
        init_basket += spots_init[a] * weights[a];
    }
    const bool init_ko =
        (barrier_type == 1 && init_basket >= barrier_level) ||
        (barrier_type == 2 && init_basket <= barrier_level);

    double sum_payoff = 0.0;
    double sum_payoff_sq = 0.0;
    double sum_ko_prob = 0.0;

    #pragma omp parallel reduction(+:sum_payoff, sum_payoff_sq, sum_ko_prob)
    {
        std::vector<double> s_pos(n_assets);
        std::vector<double> s_neg(n_assets);
        std::vector<double> s_prev_pos(n_assets);
        std::vector<double> s_prev_neg(n_assets);
        std::vector<double> sig_pos(n_assets);
        std::vector<double> sig_neg(n_assets);
        std::vector<double> z(n_assets);
        std::vector<double> dw(n_assets);

        #pragma omp for schedule(static)
        for (int p = 0; p < half_paths; ++p) {
            Xoshiro256StarStar rng(seed + static_cast<uint64_t>(p) * 0x9e3779b97f4a7c15ULL + 1ULL);
            bool has_spare = false;
            double spare = 0.0;

            for (int a = 0; a < n_assets; ++a) {
                s_pos[a] = spots_init[a];
                if (antithetic) {
                    s_neg[a] = spots_init[a];
                }
            }
            double alive_pos = init_ko ? 0.0 : 1.0;
            double alive_neg = init_ko ? 0.0 : 1.0;
            double b_prev_pos = init_basket;
            double b_prev_neg = init_basket;

            for (int step = 0; step < n_steps; ++step) {
                for (int a = 0; a < n_assets; ++a) {
                    z[a] = rng.next_normal(has_spare, spare);
                }
                for (int a = 0; a < n_assets; ++a) {
                    double acc = 0.0;
                    const double* chol_row = chol_row_major + static_cast<size_t>(a) * n_assets;
                    for (int b = 0; b <= a; ++b) {
                        acc += chol_row[b] * z[b];
                    }
                    dw[a] = acc * sqrt_dt;
                }

                const size_t step_offset = static_cast<size_t>(step) * n_assets * n_strikes;
                double basket_pos = 0.0;
                double basket_neg = 0.0;

                for (int a = 0; a < n_assets; ++a) {
                    const double* row_t = lv_step_slices.data() + step_offset + static_cast<size_t>(a) * n_strikes;
                    s_prev_pos[a] = s_pos[a];
                    const double sp = interp_1d(s_pos[a], strikes, row_t, n_strikes);
                    sig_pos[a] = sp;
                    const double drift_p = (rate - div_yields[a] - 0.5 * sp * sp) * dt;
                    s_pos[a] *= std::exp(drift_p + sp * dw[a]);
                    basket_pos += s_pos[a] * weights[a];

                    if (antithetic) {
                        s_prev_neg[a] = s_neg[a];
                        const double sn = interp_1d(s_neg[a], strikes, row_t, n_strikes);
                        sig_neg[a] = sn;
                        const double drift_n = (rate - div_yields[a] - 0.5 * sn * sn) * dt;
                        s_neg[a] *= std::exp(drift_n - sn * dw[a]);
                        basket_neg += s_neg[a] * weights[a];
                    }
                }

                if (barrier_type == 1) {
                    if (basket_pos >= barrier_level) {
                        alive_pos = 0.0;
                    } else if (brownian_bridge && alive_pos > 0.0 && b_prev_pos < barrier_level) {
                        const double v_dt = basket_step_var_dt(
                            s_prev_pos.data(), sig_pos.data(), weights, chol_row_major, n_assets, b_prev_pos, dt
                        );
                        const double p_hit = std::exp(
                            -2.0 * std::log(barrier_level / b_prev_pos) * std::log(barrier_level / basket_pos) / v_dt
                        );
                        alive_pos *= std::min(1.0, std::max(0.0, 1.0 - p_hit));
                    }
                    if (antithetic) {
                        if (basket_neg >= barrier_level) {
                            alive_neg = 0.0;
                        } else if (brownian_bridge && alive_neg > 0.0 && b_prev_neg < barrier_level) {
                            const double v_dt = basket_step_var_dt(
                                s_prev_neg.data(), sig_neg.data(), weights, chol_row_major, n_assets, b_prev_neg, dt
                            );
                            const double p_hit = std::exp(
                                -2.0 * std::log(barrier_level / b_prev_neg) * std::log(barrier_level / basket_neg) / v_dt
                            );
                            alive_neg *= std::min(1.0, std::max(0.0, 1.0 - p_hit));
                        }
                    }
                } else if (barrier_type == 2) {
                    if (basket_pos <= barrier_level) {
                        alive_pos = 0.0;
                    } else if (brownian_bridge && alive_pos > 0.0 && b_prev_pos > barrier_level) {
                        const double v_dt = basket_step_var_dt(
                            s_prev_pos.data(), sig_pos.data(), weights, chol_row_major, n_assets, b_prev_pos, dt
                        );
                        const double p_hit = std::exp(
                            -2.0 * std::log(b_prev_pos / barrier_level) * std::log(basket_pos / barrier_level) / v_dt
                        );
                        alive_pos *= std::min(1.0, std::max(0.0, 1.0 - p_hit));
                    }
                    if (antithetic) {
                        if (basket_neg <= barrier_level) {
                            alive_neg = 0.0;
                        } else if (brownian_bridge && alive_neg > 0.0 && b_prev_neg > barrier_level) {
                            const double v_dt = basket_step_var_dt(
                                s_prev_neg.data(), sig_neg.data(), weights, chol_row_major, n_assets, b_prev_neg, dt
                            );
                            const double p_hit = std::exp(
                                -2.0 * std::log(b_prev_neg / barrier_level) * std::log(basket_neg / barrier_level) / v_dt
                            );
                            alive_neg *= std::min(1.0, std::max(0.0, 1.0 - p_hit));
                        }
                    }
                }
                b_prev_pos = basket_pos;
                b_prev_neg = basket_neg;
            }

            const double intrinsic_pos = is_call ? std::max(b_prev_pos - strike, 0.0) : std::max(strike - b_prev_pos, 0.0);
            const double pay_pos = disc * alive_pos * intrinsic_pos;
            sum_ko_prob += (1.0 - alive_pos);

            if (antithetic) {
                const double intrinsic_neg = is_call ? std::max(b_prev_neg - strike, 0.0) : std::max(strike - b_prev_neg, 0.0);
                const double pay_neg = disc * alive_neg * intrinsic_neg;
                sum_ko_prob += (1.0 - alive_neg);
                const double paired = 0.5 * (pay_pos + pay_neg);
                sum_payoff += paired;
                sum_payoff_sq += paired * paired;
            } else {
                sum_payoff += pay_pos;
                sum_payoff_sq += pay_pos * pay_pos;
            }
        }
    }

    const double n_samples = static_cast<double>(half_paths);
    const double mean = sum_payoff / n_samples;
    const double var = (n_samples > 1.0)
        ? std::max(0.0, (sum_payoff_sq - n_samples * mean * mean) / (n_samples - 1.0))
        : 0.0;
    const double se = std::sqrt(var / n_samples);

    return MCOutput{
        mean,
        se,
        sum_ko_prob / static_cast<double>(actual_paths),
        actual_paths,
    };
}

}  // namespace vol_pricer
