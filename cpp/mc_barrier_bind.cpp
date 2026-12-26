// pybind11 bindings for the C++17 OpenMP Monte Carlo barrier option pricer.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>

#include "mc_barrier_core.hpp"

namespace py = pybind11;

using Arr1D = py::array_t<double, py::array::c_style | py::array::forcecast>;

py::dict price_basket_barrier_cpp(
    Arr1D spots,
    Arr1D weights,
    Arr1D div_yields,
    Arr1D chol,
    Arr1D strikes,
    Arr1D maturities,
    Arr1D local_vol_grids,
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
    auto b_spots = spots.request();
    auto b_weights = weights.request();
    auto b_divs = div_yields.request();
    auto b_chol = chol.request();
    auto b_strikes = strikes.request();
    auto b_mats = maturities.request();
    auto b_lv = local_vol_grids.request();

    if (b_spots.ndim != 1 || b_weights.ndim != 1 || b_divs.ndim != 1) {
        throw std::invalid_argument("spots, weights, and div_yields must be 1D arrays.");
    }
    const int n_assets = static_cast<int>(b_spots.shape[0]);
    if (b_weights.shape[0] != n_assets || b_divs.shape[0] != n_assets) {
        throw std::invalid_argument("weights and div_yields lengths must match spots.");
    }
    if (b_chol.ndim != 2 || b_chol.shape[0] != n_assets || b_chol.shape[1] != n_assets) {
        throw std::invalid_argument("chol must have shape (n_assets, n_assets).");
    }
    if (b_strikes.ndim != 1 || b_mats.ndim != 1) {
        throw std::invalid_argument("strikes and maturities must be 1D arrays.");
    }
    const int n_strikes = static_cast<int>(b_strikes.shape[0]);
    const int n_mats = static_cast<int>(b_mats.shape[0]);
    if (b_lv.ndim != 3 || b_lv.shape[0] != n_assets || b_lv.shape[1] != n_mats || b_lv.shape[2] != n_strikes) {
        throw std::invalid_argument("local_vol_grids must have shape (n_assets, n_maturities, n_strikes).");
    }

    const double* p_spots = static_cast<const double*>(b_spots.ptr);
    const double* p_weights = static_cast<const double*>(b_weights.ptr);
    const double* p_divs = static_cast<const double*>(b_divs.ptr);
    const double* p_chol = static_cast<const double*>(b_chol.ptr);
    const double* p_strikes = static_cast<const double*>(b_strikes.ptr);
    const double* p_mats = static_cast<const double*>(b_mats.ptr);
    const double* p_lv = static_cast<const double*>(b_lv.ptr);

    vol_pricer::MCOutput out;
    {
        py::gil_scoped_release release;
        out = vol_pricer::price_basket_barrier_cpp_core(
            p_spots, p_weights, p_divs, p_chol, p_strikes, p_mats, p_lv,
            n_assets, n_mats, n_strikes,
            strike, maturity, rate, is_call, barrier_type, barrier_level,
            n_paths, n_steps, antithetic, seed, brownian_bridge
        );
    }

    py::dict result;
    result["price"] = out.price;
    result["std_error"] = out.std_error;
    result["knockout_rate"] = out.knockout_rate;
    result["actual_paths"] = out.actual_paths;
    return result;
}

PYBIND11_MODULE(_mc_cpp, m) {
    m.doc() = "C++17 OpenMP Monte Carlo barrier option pricer";
    m.def(
        "price_basket_barrier_cpp",
        &price_basket_barrier_cpp,
        py::arg("spots"),
        py::arg("weights"),
        py::arg("div_yields"),
        py::arg("chol"),
        py::arg("strikes"),
        py::arg("maturities"),
        py::arg("local_vol_grids"),
        py::arg("strike"),
        py::arg("maturity"),
        py::arg("rate"),
        py::arg("is_call"),
        py::arg("barrier_type"),
        py::arg("barrier_level"),
        py::arg("n_paths"),
        py::arg("n_steps"),
        py::arg("antithetic"),
        py::arg("seed"),
        py::arg("brownian_bridge") = false
    );
}
