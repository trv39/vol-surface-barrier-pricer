set -euo pipefail

EXT_SUFFIX=$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
PYTHON_INCLUDE=$(python -c "import sysconfig; print(sysconfig.get_path('include'))")
PYBIND11_INCLUDE=$(python -c "import pybind11; print(pybind11.get_include())")
OUT_FILE="src/vol_pricer/_mc_cpp${EXT_SUFFIX}"

if [ "$(uname -s)" = "Darwin" ]; then
    LIBOMP_PREFIX=$(brew --prefix libomp)
    clang++ -O3 -std=c++17 -shared -fPIC -undefined dynamic_lookup \
        -Xpreprocessor -fopenmp \
        -I"${LIBOMP_PREFIX}/include" \
        -I"${PYTHON_INCLUDE}" \
        -I"${PYBIND11_INCLUDE}" \
        -Icpp \
        cpp/mc_barrier_bind.cpp \
        -L"${LIBOMP_PREFIX}/lib" -lomp -Wl,-rpath,"${LIBOMP_PREFIX}/lib" \
        -o "${OUT_FILE}"
else
    g++ -O3 -std=c++17 -shared -fPIC -fopenmp \
        -I"${PYTHON_INCLUDE}" \
        -I"${PYBIND11_INCLUDE}" \
        -Icpp \
        cpp/mc_barrier_bind.cpp \
        -o "${OUT_FILE}"
fi

echo "Built ${OUT_FILE}"
