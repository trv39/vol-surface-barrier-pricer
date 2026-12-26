"""XGBoost volatility surface model, portable JSON I/O, static arbitrage checks, and plotting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from xgboost import XGBRegressor

from vol_pricer.black_scholes import bs_price

DEFAULT_FEATURE_COLS = (
    "moneyness",
    "log_moneyness",
    "time_to_expiry",
    "sqrt_t",
    "rate",
    "dividend_yield",
    "is_call",
)

LEAKY_COLUMNS = frozenset(
    {
        "implied_vol",
        "true_iv_synthetic",
        "market_price",
        "delta",
        "gamma",
        "vega",
        "theta",
    }
)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE and MAE in implied volatility units."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yp - yt
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
    }


class VolSurfaceModel:
    """XGBoost regression model for implied volatility surface prediction with portable JSON I/O."""

    def __init__(
        self,
        feature_cols: tuple[str, ...] = DEFAULT_FEATURE_COLS,
        xgb_params: dict[str, Any] | None = None,
    ) -> None:
        leaky = set(feature_cols) & LEAKY_COLUMNS
        if leaky:
            raise ValueError(f"Feature list contains target-leaky columns: {sorted(leaky)}")

        self.feature_cols = tuple(feature_cols)
        default_params: dict[str, Any] = {
            "n_estimators": 300,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 0.9,
            "reg_lambda": 1.0,
            "tree_method": "hist",
            "random_state": 42,
            "n_jobs": 4,
        }
        if xgb_params:
            default_params.update(xgb_params)
        self.xgb_params = default_params
        self.model = XGBRegressor(**self.xgb_params)
        self.is_fitted = False
        self.metadata: dict[str, Any] = {}

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
        target_col: str = "implied_vol",
        early_stopping_rounds: int | None = 30,
    ) -> dict[str, dict[str, float]]:
        """Fit XGBoost on train_df (with optional early stopping on val_df) and return metrics."""
        x_train = train_df[list(self.feature_cols)].to_numpy(dtype=float)
        y_train = train_df[target_col].to_numpy(dtype=float)

        params = dict(self.xgb_params)
        if val_df is not None and len(val_df) > 0 and early_stopping_rounds is not None:
            params["early_stopping_rounds"] = early_stopping_rounds
            self.model = XGBRegressor(**params)
            x_val = val_df[list(self.feature_cols)].to_numpy(dtype=float)
            y_val = val_df[target_col].to_numpy(dtype=float)
            self.model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
        else:
            params.pop("early_stopping_rounds", None)
            self.model = XGBRegressor(**params)
            self.model.fit(x_train, y_train, verbose=False)

        self.is_fitted = True
        metrics: dict[str, dict[str, float]] = {
            "train": compute_regression_metrics(y_train, self.predict(train_df))
        }
        if val_df is not None and len(val_df) > 0:
            metrics["val"] = compute_regression_metrics(
                val_df[target_col].to_numpy(dtype=float), self.predict(val_df)
            )
        return metrics

    def predict(self, df: pd.DataFrame, clip_bounds: tuple[float, float] = (0.01, 3.0)) -> np.ndarray:
        """Predict implied volatilities for a feature DataFrame."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted or loaded before calling predict.")
        x = df[list(self.feature_cols)].to_numpy(dtype=float)
        preds = np.asarray(self.model.predict(x), dtype=float)
        return np.clip(preds, clip_bounds[0], clip_bounds[1])

    def evaluate(self, df: pd.DataFrame, target_col: str = "implied_vol") -> dict[str, float]:
        """Evaluate RMSE and MAE on a labeled options DataFrame."""
        preds = self.predict(df)
        return compute_regression_metrics(df[target_col].to_numpy(dtype=float), preds)

    def predict_surface_grid(
        self,
        spot: float,
        strikes: np.ndarray,
        maturities: np.ndarray,
        rate: float,
        dividend_yield: float = 0.0,
        option_type: str = "call",
        extra_features: dict[str, float] | None = None,
        use_forward_moneyness: bool = True,
    ) -> np.ndarray:
        """Predict implied volatility on a (len(maturities), len(strikes)) grid."""
        strikes_arr = np.asarray(strikes, dtype=float)
        maturities_arr = np.asarray(maturities, dtype=float)
        opt = option_type.strip().lower()
        extras = extra_features or {}

        rows: list[dict[str, float]] = []
        for t in maturities_arr:
            ref_price = spot * np.exp((rate - dividend_yield) * t) if use_forward_moneyness else spot
            sqrt_t = float(np.sqrt(t))
            for k in strikes_arr:
                if opt == "otm":
                    is_call = 1.0 if k >= spot else 0.0
                elif opt in ("c", "call"):
                    is_call = 1.0
                else:
                    is_call = 0.0
                row: dict[str, float] = {
                    "moneyness": float(k / spot),
                    "log_moneyness": float(np.log(k / ref_price)),
                    "time_to_expiry": float(t),
                    "sqrt_t": sqrt_t,
                    "rate": float(rate),
                    "dividend_yield": float(dividend_yield),
                    "is_call": is_call,
                }
                for ek, ev in extras.items():
                    row[ek] = float(ev)
                rows.append(row)
        grid_df = pd.DataFrame(rows)
        preds = self.predict(grid_df)
        return preds.reshape(len(maturities_arr), len(strikes_arr))

    def save(self, model_path: str | Path, extra_metadata: dict[str, Any] | None = None) -> tuple[Path, Path]:
        """Save model to portable XGBoost JSON and companion metadata JSON (no pickle)."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted model.")
        m_path = Path(model_path)
        if m_path.suffix.lower() not in (".json", ".ubj"):
            raise ValueError("Use a portable .json or .ubj extension for XGBoost models.")
        m_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(m_path))

        meta_path = m_path.with_suffix(".meta.json")
        metadata = {
            "feature_cols": list(self.feature_cols),
            "xgb_params": self.xgb_params,
            "model_file": m_path.name,
            "extra": extra_metadata or {},
        }
        self.metadata = metadata
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return m_path, meta_path

    @classmethod
    def load(cls, model_path: str | Path) -> "VolSurfaceModel":
        """Load a portable XGBoost JSON/UBJ model and its companion metadata."""
        m_path = Path(model_path)
        meta_path = m_path.with_suffix(".meta.json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            feature_cols = tuple(meta.get("feature_cols", DEFAULT_FEATURE_COLS))
            xgb_params = meta.get("xgb_params")
        else:
            meta = {}
            feature_cols = DEFAULT_FEATURE_COLS
            xgb_params = None

        instance = cls(feature_cols=feature_cols, xgb_params=xgb_params)
        instance.model = XGBRegressor()
        instance.model.load_model(str(m_path))
        instance.is_fitted = True
        instance.metadata = meta
        return instance


def check_static_arbitrage(
    spot: float,
    strikes: np.ndarray,
    maturities: np.ndarray,
    iv_grid: np.ndarray,
    rate: float,
    dividend_yield: float = 0.0,
    tol: float = 1e-6,
) -> dict[str, float | int]:
    """Check vertical, butterfly convexity, and calendar total-variance arbitrage on an IV grid."""
    strikes_arr = np.asarray(strikes, dtype=float)
    maturities_arr = np.asarray(maturities, dtype=float)
    iv = np.asarray(iv_grid, dtype=float)

    if iv.shape != (len(maturities_arr), len(strikes_arr)):
        raise ValueError(f"iv_grid shape {iv.shape} must match ({len(maturities_arr)}, {len(strikes_arr)}).")
    if np.any(np.diff(strikes_arr) <= 0) or np.any(np.diff(maturities_arr) <= 0):
        raise ValueError("strikes and maturities must be strictly increasing.")

    n_t, n_k = iv.shape
    call_grid = np.asarray(
        bs_price(spot, strikes_arr[None, :], maturities_arr[:, None], rate, iv, "call", dividend_yield),
        dtype=float,
    )

    vertical_diffs = np.diff(call_grid, axis=1)
    vertical_violations = int(np.sum(vertical_diffs > tol))
    vertical_total = int(vertical_diffs.size)

    butterfly_violations = 0
    butterfly_total = 0
    max_butterfly_neg = 0.0
    if n_k >= 3:
        dk_left = strikes_arr[1:-1] - strikes_arr[:-2]
        dk_right = strikes_arr[2:] - strikes_arr[1:-1]
        slope_left = (call_grid[:, 1:-1] - call_grid[:, :-2]) / dk_left[None, :]
        slope_right = (call_grid[:, 2:] - call_grid[:, 1:-1]) / dk_right[None, :]
        second_diff = 2.0 * (slope_right - slope_left) / (dk_left + dk_right)[None, :]
        butterfly_violations = int(np.sum(second_diff < -tol))
        butterfly_total = int(second_diff.size)
        max_butterfly_neg = max(0.0, float(-np.min(second_diff)))

    calendar_violations = 0
    calendar_total = 0
    max_calendar_neg = 0.0
    if n_t >= 2:
        forwards = spot * np.exp((rate - dividend_yield) * maturities_arr)
        log_m_rows = [np.log(strikes_arr / f) for f in forwards]
        low_lm = max(float(row[0]) for row in log_m_rows)
        high_lm = min(float(row[-1]) for row in log_m_rows)
        if high_lm > low_lm:
            common_lm = np.linspace(low_lm, high_lm, n_k)
            total_var = np.empty((n_t, n_k), dtype=float)
            for j in range(n_t):
                iv_interp = np.interp(common_lm, log_m_rows[j], iv[j])
                total_var[j] = (iv_interp ** 2) * maturities_arr[j]
            cal_diffs = np.diff(total_var, axis=0)
            calendar_violations = int(np.sum(cal_diffs < -tol))
            calendar_total = int(cal_diffs.size)
            max_calendar_neg = max(0.0, float(-np.min(cal_diffs)))

    total_checks = vertical_total + butterfly_total + calendar_total
    total_violations = vertical_violations + butterfly_violations + calendar_violations
    return {
        "vertical_violations": vertical_violations,
        "vertical_total_checks": vertical_total,
        "butterfly_violations": butterfly_violations,
        "butterfly_total_checks": butterfly_total,
        "calendar_violations": calendar_violations,
        "calendar_total_checks": calendar_total,
        "total_violations": total_violations,
        "total_checks": total_checks,
        "violation_rate": (total_violations / total_checks) if total_checks > 0 else 0.0,
        "max_butterfly_violation": max_butterfly_neg,
        "max_calendar_violation": max_calendar_neg,
    }


def plot_vol_surface(
    strikes: np.ndarray,
    maturities: np.ndarray,
    iv_grid: np.ndarray,
    spot: float,
    out_path: str | Path,
    title: str = "Predicted Implied Volatility Surface",
) -> Path:
    """Save a 3D volatility surface and smile-slice PNG using a headless Figure canvas."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    moneyness = np.asarray(strikes, dtype=float) / float(spot)
    k_mesh, t_mesh = np.meshgrid(moneyness, np.asarray(maturities, dtype=float))

    fig = Figure(figsize=(10, 4.5))
    FigureCanvasAgg(fig)
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    surf = ax1.plot_surface(k_mesh, t_mesh, iv_grid, cmap="viridis", edgecolor="none", alpha=0.9)
    ax1.set_xlabel("Moneyness (K / S)")
    ax1.set_ylabel("Maturity (Years)")
    ax1.set_zlabel("Implied Volatility")
    ax1.set_title(title)
    fig.colorbar(surf, ax=ax1, shrink=0.6, pad=0.1)

    ax2 = fig.add_subplot(1, 2, 2)
    slice_indices = np.linspace(0, len(maturities) - 1, min(4, len(maturities)), dtype=int)
    for idx in slice_indices:
        ax2.plot(moneyness, iv_grid[idx], marker="o", markersize=3, label=f"T={maturities[idx]:.2f}y")
    ax2.set_xlabel("Moneyness (K / S)")
    ax2.set_ylabel("Implied Volatility")
    ax2.set_title("Volatility Smile Slices")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    return out_file
