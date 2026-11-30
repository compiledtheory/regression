import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import pandas as pd

class MNK:
    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)

        if x_arr.ndim != 1 or y_arr.ndim != 1:
            raise ValueError("x and y must be 1D arrays.")
        if len(x_arr) != len(y_arr):
            raise ValueError("Vectors must be of the same length.")
        if len(x_arr) == 0:
            raise ValueError("Vectors must not be empty.")
        if np.isnan(x_arr).any() or np.isnan(y_arr).any():
            raise ValueError("Vectors must not contain NaN values.")
        
        self.x = x_arr
        self.y = y_arr

    @classmethod
    def from_file(
        cls,
        path: str,
        x_col: str,
        y_col: str,
    ) -> "MNK":
        df = pd.read_csv(path)
        if x_col not in df.columns or y_col not in df.columns:
            raise KeyError(
                f"Columns {x_col!r} and/or {y_col!r} not found in {path!r}. "
                f"Available: {list(df.columns)}"
            )
        return cls(df[x_col].to_numpy(), df[y_col].to_numpy())

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, x_col: str, y_col: str) -> "MNK":
        if x_col not in df.columns or y_col not in df.columns:
            raise KeyError(
                f"Columns {x_col!r} and/or {y_col!r} not found. "
                f"Available: {list(df.columns)}"
            )
        return cls(df[x_col].to_numpy(), df[y_col].to_numpy())

    @property
    def avg_x(self) -> float:
        return float(np.mean(self.x))

    @property
    def avg_y(self) -> float:
        return float(np.mean(self.y))

    @property
    def dx(self) -> np.ndarray:
        return self.x - self.avg_x

    @property
    def dy(self) -> np.ndarray:
        return self.y - self.avg_y

    @property
    def sxx(self) -> float:
        return float(np.sum(self.dx**2))

    @property
    def sxy(self) -> float:
        return float(np.sum(self.dx * self.dy))

    @property
    def syy(self) -> float:
        return float(np.sum(self.dy**2))

    def mnk(self) -> dict:
        if (sxx := self.sxx) == 0.0:
            raise ValueError("Cannot compute slope when S_xx == 0 (x is constant).")
    
        a_hat = float(self.sxy / sxx)
        b_hat = float(self.avg_y - a_hat * self.avg_x)
        return {"b": b_hat, "a": a_hat}

    def predict(self, x: float | np.ndarray) -> float | np.ndarray:
        coefs = self.mnk()
        x_arr = np.asarray(x, dtype=float)
        preds =  coefs["b"] + coefs["a"] * x_arr
        return float(preds) if np.ndim(x) == 0 else preds

    def plot_line(self) -> tuple[plt.Figure, plt.Axes]:
        coefs = self.mnk()
        x_line = np.linspace(np.min(self.x), np.max(self.x), 100)
        y_pred = self.predict(x_line)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.scatter(self.x, self.y, color="steelblue", label="Observations (x, y)")
        ax.plot(
            x_line,
            y_pred,
            color="firebrick",
            linewidth=2,
            label=f"ŷ = {coefs['b']:.4f} + {coefs['a']:.4f}x",
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("MNK line")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()

        return fig, ax

    def residuals(self) -> np.ndarray:
        return self.y - self.predict(self.x)

    def plot_residuals(self) -> tuple[plt.Figure, plt.Axes]:
            res = self.residuals()
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.scatter(self.x, res, color="darkorange", label="Residuals (y - ŷ)")
            ax.axhline(0.0, color="firebrick", linestyle="--", linewidth=1.5)
            ax.set_xlabel("x")
            ax.set_ylabel("Residuals (y - ŷ)")
            ax.set_title("MNK residual plot")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend()
            fig.tight_layout()

            return fig, ax

    def rss(self) -> float:
        return float(np.sum(self.residuals() ** 2))

    def rmse(self) -> float:
        return float(np.sqrt(np.mean(self.residuals() ** 2)))

    def r2(self) -> float:
        return 1.0 - self.rss() / self.syy

    def r(self) -> float:
        return float(self.sxy / np.sqrt(self.sxx * self.syy))

    def mae(self) -> float:
        return float(np.mean(np.abs(self.residuals())))

    def rse(self) -> float:
        return float(np.sqrt(self.rss() / (len(self.x) - 2)))

    def std_errors(self) -> dict[str, float]:
        n = len(self.x)
        s_err = np.sqrt(self.rss() / (n - 2))
        se_a = float(s_err / np.sqrt(self.sxx))
        se_b = float(s_err * np.sqrt(1.0 / n + (self.avg_x ** 2) / self.sxx))
        return {"se_b": se_b, "se_a": se_a}

    def slope_test(self, alpha: float = 0.05) -> dict[str, float]:
        coefs = self.mnk()
        se = self.std_errors()
        df = len(self.x) - 2
        t_stat = coefs["a"] / se["se_a"]
        p_val = float(2.0 * stats.t.sf(np.abs(t_stat), df=df))
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
        ci_low = coefs["a"] - t_crit * se["se_a"]
        ci_high = coefs["a"] + t_crit * se["se_a"]
        return {
            "a_hat": coefs["a"],
            "se_a": se["se_a"],
            "t_stat": float(t_stat),
            "p_value": p_val,
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
        }

    def prediction_intervals(
        self, x_new: list[float] | np.ndarray, alpha: float = 0.05
    ) -> pd.DataFrame:
        x_arr = np.asarray(x_new, dtype=float)
        n = len(self.x)
        df = n - 2
        s_err = self.rse()
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
        y_hat = np.asarray(self.predict(x_arr), dtype=float)

        leverage_term = 1.0 / n + ((x_arr - self.avg_x) ** 2) / self.sxx
        se_mean = s_err * np.sqrt(leverage_term)
        se_pred = s_err * np.sqrt(1.0 + leverage_term)

        x_min, x_max = float(np.min(self.x)), float(np.max(self.x))
        is_extrap = (x_arr < x_min) | (x_arr > x_max)

        return pd.DataFrame({
            "x": x_arr,
            "y_hat": y_hat,
            "ci_mean_low": y_hat - t_crit * se_mean,
            "ci_mean_high": y_hat + t_crit * se_mean,
            "pi_obs_low": y_hat - t_crit * se_pred,
            "pi_obs_high": y_hat + t_crit * se_pred,
            "extrapolation": is_extrap,
        })

    def cooks_distance(self) -> np.ndarray:
        n = len(self.x)
        res = self.residuals()
        h = 1.0 / n + (self.dx**2) / self.sxx
        mse = self.rss() / (n - 2)
        return (res**2 / (2.0 * mse)) * (h / ((1.0 - h) ** 2))

    def plot_diagnostics_4(self) -> tuple[plt.Figure, np.ndarray]:
        y_hat = np.asarray(self.predict(self.x), dtype=float)
        res = self.residuals()
        s_err = self.rse()
        h = 1.0 / len(self.x) + (self.dx**2) / self.sxx
        std_res = res / (s_err * np.sqrt(1.0 - h))
        cooks = self.cooks_distance()

        fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))

        axes[0, 0].scatter(y_hat, res, color="#1e3a5f", s=28)
        axes[0, 0].axhline(0.0, color="#b45309", linestyle="--", linewidth=1.5)
        axes[0, 0].set_title("1. Residuals vs Fitted Values")
        axes[0, 0].set_xlabel("Fitted Values ŷ")
        axes[0, 0].set_ylabel("Residuals e")
        axes[0, 0].grid(True, linestyle="--", alpha=0.4)

        # 2. Q-Q plot of standardized residuals
        (osm, osr), (slope, intercept, _) = stats.probplot(std_res, dist="norm")
        axes[0, 1].scatter(osm, osr, color="#1e3a5f", s=28)
        axes[0, 1].plot(osm, slope * osm + intercept, color="#b45309", linewidth=1.5)
        axes[0, 1].set_title("2. Q-Q Plot (Normality of Residuals)")
        axes[0, 1].set_xlabel("Theoretical Quantiles N(0, 1)")
        axes[0, 1].set_ylabel("Standardized Residuals")
        axes[0, 1].grid(True, linestyle="--", alpha=0.4)

        # 3. Scale-Location (Square Root of |Standardized Residuals| vs Fitted Values)
        sqrt_abs_std_res = np.sqrt(np.abs(std_res))
        axes[1, 0].scatter(y_hat, sqrt_abs_std_res, color="#1e3a5f", s=28)
        axes[1, 0].set_title("3. Scale-Location (Homoscedasticity)")
        axes[1, 0].set_xlabel("Fitted Values ŷ")
        axes[1, 0].set_ylabel("√|Standardized Residuals|")
        axes[1, 0].grid(True, linestyle="--", alpha=0.4)

        # 4. Cook's Distance
        idx = np.arange(len(self.x))
        thresh = 4.0 / len(self.x)
        axes[1, 1].stem(idx, cooks, linefmt="#1e3a5f", markerfmt="o", basefmt=" ")
        axes[1, 1].axhline(
            thresh, color="#b45309", linestyle="--", linewidth=1.5, label=f"Threshold 4/n = {thresh:.2f}"
        )
        axes[1, 1].set_title("4. Cook's Distance (Influential Observations)")
        axes[1, 1].set_xlabel("Observation Index")
        axes[1, 1].set_ylabel("Cook's Distance D_i")
        axes[1, 1].legend()
        axes[1, 1].grid(True, linestyle="--", alpha=0.4)

        fig.tight_layout()
        return fig, axes

    def evaluate(
        self, x_test: np.ndarray, y_test: np.ndarray
    ) -> dict[str, float]:
        x_arr = np.asarray(x_test, dtype=float)
        y_arr = np.asarray(y_test, dtype=float)
        y_pred = np.asarray(self.predict(x_arr), dtype=float)
        err = y_arr - y_pred

        rmse = float(np.sqrt(np.mean(err**2)))
        mae = float(np.mean(np.abs(err)))
        tss_test = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        r2_test = 1.0 - float(np.sum(err**2)) / tss_test

        baseline_err = y_arr - self.avg_y
        baseline_rmse = float(np.sqrt(np.mean(baseline_err**2)))

        return {
            "rmse": rmse,
            "mae": mae,
            "r2": r2_test,
            "baseline_rmse": baseline_rmse,
        }
