import numpy as np
import pandas as pd

from src.mnk import MNK


class NoiseSimulation:
    def __init__(self, a: float = 2.0, b: float = 3.0) -> None:
        self.a = a
        self.b = b

        rng = np.random.default_rng(11)
        x = np.linspace(-2, 2, 120)

        self.e_n = rng.normal(loc=0.0, scale=1.0, size=len(x))
        self.u = rng.exponential(scale=1.0, size=len(x))
        self.e_w = self.u - 1.0

        self.sym = pd.DataFrame({
            "x": x,
            "normal": a * x + b + self.e_n,
            "normal_sigma3": a * x + b + 3.0 * self.e_n,
            "exponential": a * x + b + self.e_w,
            "uncentered": a * x + b + self.u,
        })

        self.models: dict[str, MNK] = {
            col: MNK(self.x, self.get(col))
            for col in self.sym.columns
            if col != "x"
        }
        self.sin = MNK(self.xsin, self.ysin)

    @property
    def xsin(self) -> np.ndarray:
        return np.linspace(-np.pi, np.pi, 121)

    @property
    def ysin(self) -> np.ndarray:
        return np.sin(self.xsin) ** 2

    @property
    def x(self) -> np.ndarray:
        return self.sym["x"].to_numpy()

    def get(self, column: str) -> np.ndarray:
        if column not in self.sym:
            raise KeyError(f"Unknown column: {column}")
        return self.sym[column].to_numpy()

    def normal(self) -> dict[str, float]:
        return self.models["normal"].mnk()

    def exponential(self) -> dict[str, float]:
        return self.models["exponential"].mnk()

    def uncentered(self) -> dict[str, float]:
        return self.models["uncentered"].mnk()

    def compare(self) -> dict[str, dict[str, float]]:
        return {col: model.mnk() for col, model in self.models.items()}

    def diff_exponential_uncentered(self) -> dict[str, float]:
        exp_coefs = self.exponential()
        unc_coefs = self.uncentered()

        resid_exp = self.models["exponential"].residuals()
        resid_unc = self.models["uncentered"].residuals()

        return {
            "db_exp_minus_unc": exp_coefs["b"] - unc_coefs["b"],
            "da_exp_minus_unc": exp_coefs["a"] - unc_coefs["a"],
            "max_resid_diff": float(np.max(np.abs(resid_exp - resid_unc))),
        }

    def sin_fit(self) -> dict[str, float]:
        return self.sin.mnk()

    def residual_means(self) -> dict[str, float]:
        all_models = {**self.models, "sin": self.sin}
        return {
            name: float(np.mean(model.residuals()))
            for name, model in all_models.items()
        }

    def compare_sigma3(self) -> dict[str, float]:
        m1 = self.models["normal"]
        m3 = self.models["normal_sigma3"]
        c1, c3 = m1.mnk(), m3.mnk()
        se1, se3 = m1.std_errors(), m3.std_errors()

        return {
            "da_ratio": (c3["a"] - self.a) / (c1["a"] - self.a),
            "db_ratio": (c3["b"] - self.b) / (c1["b"] - self.b),
            "rmse_sigma1": m1.rmse(),
            "rmse_sigma3": m3.rmse(),
            "rmse_ratio": m3.rmse() / m1.rmse(),
            "rss_ratio": m3.rss() / m1.rss(),
            "r2_sigma1": m1.r2(),
            "r2_sigma3": m3.r2(),
            "se_a_ratio": se3["se_a"] / se1["se_a"],
            "se_b_ratio": se3["se_b"] / se1["se_b"],
        }
    
    def monte_carlo_runs(self, n_runs: int = 200, seed: int = 11) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        x = self.x
        records: list[dict[str, float]] = []

        for _ in range(n_runs):
            eps = rng.normal(loc=0.0, scale=1.0, size=len(x))
            c1 = MNK(x, self.a * x + self.b + eps).mnk()
            c3 = MNK(x, self.a * x + self.b + 3.0 * eps).mnk()
            records.append({
                "a_sigma1": c1["a"],
                "b_sigma1": c1["b"],
                "a_sigma3": c3["a"],
                "b_sigma3": c3["b"],
            })

        return pd.DataFrame(records)

    def monte_carlo(self, n_runs: int = 200, seed: int = 11) -> pd.DataFrame:
        df = self.monte_carlo_runs(n_runs=n_runs, seed=seed)
        return pd.DataFrame({
            "mean": df.mean(),
            "std": df.std(ddof=1),
            "min": df.min(),
            "max": df.max(),
        })