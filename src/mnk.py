import numpy as np
import matplotlib.pyplot as plt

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
        ax.scatter(self.x, self.y, color="steelblue", label="Obserwacje (x, y)")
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