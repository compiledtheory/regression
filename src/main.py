import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf

from mnk import MNK
from noise_simulation import NoiseSimulation


def run_noise_simulation() -> None:
    sim = NoiseSimulation(a=2.0, b=3.0)

    # 1. Normal vs. centered exponential vs. true (a=2, b=3)
    print("=== 1. Parameter comparison (normal vs exponential) ===")
    for name in ("normal", "exponential"):
        coefs = sim.models[name].mnk()
        print(
            f"{name:12s} -> b_hat = {coefs['b']:.6f} (db = {coefs['b'] - sim.b:+.6f}), "
            f"a_hat = {coefs['a']:.6f} (da = {coefs['a'] - sim.a:+.6f})"
        )

    # 2. Centered vs. uncentered exponential
    print("\n=== 2. Centered vs. uncentered exponential distribution ===")
    for k, v in sim.diff_exponential_uncentered().items():
        print(f"{k:18s} -> {v}")

    # 3. Linear fit on sin^2(x)
    print("\n=== 3. Linear fit to sin^2(x) ===")
    print("sin^2 fit:", sim.sin_fit())
    sim.sin.plot_line()
    sim.sin.plot_residuals()

    # 4. Mean of residuals for all models
    print("\n=== 4. Mean residuals for all models ===")
    for name, mean_res in sim.residual_means().items():
        print(f"{name:14s} -> mean(residuals) = {mean_res:.3e}")

    # 5a. Single draw with noise std = 3
    print("\n=== 5a. Noise standard deviation = 3 (single draw) ===")
    for metric, val in sim.compare_sigma3().items():
        print(f"{metric:14s} -> {val:.6f}")

    # 5b. Monte Carlo (200 iterations)
    print("\n=== 5b. Monte Carlo (200 repetitions) ===")
    runs = sim.monte_carlo_runs(n_runs=200)
    print(sim.monte_carlo(n_runs=200))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.hist(runs["a_sigma3"], bins=20, alpha=0.6, color="darkorange", label="σ = 3")
    ax1.hist(runs["a_sigma1"], bins=20, alpha=0.8, color="steelblue", label="σ = 1")
    ax1.axvline(sim.a, color="firebrick", linestyle="--", linewidth=1.5, label=f"a = {sim.a}")
    ax1.set_xlabel("â")
    ax1.set_ylabel("Number of trials")
    ax1.set_title("Distribution of estimator â (200 trials)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.hist(runs["b_sigma3"], bins=20, alpha=0.6, color="darkorange", label="σ = 3")
    ax2.hist(runs["b_sigma1"], bins=20, alpha=0.8, color="steelblue", label="σ = 1")
    ax2.axvline(sim.b, color="firebrick", linestyle="--", linewidth=1.5, label=f"b = {sim.b}")
    ax2.set_xlabel("b̂")
    ax2.set_ylabel("Number of trials")
    ax2.set_title("Distribution of estimator b̂ (200 trials)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    fig.tight_layout()


def run_cars_analysis() -> None:
    d = sm.datasets.get_rdataset("cars", "datasets").data

    print("\n=== 0. Cars data preview ===")
    print(d.head())
    print(f"Speed range: {d['speed'].min()} to {d['speed'].max()} mph")

    model_sm = smf.ols("dist ~ speed", data=d).fit()
    model_mnk = MNK(d["speed"].to_numpy(), d["dist"].to_numpy())
    coefs = model_mnk.mnk()

    print("\n=== 1. Coefficient comparison (statsmodels vs MNK) ===")
    print(
        f"statsmodels -> Intercept = {model_sm.params['Intercept']:.6f}, "
        f"speed = {model_sm.params['speed']:.6f}"
    )
    print(f"MNK         -> b         = {coefs['b']:.6f}, a     = {coefs['a']:.6f}")

    print("\n=== 2. Fit and error measures ===")
    print(f"r    = {model_mnk.r():.6f}")
    print(f"R^2  = {model_mnk.r2():.6f}")
    print(f"RMSE = {model_mnk.rmse():.6f} ft")
    print(f"MAE  = {model_mnk.mae():.6f} ft")
    print(f"RSE  = {model_mnk.rse():.6f} ft")

    print("\n=== 3. Slope test, 95% CI, and distance increase for 5 mph ===")
    test = model_mnk.slope_test(alpha=0.05)
    print(f"a_hat   = {test['a_hat']:.6f} ft/mph (SE = {test['se_a']:.6f})")
    print(f"t_stat  = {test['t_stat']:.4f}, p-value = {test['p_value']:.4e}")
    print(f"95% CI  = [{test['ci_low']:.4f}, {test['ci_high']:.4f}] ft/mph")
    print(
        f"Increase of 5 mph -> distance change = {5.0 * coefs['a']:.4f} ft "
        f"(95% CI: [{5.0 * test['ci_low']:.4f}, {5.0 * test['ci_high']:.4f}] ft)"
    )

    print("\n=== 4. Confidence and prediction intervals for 10, 20, 40 mph ===")
    intervals = model_mnk.prediction_intervals([10.0, 20.0, 40.0], alpha=0.05)
    print(intervals.to_string(index=False))

    print("\n=== 5. Influential observations (Cook's distance > 4/n) ===")
    cooks = model_mnk.cooks_distance()
    df_diag = d.assign(
        y_hat=model_mnk.predict(d["speed"].to_numpy()),
        resid=model_mnk.residuals(),
        cooks_d=cooks,
    )
    thresh = 4.0 / len(d)
    influential = df_diag[df_diag["cooks_d"] > thresh].sort_values(
        "cooks_d", ascending=False
    )
    print(f"Threshold 4/n = {thresh:.4f}")
    print(influential)

    model_mnk.plot_line()
    model_mnk.plot_diagnostics_4()


def main() -> None:
    run_noise_simulation()
    run_cars_analysis()
    plt.show()


if __name__ == "__main__":
    main()