import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold
import statsmodels.api as sm
import statsmodels.formula.api as smf

from src.mnk import MNK
from src.noise_simulation import NoiseSimulation


def run_task1_verification() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([2.0, 4.0, 5.0, 4.0, 5.0])
    df = pd.DataFrame({"x": x, "y": y})

    model_mnk = MNK(x, y)
    coefs = model_mnk.mnk()
    sm_params = smf.ols("y ~ x", data=df).fit().params

    assert np.allclose(
        [coefs["b"], coefs["a"]],
        [sm_params["Intercept"], sm_params["x"]],
        atol=1e-10,
    )

    print("=== Zadanie 1: Weryfikacja 5 obserwacji ===")
    print(f"b_hat = {coefs['b']:.4f}, a_hat = {coefs['a']:.4f}")
    print(f"Prognoza dla x = 2.5: {model_mnk.predict(2.5):.4f}")
    print(f"Reszta dla 3. obserwacji (x=3): {model_mnk.residuals()[2]:.4f}")

    for label, bad_x, bad_y in [
        ("stałe x", np.array([2.0, 2.0, 2.0]), np.array([1.0, 2.0, 3.0])),
        ("różna długość", np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0])),
        ("wartość NaN", np.array([1.0, np.nan, 3.0]), np.array([1.0, 2.0, 3.0])),
    ]:
        try:
            MNK(bad_x, bad_y).mnk()
        except ValueError as err:
            print(f"OK ({label}) -> ValueError: {err}")

    model_mnk.plot_line()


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


def run_shipping_analysis() -> None:
    path = "przesylki.csv"
    paczki = pd.read_csv(path)

    print("\n=== 1. Eksploracja i kontrola jakości danych (przesylki.csv) ===")
    print(paczki.head())
    print(paczki.info())
    print(paczki.describe())
    print("Braki:\n", paczki.isna().sum())
    print("Duplikaty id:", paczki["id"].duplicated().any())
    print(f"Zakres masa_kg: {paczki['masa_kg'].min()} do {paczki['masa_kg'].max()} kg")

    # 2. Wykres rozrzutu przed dopasowaniem prostej
    fig_scatter, ax_scatter = plt.subplots(figsize=(7, 4.5))
    ax_scatter.scatter(paczki["masa_kg"], paczki["koszt_zl"], color="steelblue")
    ax_scatter.set_xlabel("Masa przesyłki [kg]")
    ax_scatter.set_ylabel("Koszt przesyłki [zł]")
    ax_scatter.set_title("Wykres rozrzutu: koszt przesyłki vs masa")
    ax_scatter.grid(True, linestyle="--", alpha=0.4)
    fig_scatter.tight_layout()

    # 3. Dopasowanie modelu (statsmodels + własny MNK.from_file)
    model_sm = smf.ols("koszt_zl ~ masa_kg", data=paczki).fit()
    model_mnk = MNK.from_file(path, x_col="masa_kg", y_col="koszt_zl")
    coefs = model_mnk.mnk()

    print("\n=== 3. Równanie i porównanie współczynników ===")
    print(
        f"statsmodels -> Intercept = {model_sm.params['Intercept']:.6f}, "
        f"masa_kg = {model_sm.params['masa_kg']:.6f}"
    )
    print(f"MNK         -> b         = {coefs['b']:.6f}, a       = {coefs['a']:.6f}")
    print(f"Równanie    -> koszt_hat = {coefs['b']:.3f} + {coefs['a']:.3f} * masa_kg")

    # 4. Różnica średniego kosztu między 2 kg a 5 kg
    diff_2_5 = model_mnk.predict(5.0) - model_mnk.predict(2.0)
    print("\n=== 4. Różnica średniego kosztu (5 kg vs 2 kg) ===")
    print(f"Δkoszt (5 kg - 2 kg) = {diff_2_5:.3f} zł")

    # 5. Test nachylenia i 95% przedział ufności
    print("\n=== 5. Test nachylenia i 95% CI (α = 0.05) ===")
    test = model_mnk.slope_test(alpha=0.05)
    print(f"a_hat  = {test['a_hat']:.4f} zł/kg (SE = {test['se_a']:.4f})")
    print(f"t_stat = {test['t_stat']:.4f}, p-value = {test['p_value']:.4e}")
    print(f"95% CI = [{test['ci_low']:.4f}, {test['ci_high']:.4f}] zł/kg")

    # 6. Miary dopasowania i błędu
    print("\n=== 6. Miary dopasowania i błędu ===")
    r_val = model_mnk.r()
    r2_val = model_mnk.r2()
    print(f"r    = {r_val:.6f}")
    print(f"r^2  = {r_val**2:.6f}")
    print(f"R^2  = {r2_val:.6f} (różnica |r^2 - R^2| = {abs(r_val**2 - r2_val):.3e})")
    print(f"RMSE = {model_mnk.rmse():.4f} zł")
    print(f"MAE  = {model_mnk.mae():.4f} zł")
    print(f"RSE  = {model_mnk.rse():.4f} zł")

    # 7. Odległość Cooka i diagnostyka
    print("\n=== 7. Odległość Cooka (próg 4/n) ===")
    cooks = model_mnk.cooks_distance()
    thresh = 4.0 / len(paczki)
    df_cooks = paczki.assign(
        y_hat=model_mnk.predict(model_mnk.x),
        resid=model_mnk.residuals(),
        cooks_d=cooks,
    ).sort_values("cooks_d", ascending=False)
    print(f"Próg 4/n = {thresh:.4f}")
    print(df_cooks.head(5).to_string(index=False))

    # 8. Prognoza punktowa oraz 95% CI i PI dla 4 kg oraz 15 kg
    print("\n=== 8. Prognozy i przedziały 95% dla 4 kg oraz 15 kg ===")
    intervals = model_mnk.prediction_intervals([4.0, 15.0], alpha=0.05)
    print(intervals.to_string(index=False))

    model_mnk.plot_line()
    model_mnk.plot_diagnostics_4()


def run_diagnostics_analysis() -> None:
    path = "diagnostyka.csv"
    diag_dane = pd.read_csv(path)
    targets = ["y_A", "y_B", "y_C", "y_D"]

    models_sm = {col: smf.ols(f"{col} ~ x", data=diag_dane).fit() for col in targets}
    models_mnk = {col: MNK.from_file(path, x_col="x", y_col=col) for col in targets}

    rows: list[dict[str, float | str]] = []
    fig, axes = plt.subplots(len(targets), 3, figsize=(13, 3.4 * len(targets)))

    for idx, col in enumerate(targets):
        m = models_mnk[col]
        coefs = m.mnk()
        cooks = m.cooks_distance()
        max_cook_idx = int(np.argmax(cooks))

        rows.append({
            "model": col,
            "slope_a": coefs["a"],
            "intercept_b": coefs["b"],
            "R2": m.r2(),
            "RMSE": m.rmse(),
            "max_cooks_d": float(cooks[max_cook_idx]),
            "max_cook_row": max_cook_idx,
        })

        # Panel 1: Dane i dopasowana prosta
        x_line = np.linspace(float(np.min(m.x)), float(np.max(m.x)), 100)
        axes[idx, 0].scatter(m.x, m.y, color="#1e3a5f", s=24)
        axes[idx, 0].plot(x_line, m.predict(x_line), color="#b45309", linewidth=2)
        axes[idx, 0].set_title(f"{col}: dane i prosta")
        axes[idx, 0].set_xlabel("x")
        axes[idx, 0].set_ylabel(col)
        axes[idx, 0].grid(True, linestyle="--", alpha=0.4)

        # Panel 2: Reszty względem wartości dopasowanych
        y_hat = np.asarray(m.predict(m.x), dtype=float)
        res = m.residuals()
        axes[idx, 1].scatter(y_hat, res, color="#1e3a5f", s=24)
        axes[idx, 1].axhline(0.0, color="#b45309", linestyle="--", linewidth=1.5)
        axes[idx, 1].set_title(f"{col}: reszty vs dopasowanie")
        axes[idx, 1].set_xlabel("ŷ")
        axes[idx, 1].set_ylabel("Reszta")
        axes[idx, 1].grid(True, linestyle="--", alpha=0.4)

        # Panel 3: Wykres Q-Q reszt standaryzowanych
        h = 1.0 / len(m.x) + (m.dx**2) / m.sxx
        std_res = res / (m.rse() * np.sqrt(1.0 - h))
        (osm, osr), (slope, intercept, _) = stats.probplot(std_res, dist="norm")
        axes[idx, 2].scatter(osm, osr, color="#1e3a5f", s=24)
        axes[idx, 2].plot(osm, slope * osm + intercept, color="#b45309", linewidth=1.5)
        axes[idx, 2].set_title(f"{col}: wykres Q-Q")
        axes[idx, 2].set_xlabel("Kwantyle teoretyczne N(0, 1)")
        axes[idx, 2].set_ylabel("Reszty standaryzowane")
        axes[idx, 2].grid(True, linestyle="--", alpha=0.4)

    summary_df = pd.DataFrame(rows)
    print("\n=== Zadanie 5: Porównanie modeli y_A, y_B, y_C, y_D ===")
    print(summary_df.to_string(index=False))

    fig.tight_layout()


def run_shipping_validation() -> None:
    paczki = pd.read_csv("przesylki.csv")
    test_id = [5, 10, 15, 20, 25, 30, 35]

    train_p = paczki[~paczki["id"].isin(test_id)]
    test_p = paczki[paczki["id"].isin(test_id)]

    m_mnk = MNK(train_p["masa_kg"].to_numpy(), train_p["koszt_zl"].to_numpy())
    x_test = test_p["masa_kg"].to_numpy()
    y_test = test_p["koszt_zl"].to_numpy()

    test_metrics = m_mnk.evaluate(x_test, y_test)

    # 5-krotna walidacja krzyżowa
    kf = KFold(n_splits=5, shuffle=True, random_state=110)
    x_all = paczki["masa_kg"].to_numpy()
    y_all = paczki["koszt_zl"].to_numpy()

    cv_records: list[dict[str, float]] = []
    for tr_idx, te_idx in kf.split(x_all):
        fold_model = MNK(x_all[tr_idx], y_all[tr_idx])
        cv_records.append(fold_model.evaluate(x_all[te_idx], y_all[te_idx]))
    cv_df = pd.DataFrame(cv_records)

    # 1. Tabela porównawcza
    summary_table = pd.DataFrame([
        {
            "Wariant": f"Trening (in-sample, n={len(train_p)})",
            "Zakres mas [kg]": f"[{train_p['masa_kg'].min()}, {train_p['masa_kg'].max()}]",
            "RMSE [zł]": m_mnk.rmse(),
            "MAE [zł]": m_mnk.mae(),
            "R^2": m_mnk.r2(),
        },
        {
            "Wariant": f"Test MNK (out-of-sample, n={len(test_p)})",
            "Zakres mas [kg]": f"[{test_p['masa_kg'].min()}, {test_p['masa_kg'].max()}]",
            "RMSE [zł]": test_metrics["rmse"],
            "MAE [zł]": test_metrics["mae"],
            "R^2": test_metrics["r2"],
        },
        {
            "Wariant": f"Test bazowy ȳ_train (n={len(test_p)})",
            "Zakres mas [kg]": f"[{test_p['masa_kg'].min()}, {test_p['masa_kg'].max()}]",
            "RMSE [zł]": test_metrics["baseline_rmse"],
            "MAE [zł]": float(np.mean(np.abs(y_test - m_mnk.avg_y))),
            "R^2": 1.0 - float(np.sum((y_test - m_mnk.avg_y) ** 2))
            / float(np.sum((y_test - np.mean(y_test)) ** 2)),
        },
        {
            "Wariant": "5-fold CV (średnia poza próbą)",
            "Zakres mas [kg]": f"[{paczki['masa_kg'].min()}, {paczki['masa_kg'].max()}]",
            "RMSE [zł]": float(cv_df["rmse"].mean()),
            "MAE [zł]": float(cv_df["mae"].mean()),
            "R^2": float(cv_df["r2"].mean()),
        },
    ])

    print("\n=== Tabela porównawcza: dopasowanie vs ocena poza próbą ===")
    print(summary_table.round(4).to_string(index=False))

    # 2. Wykres treningu i testu
    coefs = m_mnk.mnk()
    x_grid = np.linspace(float(paczki["masa_kg"].min()), float(paczki["masa_kg"].max()), 100)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.scatter(
        train_p["masa_kg"],
        train_p["koszt_zl"],
        color="#1e3a5f",
        s=36,
        label=f"Trening (n = {len(train_p)})",
    )
    ax.scatter(
        test_p["masa_kg"],
        test_p["koszt_zl"],
        color="#d97706",
        marker="D",
        s=52,
        edgecolor="black",
        linewidth=0.6,
        label=f"Test (n = {len(test_p)})",
    )
    ax.plot(
        x_grid,
        m_mnk.predict(x_grid),
        color="firebrick",
        linewidth=2,
        label=f"Regresja MNK: ŷ = {coefs['b']:.2f} + {coefs['a']:.2f}x",
    )
    ax.axhline(
        m_mnk.avg_y,
        color="gray",
        linestyle="--",
        linewidth=1.5,
        label=f"Model bazowy: ȳ_train = {m_mnk.avg_y:.2f} zł",
    )
    ax.set_xlabel("Masa przesyłki [kg]")
    ax.set_ylabel("Koszt przesyłki [zł]")
    ax.set_title("Ocena poza próbą: zbiór treningowy, testowy oraz model bazowy")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()


def main() -> None:
    run_task1_verification()
    run_noise_simulation()
    run_cars_analysis()
    run_shipping_analysis()
    run_diagnostics_analysis()
    run_shipping_validation()
    plt.show()


if __name__ == "__main__":
    main()