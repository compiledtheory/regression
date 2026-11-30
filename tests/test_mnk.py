import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import pytest

from src.mnk import MNK


def test_mnk_matches_statsmodels_ols():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([2.0, 4.0, 5.0, 4.0, 5.0])
    df = pd.DataFrame({"x": x, "y": y})

    coefs = MNK(x, y).mnk()
    ols_params = smf.ols("y ~ x", data=df).fit().params

    actual = np.array([coefs["b"], coefs["a"]], dtype=float)
    expected = np.array([ols_params["Intercept"], ols_params["x"]], dtype=float)

    assert np.allclose(actual, expected, rtol=0.0, atol=1e-10)

def test_constant_x_raises_value_error():
    x = np.full(5, 3.0)
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    with pytest.raises(ValueError):
        MNK(x, y).mnk()


def test_different_lengths_raises_value_error():
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([1.0, 2.0])

    with pytest.raises(ValueError):
        MNK(x, y).mnk()


def test_nan_value_raises_value_error():
    x = np.array([1.0, np.nan, 3.0, 4.0, 5.0])
    y = np.array([2.0, 4.0, 5.0, 4.0, 5.0])

    with pytest.raises(ValueError):
        MNK(x, y).mnk()

def test_task1_prediction_and_third_residual():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([2.0, 4.0, 5.0, 4.0, 5.0])
    model = MNK(x, y)

    assert np.isclose(model.predict(2.5), 3.7, atol=1e-10)
    assert np.isclose(model.residuals()[2], 1.0, atol=1e-10)