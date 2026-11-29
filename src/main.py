import numpy as np
import pandas as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
import matplotlib.pyplot as plt

from mnk import MNK

def main() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([2.0, 4.0, 5.0, 4.0, 5.0])

    mnk = MNK(x, y)
    print(mnk.mnk())
    print(mnk.predict(2.5))
    mnk.plot_line()
    plt.show()


if __name__ == "__main__":
    main()