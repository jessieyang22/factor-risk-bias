import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from model import factor_returns, ewma_forecasts, STYLES

def synth(T=300, N=300, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=T)
    cols = [f"S{i}" for i in range(N)]
    sector = pd.Series(rng.choice(["A", "B", "C"], N), index=cols)
    styles = {k: pd.DataFrame(rng.standard_normal((T, N)), index=dates, columns=cols) for k in STYLES}
    K = 3 + len(STYLES)
    f_true = rng.normal(0, 0.01, (T, K))
    X = np.zeros((T, N, K))
    X[:, :, :3] = np.stack([(sector.values == s) for s in "ABC"], 1)[None]
    X[:, :, 3:] = np.stack([styles[k].values for k in STYLES], 2)
    R = np.zeros((T, N)); R[0] = np.nan
    for t in range(1, T):
        R[t] = X[t - 1] @ f_true[t] + rng.normal(0, 0.02, N)
    ret = pd.DataFrame(R, index=dates, columns=cols)
    wts = pd.DataFrame(1.0, index=dates, columns=cols)
    return ret, styles, sector, wts, f_true

def test_regression_recovers_factor_returns():
    ret, styles, sector, wts, f_true = synth()
    f, e, X = factor_returns(ret, styles, sector, wts)
    err = np.nanmean(np.abs(f.values[1:] - f_true[1:]))
    assert err < 0.002  # noise sd 0.02 / sqrt(~100 names per sector)

def test_ewma_bias_near_one_for_stationary_returns():
    ret, styles, sector, wts, f_true = synth(T=1200, N=250, seed=1)
    f, e, X = factor_returns(ret, styles, sector, wts)
    w = np.ones(ret.shape[1]) / ret.shape[1]
    z = []
    for t, F, d in ewma_forecasts(f.values, e.values, 84, 42):
        if F is None or t < 300 or t + 1 >= len(ret):
            continue
        xw = X[t].T @ w
        z.append((w @ ret.values[t + 1]) / np.sqrt(xw @ F @ xw + (w * w) @ d))
    assert abs(np.std(z) - 1) < 0.1
