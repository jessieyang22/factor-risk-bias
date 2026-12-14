"""Small cross-sectional equity factor risk model built from free data.

Steps
1. Exposures (as of day t-1): GICS sector dummies (11) + 5 z-scored price/volume styles
   (beta, momentum 12-1, reversal 1m, volatility 3m, size proxy = log 63d dollar volume)
   + optional thematic factor (0/1 basket membership).
2. Daily WLS cross-sectional regression r_t = X_{t-1} f_t + e_t (weights sqrt dollar volume).
3. Risk forecast at close t for day t+1: V = X F X' + D, with F and D exponentially weighted
   (half-lives are the knobs we test), optional volatility regime adjustment (VRA).
"""
import numpy as np, pandas as pd

STYLES = ["beta", "momentum", "reversal", "volatility", "size_proxy"]

def zscore(df):
    m, s = df.mean(axis=1), df.std(axis=1)
    z = df.sub(m, axis=0).div(s, axis=0)
    return z.clip(-3, 3)

def load(data_dir="data"):
    close = pd.read_parquet(f"{data_dir}/close.parquet")
    vol = pd.read_parquet(f"{data_dir}/volume.parquet")
    cons = pd.read_csv(f"{data_dir}/sp500_constituents.csv")
    cons["Symbol"] = cons["Symbol"].str.replace(".", "-", regex=False)
    return close, vol, cons

def build_exposures(close, vol, cons, theme=None):
    spy = close["SPY"].pct_change()
    syms = [s for s in cons["Symbol"] if s in close.columns]
    px = close[syms]
    ret = px.pct_change(fill_method=None).clip(-0.5, 0.5)
    dv = (px * vol[syms]).rolling(63, min_periods=40).mean()
    dv = dv.where(dv > 0)  # zero-volume stretches would give log(0)
    # beta: 252d rolling cov/var vs SPY
    cov = ret.rolling(252, min_periods=180).cov(spy)
    beta = cov.div(spy.rolling(252, min_periods=180).var(), axis=0)
    styles = {
        "beta": beta,
        "momentum": px.shift(21) / px.shift(252) - 1,
        "reversal": px / px.shift(21) - 1,
        "volatility": ret.rolling(63, min_periods=40).std(),
        "size_proxy": np.log(dv),
    }
    styles = {k: zscore(v) for k, v in styles.items()}
    sector = cons.set_index("Symbol").loc[syms, "GICS Sector"]
    return ret, styles, sector, np.sqrt(dv)

def factor_returns(ret, styles, sector, wts, theme=None):
    """Run daily regressions. Returns factor returns (T x K), residuals (T x N), exposures cube (T x N x K)."""
    secs = sorted(sector.unique())
    sec_mat = np.stack([(sector.values == s).astype(float) for s in secs], axis=1)  # N x S
    names = secs + STYLES + (["theme"] if theme is not None else [])
    dates = ret.index
    N, K = ret.shape[1], len(names)
    X_all = np.full((len(dates), N, K), np.nan)
    sty = np.stack([styles[k].values for k in STYLES], axis=2)  # T x N x 5
    X_all[:, :, :len(secs)] = sec_mat[None, :, :]
    X_all[:, :, len(secs):len(secs) + 5] = sty
    if theme is not None:
        X_all[:, :, -1] = np.isin(ret.columns, list(theme)).astype(float)[None, :]
    R = ret.values
    W = wts.values
    f = np.full((len(dates), K), np.nan)
    e = np.full_like(R, np.nan)
    for t in range(1, len(dates)):
        X = X_all[t - 1]
        y = R[t]
        w = W[t - 1]
        ok = np.isfinite(y) & np.isfinite(X).all(1) & np.isfinite(w)
        if ok.sum() < 200:
            continue
        sw = np.sqrt(w[ok])
        coef, *_ = np.linalg.lstsq(X[ok] * sw[:, None], y[ok] * sw, rcond=None)
        f[t] = coef
        e[t, ok] = y[ok] - X[ok] @ coef
    return pd.DataFrame(f, index=dates, columns=names), pd.DataFrame(e, index=dates, columns=ret.columns), X_all

def ewma_forecasts(f, e, hl_f, hl_s, vra_hl=None):
    """Yield (t, F_t, d_t) where F_t and d_t forecast day t+1 using data up to t."""
    a_f, a_s = 0.5 ** (1 / hl_f), 0.5 ** (1 / hl_s)
    K, N = f.shape[1], e.shape[1]
    F = None; d = np.full(N, np.nan)
    lam2 = 1.0
    a_v = 0.5 ** (1 / vra_hl) if vra_hl else None
    for t in range(len(f)):
        ft, et = f[t], e[t]
        if np.isfinite(ft).all():
            if F is not None and a_v is not None:
                sd = np.sqrt(np.diag(F)) * np.sqrt(lam2)
                b2 = np.mean((ft / sd) ** 2)  # cross-sectional bias of factor returns
                lam2 = a_v * lam2 + (1 - a_v) * b2
            outer = np.outer(ft, ft)
            F = outer if F is None else a_f * F + (1 - a_f) * outer
        ok = np.isfinite(et)
        new = ok & ~np.isfinite(d)
        d[new] = et[new] ** 2
        upd = ok & ~new
        d[upd] = a_s * d[upd] + (1 - a_s) * et[upd] ** 2
        yield t, (None if F is None else F * (lam2 if a_v else 1.0)), d
