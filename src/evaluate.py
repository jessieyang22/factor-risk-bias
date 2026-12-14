"""Bias-statistic backtest across risk-model knobs. Writes results/*.csv and results/summary.md."""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from model import load, build_exposures, factor_returns, ewma_forecasts

EVAL_START = "2015-01-01"
# Theme basket: AI-infrastructure names, chosen by hand (hindsight, see README limits)
AI_THEME = ["NVDA", "AVGO", "AMD", "MU", "ANET", "VRT", "SMCI", "MRVL", "DELL", "CEG", "VST", "ORCL", "LRCX", "AMAT", "KLAC"]

def portfolios(ret, sector, rng):
    """Fixed-membership test portfolios (weights renormalised daily over valid names)."""
    cols = list(ret.columns)
    P = {}
    P["equal_weight_all"] = np.ones(len(cols))
    for i in range(60):
        w = np.zeros(len(cols)); w[rng.choice(len(cols), 30, replace=False)] = 1
        P[f"random30_{i:02d}"] = w
    for s in sorted(sector.unique()):
        P[f"sector_{s}"] = (sector.values == s).astype(float)
    th = np.isin(cols, AI_THEME).astype(float)
    P["ai_theme_long"] = th
    P["ai_theme_vs_market"] = th / th.sum() - np.ones(len(cols)) / len(cols)
    return P

def dynamic_portfolios(styles, cols):
    """Style long-short (top minus bottom quintile, rebalanced daily on lagged exposures)."""
    out = {}
    for k in ["momentum", "volatility", "beta", "size_proxy"]:
        z = styles[k]
        q_hi = z.ge(z.quantile(0.8, axis=1), axis=0).astype(float)
        q_lo = z.le(z.quantile(0.2, axis=1), axis=0).astype(float)
        out[f"style_{k}_ls"] = (q_hi.div(q_hi.sum(1), axis=0) - q_lo.div(q_lo.sum(1), axis=0)).values
    return out

def run_config(f, e, X_all, R, P, D, hl_f, hl_s, vra_hl, dates):
    names = list(P) + list(D)
    rows = []; rrows = []; srows = []
    fv, ev = f.values, e.values
    for t, F, d in ewma_forecasts(fv, ev, hl_f, hl_s, vra_hl):
        if F is None or t + 1 >= len(dates) or dates[t + 1] < pd.Timestamp(EVAL_START):
            continue
        X = X_all[t]; y = R[t + 1]
        ok = np.isfinite(X).all(1) & np.isfinite(d) & np.isfinite(y)
        Xo, do, yo = X[ok], d[ok], y[ok]
        rec = {"date": dates[t + 1]}; rr = {"date": dates[t + 1]}; ss = {"date": dates[t + 1]}
        for n in names:
            w = (P[n] if n in P else D[n][t])[ok]
            w = np.nan_to_num(w)
            if n in P and (w >= 0).all():
                if w.sum() == 0: continue
                w = w / w.sum()
            xw = Xo.T @ w
            var = xw @ F @ xw + (w * w) @ do
            rec[n] = (w @ yo) / np.sqrt(var)
            rr[n] = w @ yo; ss[n] = np.sqrt(var)
        rows.append(rec); rrows.append(rr); srows.append(ss)
    mk = lambda r: pd.DataFrame(r).set_index("date")
    return mk(rows), mk(rrows), mk(srows)

def monthly_bias(r, s, h=21):
    """21-day horizon: forecast sd = daily sd * sqrt(h) at the start of each block, realised = sum of next h daily returns."""
    starts = range(0, len(r) - h, h)
    z = pd.DataFrame([(r.iloc[i:i + h].sum() / (s.iloc[i] * np.sqrt(h))) for i in starts],
                     index=[r.index[i] for i in starts])
    return z

def bias_stats(z):
    full = z.std()
    roll = z.rolling(252, min_periods=200).std()
    mrad = (roll - 1).abs().mean()
    windows = {"covid_2020-02-20_to_2020-04-30": ("2020-02-20", "2020-04-30"),
               "rate_shock_2022": ("2022-01-01", "2022-12-31"),
               "calm_2017": ("2017-01-01", "2017-12-31"),
               "apr_2025_tariff": ("2025-03-25", "2025-05-15")}
    sub = {k: z.loc[a:b].std() for k, (a, b) in windows.items()}
    return full, mrad, sub

def main():
    close, vol, cons = load()
    ret, styles, sector, wts = build_exposures(close, vol, cons)
    rng = np.random.default_rng(7)
    P = portfolios(ret, sector, rng)
    D = dynamic_portfolios(styles, ret.columns)
    R = ret.values
    base = factor_returns(ret, styles, sector, wts)
    theme = factor_returns(ret, styles, sector, wts, theme=AI_THEME)
    configs = []
    for hl_f in [21, 42, 84, 168, 336]:
        for hl_s in [21, 42, 84, 168]:
            configs.append(dict(model="base", hl_f=hl_f, hl_s=hl_s, vra=None))
    for hl_f in [84, 168]:
        configs.append(dict(model="base", hl_f=hl_f, hl_s=42, vra=21))
    configs.append(dict(model="theme", hl_f=84, hl_s=42, vra=None))
    configs.append(dict(model="theme", hl_f=168, hl_s=42, vra=21))
    summary = []
    zs = {}
    for c in configs:
        f, e, X = base if c["model"] == "base" else theme
        z, pr, ps = run_config(f, e, X, R, P, D, c["hl_f"], c["hl_s"], c["vra"], ret.index)
        zm = monthly_bias(pr, ps)
        mb = zm.std(); mm = (zm.rolling(12, min_periods=10).std() - 1).abs().mean()
        key = f'{c["model"]}_f{c["hl_f"]}_s{c["hl_s"]}_vra{c["vra"] or 0}'
        zs[key] = z
        full, mrad, sub = bias_stats(z)
        groups = {
            "random30": [n for n in z if n.startswith("random30")],
            "sectors": [n for n in z if n.startswith("sector_")],
            "styles_ls": [n for n in z if n.startswith("style_")],
            "equal_weight_all": ["equal_weight_all"],
            "ai_theme_vs_market": ["ai_theme_vs_market"],
            "ai_theme_long": ["ai_theme_long"],
        }
        for g, cols in groups.items():
            row = dict(config=key, **c, group=g, n_port=len(cols), n_days=len(z),
                       bias_full=float(full[cols].mean()), mrad=float(mrad[cols].mean()),
                       bias_21d=float(mb[cols].mean()), mrad_21d=float(mm[cols].mean()), n_21d_blocks=len(zm))
            for k, v in sub.items():
                row[f"bias_{k}"] = float(v[cols].mean())
            summary.append(row)
        print(key, "done", flush=True)
    S = pd.DataFrame(summary)
    S.to_csv("results/bias_grid.csv", index=False)
    # factor return vol table for context
    fb = base[0].loc[EVAL_START:]
    (fb.std() * np.sqrt(252)).rename("ann_vol").to_csv("results/factor_vols.csv")

    print(S.round(3).to_string())

if __name__ == "__main__":
    main()
