# factor-risk-bias

Which knobs in a custom equity factor risk model actually change the risk forecast? This repo fits a small cross-sectional factor risk model on free data (S&P 500, 2012 to 2026), then backtests 24 model configurations with bias statistics on 80+ test portfolios.

## Why this exists

[Bayesline](https://www.ycombinator.com/companies/bayesline) (YC S24, New York) builds a GPU-powered analytics suite that lets institutional investors fit custom equity factor risk models, build thematic factors, and decompose risk through time in seconds instead of weeks ([YC launch post](https://www.ycombinator.com/launches/LXz-bayesline-blazingly-fast-analytics-for-investment-managers)). Their launch post names custom universes, custom factors, exposure overrides, and ad hoc thematic factors (COVID is their example).

If fitting a model takes seconds, the interesting question becomes which choices are worth testing. I wanted to see that on a model I could build end to end myself. This repo is an independent exercise on public data. It does not use or test Bayesline's product.

## What I built

- `src/fetch.py` pulls the current S&P 500 list with GICS sectors (Wikipedia) and daily adjusted prices and volume (Yahoo Finance via `yfinance`), 2012-01-03 to 2026-12-11.
- `src/model.py` builds exposures as of day t-1: 11 GICS sector dummies plus 5 z-scored styles (252-day beta vs SPY, 12-1 month momentum, 1-month reversal, 63-day volatility, and log 63-day average dollar volume as a size proxy). It runs a daily weighted cross-sectional regression (weights are the square root of dollar volume) to get factor and specific returns. Risk forecasts are V = X F X' + D with exponentially weighted F and D, plus an optional volatility regime adjustment (VRA, the USE4-style scale-up when recent factor returns run hot vs forecast).
- `src/evaluate.py` backtests every configuration out of sample from 2015-01-01 (3,004 trading days). Each day it forecasts tomorrow's volatility for each test portfolio, then scores z = realized return / forecast sd.
  - Bias statistic = sd(z). 1.0 is perfect, above 1 means risk was underpredicted.
  - MRAD = mean absolute deviation of the rolling 252-day bias statistic from 1. It punishes a model that is right on average but wrong in every regime.
  - The same test at a 21-day horizon (143 non-overlapping blocks).
- Test portfolios are the equal-weighted universe, 60 random 30-stock portfolios, 11 sector portfolios, 4 daily-rebalanced style long-shorts (top minus bottom quintile), and a hand-picked AI-infrastructure basket (15 S&P 500 names, long-only and vs the equal-weighted market).
- Grid tested: factor half-life {21, 42, 84, 168, 336} days x specific half-life {21, 42, 84, 168} days, VRA on and off, and with or without a one-column AI theme factor.

## Results

Full table in `results/bias_grid.csv`. Factor return vols in `results/factor_vols.csv`. Numbers below are averages across portfolios in each group, specific half-life 42 days unless stated, daily horizon unless stated.

**1. The factor half-life is the knob that matters. The specific half-life barely matters.**

| Factor half-life (days) | Random 30-stock MRAD | Sector MRAD | Style L/S MRAD | Random 30, COVID window bias (2020-02-20 to 04-30) | Random 30, calm 2017 bias |
|---|---|---|---|---|---|
| 21 | 0.074 | 0.064 | 0.084 | 1.85 | 0.95 |
| 42 | 0.121 | 0.104 | 0.101 | 2.27 | 0.88 |
| 84 | 0.180 | 0.152 | 0.129 | 2.73 | 0.76 |
| 168 | 0.224 | 0.194 | 0.160 | 3.23 | 0.66 |
| 336 | 0.262 | 0.230 | 0.193 | 3.78 | 0.64 |

All five settings get the full-period bias statistic close to 1 (1.01 to 1.06 for random portfolios). The difference is in the regimes. A slow model underpredicts in crashes and overpredicts in calm years, and those errors average out over 12 years. MRAD shows it. Going from an 84-day to a 21-day half-life cuts random-portfolio MRAD from 0.180 to 0.074.

Changing the specific-risk half-life from 21 to 168 days moves random-portfolio MRAD by at most 0.005 at any factor half-life. That fits a 30-stock portfolio's risk being mostly factor risk.

**2. VRA recovers most of the gap without shortening the half-life.** At an 84-day factor half-life, VRA (21-day half-life) brings random-portfolio MRAD from 0.180 to 0.106 and COVID-window bias from 2.73 to 1.84. That is close to the 21-day model's numbers. The cost is a full-period bias of 0.96, a mild overprediction.

**3. A one-column theme factor fixes a theme portfolio that the standard model misses.** The AI-infrastructure basket vs the equal-weighted market had a bias statistic of 1.22 under the 84-day base model, so realized risk ran about 22% above forecast over 2015 to 2026. At the 21-day horizon it was 1.21. The 95% band for a perfect model is about 1 plus or minus 0.03 daily (3,004 days) and plus or minus 0.12 at 21 days (143 blocks), so both readings fall outside it. Adding the basket as a single 0/1 theme factor gives 0.94 daily, 0.92 at 21 days, and cuts daily MRAD from 0.202 to 0.109. Adding the theme factor leaves the other portfolio groups' MRAD unchanged to within 0.001. This is the case Bayesline's launch post describes (ad hoc thematic factors), measured on public data.

**4. Horizon.** At 21 days the ranking of half-lives holds (random-portfolio 21-day MRAD 0.215 at 21 days vs 0.290 at 84 days). 21-day MRAD uses 12-block rolling windows, so treat those differences as noisy.

## How to run

```
pip install -r requirements.txt
./run.sh    # fetch (~1 min), evaluate (~2 min on a laptop), tests
```

`tests/` checks on synthetic data that the regression recovers known factor returns and that a stationary process gives a bias statistic near 1.

## Limits

- Survivorship bias. The universe is today's S&P 500 run back in time, so names that left the index are missing.
- Price-only styles. No fundamentals (value, earnings yield, leverage), and dollar volume stands in for market cap. A production model would have 50+ factors. Specific risk would matter more for concentrated portfolios than it does here.
- The AI basket was picked with hindsight (2026 membership). Result 3 shows the mechanics of a theme factor. It is not a forecast that this basket will stay mispriced by a standard model.
- Single F half-life for both vols and correlations. No Newey-West or eigenfactor adjustments.
- Daily and 21-day horizons only.

## Data and license

- S&P 500 constituents and GICS sectors from [Wikipedia](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies) (CC BY-SA 4.0), saved in `data/sp500_constituents.csv`.
- Prices from Yahoo Finance via `yfinance`. These are not committed. `src/fetch.py` downloads them.
- Code is MIT licensed.
