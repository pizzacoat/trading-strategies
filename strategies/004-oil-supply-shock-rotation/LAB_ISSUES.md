# lab/ issues found while testing 004

> **Status: all fixed in `lab/` on 2026-12-01**, with regression tests in `tests/test_lab.py`.
> Statistics now use excess-of-cash returns, never-trading variants score Sharpe 0, the in-sample/holdout split no longer overlaps, purge/embargo are set per strategy, and cost-model volatility uses past data only.
> Re-running 004 on the fixed lab gives the same headline results and the same 1/9 verdict. The lab's own PBO is now 0.236 with an IS→OOS slope of −0.74, instead of −∞/NaN.
> The README and results in this folder are kept as originally run. The cost-model look-ahead (#3) turned out to have no effect: market impact also needs 20 days of volume history, so it was already zero on the days affected.

`lab/` was not edited during this test. Each issue below had a workaround inside this strategy folder.

## 1. Idle cash earns T-bills, but Sharpe / t-stat / alpha aren't measured in excess of cash (material)

**Where:** `costs.CostModel.holding_cost` credits `idle_cash * rf_daily` to the strategy. `metrics.sharpe`, `metrics.mean_tstat_hac`, `metrics.summary` and `metrics.alpha_beta` are all called on raw returns, with `rf_daily = 0`. `tearsheet.full_report` never subtracts the risk-free rate.

**Effect:** a strategy that **never trades** gets T-bill returns with almost no volatility, so it looks like a huge "edge". Running an all-zero target through `lab.run` on EWC/EWJ with `rf=True`:

| Period | Sharpe | HAC t-stat | CAGR |
|---|---|---|---|
| 2012–2020 | 12.6 | 13.3 | 0.64% |
| 2021–2026 | 27.5 | 23.6 | 3.35% |

The holdout alpha t-stat against the market is 27.3. An all-cash strategy passes checks 1, 2 and 9 of the checklist. Strategies that are flat most of the time, like this one (in a position on ~5% of days), are inflated the same way.

**Workaround in 004:** data is loaded with `load_market_data(..., rf=False)`. Idle cash earns 0, so strategy returns are excess-of-cash returns, which is what a self-financing long/short spread earns. This was decided before any 004 result was seen.

**Suggested fix:** compute Sharpe, PSR/DSR, t-stats and the alpha regression on `returns - rf_daily` (and benchmark minus rf too), or keep the cash credit out of the series used for statistics.

## 2. Variants that never trade are scored as Sharpe −∞ (PBO and parameter selection)

**Where:** in `validation.pbo`, `sr()` returns `-inf` when a variant's variance over a half-sample is 0. `validation._score` also maps a NaN Sharpe (zero variance) to `-inf`, and walk-forward, purged k-fold, CPCV and `full_report` use it for selection.

**Effect:** for sparse event strategies, "did not trade" ranks *below* "traded and lost money":
- In 004's report the PBO table shows `mean OOS Sharpe of IS winner = -inf` and `IS->OOS Sharpe slope = nan`. Both are unusable.
- PBO ranks are computed on a distorted ordering. Here the lab gives PBO = 0.254. With flat scored as Sharpe 0 (`pbo_flat_as_zero` in `code/strategy.py`, same CSCV otherwise) it's 0.192, with an IS→OOS slope of −0.63 and a mean OOS Sharpe of the IS winner of −0.40. The direction of the error depends on the data.
- Walk-forward / CV folds where the chosen variant didn't trade show `test_sharpe = -inf`, which looks like a loss but is really "flat".

**Workaround in 004:** report both PBO numbers (`results/sanity_checks.csv`). Check 4 passes either way, so the verdict is unaffected.

**Suggested fix:** score zero-variance series as Sharpe 0, not −∞.

## 3. Minor

- **Cost-model look-ahead at the start of the data:** `engine.run` uses `rets.rolling(20).std().shift(1).bfill()`. The first ~20 days use a volatility estimate from the future. This only affects impact costs in the first month. It's immaterial here (no trades before 2015), but it is look-ahead.
- **Holdout boundary:** `res.slice(None, oos_start)` and `res.slice(oos_start, None)` are both inclusive, so if `oos_start` is a trading day it is counted in both in-sample and holdout. Not an issue here because 2021-01-01 is a holiday. Separately, `trials.loc[:oos_start].iloc[:-1]` drops the last pre-holdout day (2020-12-31) from parameter selection.
- **Purge/embargo not configurable from `full_report`:** CPCV and purged k-fold use a fixed 20-day purge/embargo. This strategy holds positions for up to 8 weeks (~40 trading days), so position overlap can extend past the purge window. `full_report` has no way to pass a larger value.
