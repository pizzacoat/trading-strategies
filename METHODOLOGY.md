# Backtesting Methodology

This document explains how every strategy in this repo is tested, and why. The process follows the research standards used at systematic hedge funds and quant asset managers. Most of it comes from Marcos López de Prado's *Advances in Financial Machine Learning* (2018), David Bailey and López de Prado's work on backtest overfitting, and Campbell Harvey's work on multiple testing in finance.

The core problem it solves: **a backtest is not an experiment, it's a search.** If you try enough variations of an idea on the same history, one will look great purely by chance. Almost every published "this strategy beats the market" result fails live for this reason. The process below is designed to tell real edges apart from lucky curve-fits.

---

## The pipeline at a glance

| Stage | Question it answers | Module |
|---|---|---|
| 0. Hypothesis first | Why *should* this make money? | strategy README |
| 1. Data hygiene | Is the data itself lying? | `lab/data.py` |
| 2. Realistic simulation | What would I actually have earned? | `lab/engine.py`, `lab/costs.py` |
| 3. Holdout | How does it do on data I never touched? | `tearsheet.full_report(oos_start=...)` |
| 4. Walk-forward & purged CV | Does parameter selection work out-of-sample, repeatedly? | `validation.walk_forward`, `purged_kfold`, `cpcv` |
| 5. Overfitting statistics | After everything I tried, is this still significant? | `metrics.deflated_sharpe`, `validation.pbo` |
| 6. Resampling tests | Could random timing have done this? | `validation.stationary_bootstrap`, `permutation_test` |
| 7. Robustness | Does it break if anything changes slightly? | `parameter_sensitivity`, `cost_stress`, `delay_test`, `regime_breakdown` |
| 8. Attribution | Is it real alpha, or just market beta in disguise? | `metrics.alpha_beta` |

`lab.tearsheet.full_report()` runs all of it in one call and writes `report.md` with a 9-point pass/fail checklist.

---

## 0. Hypothesis before data

Every strategy starts with a written economic rationale, *before* any backtest: who is on the other side of the trade, and why are they willing to lose money to me? Examples: forced sellers, investors paying for insurance, slow-moving information, behavioural overreaction.

A strategy with a great backtest and no story is treated as noise until proven otherwise. A strategy with a good story and a decent backtest is far more likely to persist.

## 1. Data hygiene

Bad data creates fake edges. The main traps:

- **Look-ahead bias:** using information that wasn't available at the time, e.g. today's close to trade at today's close, revised economic data, or financials before their filing date.
- **Survivorship bias:** testing only on companies that exist *today* silently removes every bankruptcy, which inflates returns. A universe must be the stocks that were in the index *on each historical date*.
- **Corporate actions:** prices must be adjusted for splits and dividends. This repo uses total-return-adjusted closes.
- **Point-in-time fundamentals:** fundamental data must be stamped with the date it became public, not the fiscal period end. This is exactly why the value-trap filter in [001](strategies/001-dk-score) couldn't be validated: free data lacked enough point-in-time history.

Prices are cached locally (`data/cache/`) so every result is reproducible.

## 2. Realistic simulation

### Execution timing
A strategy outputs **target weights** using data up to the close of day *t*. The engine executes them for day *t+1*, so a signal can never earn the return of the day it was computed on. A unit test (`test_no_lookahead`) feeds the engine a signal that "knows" today's return and checks that it earns nothing.

Positions **drift** with prices between rebalances, just like a real portfolio, and rebalancing back to target costs money.

### Transaction costs
Each trade pays three things:

| Component | Model | Default |
|---|---|---|
| Commission | fixed bps of notional | 0.5 bp |
| Half bid-ask spread | fixed bps of notional | 1 bp |
| Market impact | **square-root law**: `k × σ_daily × √(trade size / ADV)` | k = 0.7 |

The square-root impact model is the standard form in institutional pre-trade cost models (Almgren et al., 2005; Tóth et al., 2011). Impact grows with trade size relative to the stock's average daily dollar volume (ADV), so a strategy that looks fine with $100k may not work with $100M. Set `capital=` to test capacity.

### Holding costs
- Short positions pay a borrow fee (default 50 bp/yr, general collateral).
- Leverage above 1× pays the cash rate plus a financing spread.
- Idle cash earns the T-bill rate (^IRX), so the equity curve reflects what an account would actually earn.
- **Every statistic is computed on excess returns** (strategy return minus the T-bill rate), as is standard. Otherwise a strategy that sits in cash would show a near-infinite Sharpe from interest alone. A unit test checks that an all-cash strategy scores a Sharpe of 0.

The report shows gross return, trading costs and holding costs separately, so you can see exactly how much of the edge execution eats.

## 3. The holdout

Before anything else, a date `oos_start` is fixed. **Everything from that date on is the holdout**, and in-sample is strictly every day before it, with no overlap: no parameter is chosen, no idea is tweaked, nothing is looked at using that data. All of stages 4–5 run on pre-holdout data only. The holdout is evaluated once, at the end.

Once you've looked at holdout results and gone back to change the strategy, the holdout is contaminated. Record that in `extra_trials`.

## 4. Walk-forward and purged cross-validation

A single in-sample/out-of-sample split is one roll of the dice. These methods repeat the "choose parameters on past data, trade them on unseen data" process many times.

**Walk-forward optimisation:** train on 5 years, pick the best parameters, trade them for the next year, roll forward, repeat. The stitched test years form a genuine out-of-sample track record, which shows how the *parameter selection process* performs, not just one parameter set.

**Purged k-fold CV** (López de Prado, ch. 7): standard k-fold CV leaks information in finance because returns are autocorrelated and positions overlap in time. Purging removes training observations right before each test fold, and an **embargo** removes observations right after it, so the model can't learn from data entangled with the test period. Both are set per strategy (`purge=`, `embargo=` in `full_report`) and should be at least the longest holding period. Walk-forward applies the same purge at the end of each training window.

A parameter set that never trades in a window scores a Sharpe of **0**, not "worst". Doing nothing is neutral, and ranking it below a losing variant would distort selection and the overfitting statistics below.

**Combinatorial Purged CV (CPCV)** (López de Prado, ch. 12): split history into N groups and test on every combination of k groups. This produces many complete out-of-sample backtest **paths** (5 paths with N=6, k=2) instead of one. The output is a *distribution* of Sharpe ratios. A strategy that's profitable on 1 of 5 paths is luck; one that's profitable on 5 of 5 is much more credible.

## 5. Overfitting statistics

### Probabilistic Sharpe Ratio (PSR)
Bailey & López de Prado (2012). A Sharpe of 1.0 over 2 years is much less certain than 1.0 over 20 years, and returns with negative skew and fat tails (very common in strategies) make Sharpe estimates less reliable. PSR is the probability that the *true* Sharpe is above zero, after adjusting for sample length, skewness and kurtosis.

### Deflated Sharpe Ratio (DSR)
Bailey & López de Prado (2014). This is the most important number in the report. If you test N strategy variants that all have zero true edge, the best one will still show a positive Sharpe purely by chance. DSR computes the Sharpe you'd *expect* from the best of N worthless strategies, then asks how likely it is that your result beats *that* bar.

**Every variant you tried counts**: every parameter in the grid, plus every earlier version or abandoned idea, declared via `extra_trials`. Under-reporting trials is how backtests lie. The pass threshold is DSR > 0.95.

### Probability of Backtest Overfitting (PBO)
Bailey, Borwein, López de Prado & Zhu (2017), using Combinatorially Symmetric Cross-Validation. History is split into 16 blocks. For every way of picking 8 blocks as in-sample (12,870 combinations), the best in-sample variant is found and its out-of-sample rank is checked. **PBO is the fraction of times the in-sample winner finished in the bottom half out-of-sample.** PBO > 0.5 means "pick the best backtest" does worse than picking at random. The report also shows the slope of in-sample vs out-of-sample Sharpe; a negative slope is a strong sign of overfitting.

### HAC t-statistic
The t-stat of mean returns uses Newey-West standard errors, which are robust to autocorrelation. Without this, strategies that hold positions for days or weeks look more significant than they are. Harvey, Liu & Zhu (2016) argue that after decades of data mining, new factors should clear **t > 3**, not the textbook 2.

## 6. Resampling tests

**Stationary block bootstrap** (Politis & Romano, 1994): resamples the return series in random-length blocks (average 20 days), preserving volatility clustering and autocorrelation, 2,000 times. This gives a 95% confidence interval for the holdout Sharpe. If the interval includes zero, the result is not conclusive.

**Monte Carlo permutation test:** keeps the strategy's positions but shuffles *when* they were held (in 20-day blocks), destroying any timing skill while keeping the same exposure and holding periods. If 30% of random timings do as well as the real strategy, the "edge" is just being in the market. The p-value should be < 0.05.

## 7. Robustness

- **Parameter sensitivity:** a real edge sits on a **plateau**. If lookback = 50 works but 45 and 55 don't, it's a fitted spike.
- **Cost stress:** re-run at 0×, 1×, 2×, 3× and 5× costs. Real execution is almost always worse than the model, so a strategy should survive 2×.
- **Execution delay:** trade 1, 2, 3 or 5 days late. If the edge vanishes with one extra day of delay, it's fragile or relies on information you couldn't act on in time.
- **Regime breakdown:** performance in bull vs bear markets, high vs low volatility, and every calendar year. This shows whether the strategy works throughout or made all its money in one period (e.g. only in 2020).

## 8. Attribution

Strategy returns are regressed on the benchmark (or on Fama-French factors if supplied) with Newey-West t-stats. A long-only strategy that's 1.2× levered on the S&P will look great in a bull market, but that's **beta, not alpha**. The question is whether the intercept (alpha) is significant once market exposure is accounted for. A strategy with high R² and no alpha could be replaced by cheap leverage on an index fund.

---

## The pass/fail checklist

`report.md` for every strategy ends with these nine checks:

1. Holdout Sharpe > 0
2. Holdout HAC t-stat > 2
3. Deflated Sharpe Ratio > 0.95
4. PBO < 0.5
5. ≥ 75% of CPCV paths profitable
6. Permutation test p-value < 0.05
7. Positive Sharpe at 2× costs
8. Positive Sharpe with 1 extra day of execution delay
9. Alpha t-stat > 2 after controlling for market/factor exposure

**Verdict rule:** a strategy is marked ✅ *Works* only if it passes the holdout and overfitting checks (1–6) and at least one of the robustness checks (7–9). Anything else is 🧪 *Iterate* or ❌ *Rejected*. Rejected strategies stay in the repo with their reports, because knowing what doesn't work is half the research.

## What this process can't do

- **Fix bad data.** Survivorship-biased or non-point-in-time data will still produce fake edges; garbage in, garbage out.
- **Model execution perfectly.** Daily close-to-close execution ignores intraday fills, queue position and gaps. Live results will be worse than the backtest; the cost stress test sizes that gap.
- **Guarantee the future.** Edges decay as they become known (McLean & Pontiff, 2016 find published anomalies lose about a third of their returns after publication). A passed validation means "probably real historically", not "will work forever".

## References

- Bailey, D. & López de Prado, M. (2012). *The Sharpe Ratio Efficient Frontier.* Journal of Risk.
- Bailey, D. & López de Prado, M. (2014). *The Deflated Sharpe Ratio.* Journal of Portfolio Management.
- Bailey, D., Borwein, J., López de Prado, M. & Zhu, Q. (2017). *The Probability of Backtest Overfitting.* Journal of Computational Finance.
- López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley. Ch. 7 (purged CV), 11–12 (backtesting, CPCV), 14 (statistics).
- Harvey, C., Liu, Y. & Zhu, H. (2016). *…and the Cross-Section of Expected Returns.* Review of Financial Studies.
- Politis, D. & Romano, J. (1994). *The Stationary Bootstrap.* JASA.
- Newey, W. & West, K. (1987). *A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix.* Econometrica.
- Almgren, R., Thum, C., Hauptmann, E. & Li, H. (2005). *Direct Estimation of Equity Market Impact.* Risk.
- Tóth, B. et al. (2011). *Anomalous Price Impact and the Critical Nature of Liquidity in Financial Markets.* Physical Review X.
- McLean, R. D. & Pontiff, J. (2016). *Does Academic Research Destroy Stock Return Predictability?* Journal of Finance.
