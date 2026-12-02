# 004 — Oil supply-shock country rotation (beta-hedged)

**Status:** ❌ Rejected
**Date tested:** 2026-12-01
**Asset(s):** Country ETFs: EWC, NORW (oil exporters) vs INDA, EWJ, EWY (oil importers) **Frequency:** weekly signal, daily target weights **Type:** event / macro, market-neutral
**Period:** 2012-02-03 – 2026-11-27 (first possible trade 2015-02-13, after the 3-year z-score warm-up)
**Holdout starts:** 2021-01-01 (fixed before any testing) **Trials declared:** 39 (36-point grid + 3 ablations)

> First strategy run through the full [lab pipeline](../../METHODOLOGY.md). Code: [code/strategy.py](code/strategy.py) · full report: [results/report.md](results/report.md) · lab bugs found: [LAB_ISSUES.md](LAB_ISSUES.md)

## Hypothesis
Driesprong, Jacobsen & Maat (2008) find that investors underreact to oil price changes: oil moves predict stock returns weeks later, as the news slowly works its way into prices. The effect should be cleaner if we:

1. **Only trade supply-driven oil moves.** If oil jumps because the world economy is booming, copper rises too, and equities may be pricing that demand correctly. If oil moves and copper doesn't, it's more likely a supply shock (OPEC, war, outages), which is a pure transfer from oil importers to exporters.
2. **Express it market-neutral across countries.** Long oil exporters / short oil importers after an oil spike, the reverse after a crash. Beta-hedge the legs so the trade isn't a disguised bet on world equities.

Who loses: investors in country funds who are slow to price the terms-of-trade effect of an oil shock on their country.

## Rules
- **Signal (weekly, Friday close; Thursday if Friday is a holiday):**
  - `oil_z` = L-week WTI return ÷ std of L-week WTI returns over the previous 156 weeks (3 years). The std uses weeks *before* the current one, so a shock can't shrink its own z-score. Same for `copper_z` on HG=F.
  - **Shock week:** |oil_z| > z_thresh.
  - **Supply shock:** copper_z × sign(oil_z) < copper_max (copper didn't confirm the oil move). Otherwise it's a demand shock: no new trade, and any open position keeps running.
- **Entry / exit:** on a supply shock, direction = sign(oil_z): long exporters / short importers if oil is up, reversed if oil is down. Hold for H weeks. A new supply shock resets both direction and clock. Targets are set at the decision-day close and filled at the next close by `lab.run` (lag 1).
- **Weights within each leg (inverse volatility):** w_i ∝ 1 / (60-day std of country i's daily returns, data up to t), normalised to 1 within the leg. No country may exceed 50% of its leg; the excess is redistributed proportionally to the others (repeated until none exceed). Recomputed daily while a position is open.
- **Beta hedge:** each leg's beta = rolling 60-day OLS beta of the leg's daily returns (yesterday's within-leg weights × today's returns) on ACWI, data up to t. Leg sizes solve `long_weight × long_beta = short_weight × short_beta` with `long_weight + short_weight = 1.0` gross. Betas are floored at 0.1 to avoid dividing by ~0 (the floor never bound). On average the exporter leg got 61% of gross exposure, because importers have higher beta.
- **Universe & data:** five fixed, liquid-ish country ETFs that existed throughout. No survivorship issue, but the exporter/importer list is hand-picked (see biases).
- **Costs:** `CostModel(commission_bps=0.5, half_spread_bps=3.0, impact_k=0.7, borrow_bps_annual=100, financing_spread_bps_annual=50)`, lab default capital $1M.

## Data notes
- Yahoo Finance via `lab.data`, total-return-adjusted closes. Prices are cached in `data/cache/` inside this folder (lab's cache directory is redirected at runtime, so nothing outside the strategy folder is written). The data end is pinned to **2026-11-27** (last complete week).
- **Start date:** 2012-02-03, the first day all 8 tickers have data (INDA's inception). Oil/copper z-scores need 3 years of history, so the first valid signal is **2015-02-13**. 2012–2014 is flat warm-up and counts as in-sample days.
- **CL=F negative price:** WTI front-month settled at **−$37.63 on 2020-04-20**. That day is replaced by the last positive price (2020-04-17) carried forward, so the move appears in the 2020-04-21 return instead of as a negative-price return. It was the only non-positive day.
- CL=F, HG=F and ACWI are signal-only. They are not columns of `data.close`, so the engine can't trade them. Futures are aligned to the ETF calendar by carrying the last value forward (never backward).
- **Risk-free rate switched off** (`rf=False`): lab credits T-bill interest to idle cash but computes Sharpe on raw returns, which makes a do-nothing strategy look like an edge ([LAB_ISSUES.md](LAB_ISSUES.md) #1). Returns here are excess-of-cash. Decided before any results were seen.
- CL=F and HG=F are Yahoo's continuous front-month series. They aren't roll-adjusted, so roll gaps leak into weekly returns.

## Parameter grid
| Parameter | Values tested | Why this range |
|---|---|---|
| L (lookback, weeks) | 1, 2, 4 | Weekly to monthly oil moves; the paper uses monthly changes |
| z_thresh | 1.5, 2.0 | "Shock" = a 1.5σ–2σ move; higher would leave almost no events |
| H (holding, weeks) | 2, 4, 8 | The paper's underreaction plays out over weeks to ~2 months |
| copper_max | 0.0, 0.5 | 0.0 = copper must move against oil; 0.5 = tolerate a small confirming move |

36 combinations + 3 ablations = 39 trials, all counted in the Deflated Sharpe.

**Selected on pre-2021 data:** `L=2, z_thresh=2.0, H=4, copper_max=0.0`. All 36 variants had a negative in-sample Sharpe; this was the least negative (−0.11).

## Results
Full report: [results/report.md](results/report.md)

| Net of all costs | In-sample (2012–2020) | Holdout (2021–2026) | ACWI holdout |
|---|---|---|---|
| CAGR | −0.16% | −0.34% | +10.75% |
| Ann. vol | 1.4% | 2.4% | 16.0% |
| Sharpe | −0.11 | −0.13 | 0.72 |
| HAC t-stat | −0.39 | −0.29 | 1.90 |
| Max drawdown | −3.9% | −5.9% | −26.4% |
| Deflated Sharpe | 0.01 | 0.03 | — |
| Days in a position | 3.8% | 7.5% | 100% |
| Supply-shock trades (signal weeks) | 6 | 7 | — |

The volatility is tiny because the strategy is flat ~95% of the time and has gross exposure 1.0 only while in a trade.

| Validation | Result |
|---|---|
| Cost breakdown (ann.) | gross +0.28%, trading costs −0.47%, holding costs −0.03%; turnover 1.6× capital/yr |
| Walk-forward (2017–2020, stitched) | Sharpe −0.44 |
| CPCV | 0 of 5 paths profitable, mean Sharpe −0.35 |
| PBO | 0.254 (lab) · 0.192 with flat = Sharpe 0 ([LAB_ISSUES.md](LAB_ISSUES.md) #2) |
| Holdout bootstrap 95% CI | Sharpe [−1.01, +0.76], P(Sharpe ≤ 0) = 0.63 |
| Permutation test | gross Sharpe 0.16 vs null 95th pct 0.42, p = 0.30 |
| Cost stress | 0× 0.16 · 1× −0.12 · 2× −0.34 · 5× −0.70 |
| Execution delay | lag 1 −0.12 · lag 2 −0.02 · lag 3 +0.05 · lag 5 +0.08 |
| Attribution (ACWI + WTI) | alpha −0.16%/yr (t −0.32), ACWI β −0.007 (t −1.86), WTI β 0.002 (t 0.96), R² 0.005 |

**Checks passed: 1 / 9**

| Check | Pass? |
|---|---|
| Holdout Sharpe > 0 | ❌ (−0.13) |
| Holdout HAC t-stat > 2 | ❌ (−0.29) |
| Deflated Sharpe > 0.95 | ❌ (0.03) |
| PBO < 0.5 | ✅ (0.25; 0.19 corrected) |
| ≥ 75% CPCV paths profitable | ❌ (0%) |
| Permutation p < 0.05 | ❌ (0.30) |
| Survives 2x costs | ❌ (Sharpe −0.34) |
| Survives 1-day delay | ❌ (Sharpe −0.02) |
| Alpha t-stat > 2 | ❌ (−0.32) |

PBO "passes" only in the sense that the in-sample ranking isn't actively misleading. When every variant loses money, a low PBO carries no evidence of an edge.

![equity](results/equity.png)

**Every supply shock the selected parameters traded** (gross P&L of the position it opened, before costs):

| Week | oil_z | copper_z | Trade | Gross P&L |
|---|---|---|---|---|
| 2015-12-11 | −2.67 | +0.85 | short exporters | +1.1% |
| 2015-12-18 | −2.35 | +0.42 | reset, same direction | +0.5% |
| 2018-11-23 | −2.39 | +0.75 | short exporters | +2.4% |
| 2019-01-11 | +2.02 | −0.09 | long exporters | +1.1% |
| 2020-04-17 | −4.37 | +1.77 | short exporters | −0.2% |
| 2020-04-24 | −2.98 | +0.84 | reset, same direction | −1.2% |
| *holdout* | | | | |
| 2025-06-20 | +2.53 | −0.02 | long exporters | −1.4% |
| 2026-03-06 | +6.34 | −0.25 | long exporters | +0.5% |
| 2026-03-13 | +7.24 | −0.96 | reset, same direction | +1.3% |
| 2026-04-17 | −3.42 | +1.90 | short exporters | −1.7% |
| 2026-05-01 | +2.87 | −0.55 | long exporters | −1.6% |
| 2026-05-29 | −2.24 | +0.34 | short exporters | +5.5% |
| 2026-09-11 | +2.36 | −0.28 | long exporters | −2.2% |

There were no trades from mid-2020 to mid-2025. The 2022 Russia/Ukraine oil spike was classified as demand because copper also jumped (copper_z = +2.23).

![monthly](results/monthly.png)

## Ablations
Selected params (`L=2, z_thresh=2.0, H=4, copper_max=0.0`), one component switched off at a time. Declared as 3 extra trials. Data: [results/ablations.csv](results/ablations.csv)

| Variant | IS Sharpe | Holdout Sharpe | Holdout t | Holdout CAGR | Holdout max DD | Holdout β to ACWI (in position) | Trades IS / holdout |
|---|---|---|---|---|---|---|---|
| **Baseline** (copper filter, beta hedge, inverse vol) | −0.11 | **−0.13** | −0.29 | −0.34% | −5.9% | −0.16 | 6 / 7 |
| a) No copper filter (every oil shock) | −0.85 | −0.07 | −0.14 | −0.24% | −6.7% | −0.11 | 33 / 12 |
| b) No beta hedge (dollar-neutral) | −0.14 | −0.17 | −0.44 | −0.53% | −8.9% | −0.19 | 6 / 7 |
| c) Equal weights within legs | −0.10 | −0.21 | −0.46 | −0.57% | −6.3% | −0.16 | 6 / 7 |

- **Copper filter: doesn't improve the holdout.** Holdout Sharpe is −0.13 with it and −0.07 without. In-sample the filter helped a lot: trading every oil shock lost money with t = −2.7, driven by the 2015–16 and March 2020 demand shocks, where the paper's direction was wrong. That in-sample advantage didn't carry into the holdout.
- **Beta hedge: small improvement.** Holdout Sharpe −0.13 vs −0.17, max DD −5.9% vs −8.9%, realised beta −0.16 vs −0.19. The hedge helps a little but doesn't get realised beta to 0 (see sanity checks).
- **Inverse volatility: small improvement.** Holdout Sharpe −0.13 vs −0.21. It only acts on the importer leg; the 2-country exporter leg is always 50/50 (see below).

None of these differences is meaningful: every holdout t-stat is below 0.5 in absolute value, and the strategy holds a position on fewer than 12% of days. No variant makes money in the holdout.

## Sanity checks
Data: [results/sanity_checks.csv](results/sanity_checks.csv), [results/country_weights.csv](results/country_weights.csv)

| Check | Full | In-sample | Holdout |
|---|---|---|---|
| Weeks with valid z-scores | 616 | 308 | 308 |
| Shock weeks (\|oil_z\| > 2) | 45 | 33 | 12 |
| → supply (traded) | 13 (6 oil up / 7 down) | 6 (1 / 5) | 7 (5 / 2) |
| → demand (not traded) | 32 | 27 | 5 |
| % of days in a position | 5.3% | 3.8% | 7.5% |
| Realised β to ACWI, **hedged**, in-position days | −0.08 | — | −0.16 |
| Realised β to ACWI, **unhedged**, in-position days | −0.09 | — | −0.19 |
| Realised β to ACWI, hedged, all days | −0.006 | — | −0.012 |
| Ex-ante portfolio β (from the leg betas used) | 0.000 by construction | | |

Realised average portfolio beta across all days is close to 0 (−0.006). That's mostly because the strategy is flat 95% of the time. On the days it's actually in a trade, realised beta is −0.08 (−0.16 in the holdout), versus an ex-ante beta of exactly 0. Sixty-day betas measured in calm markets don't hold during oil-shock weeks.

**Average weight within its leg (in-position days):**

| Country | Leg | Avg weight | Holdout avg | Range | At 50% cap | Avg \|portfolio weight\| |
|---|---|---|---|---|---|---|
| EWC | exporter | 50.0% | 50.0% | 50–50% | 100% of days | 30.4% |
| NORW | exporter | 50.0% | 50.0% | 50–50% | 100% of days | 30.4% |
| INDA | importer | 38.8% | 46.3% | 19–50% | 10.7% of days | 14.5% |
| EWJ | importer | 39.0% | 37.0% | 26–50% | 0% | 15.3% |
| EWY | importer | 22.1% | 16.7% | 11–43% | 0% | 9.3% |

- **The 50% cap binds every day on the exporter leg.** With two countries, whichever has lower vol is above 50% and gets capped, which forces 50/50. Inverse-vol weighting therefore does nothing on the exporter leg. On the importer leg the cap bound on 10.7% of in-position days (always INDA).
- **Costs come almost entirely from NORW.** Over the full period, gross P&L was +4.1% and trading costs −7.0%: 0.8% commission + spread and 6.2% square-root impact. NORW's median daily dollar volume in the holdout is **$0.27M**, against $95–380M for the other four. At the lab's default $1M capital, a ~$300k NORW leg is more than a full day's volume. Even with impact switched off, the holdout Sharpe is −0.02 (diagnostic only, not used for any choice), so impact explains the cost drag but not the missing edge.
- **Past data only:** confirmed. The signal was recomputed on data truncated at 5 dates (2016-06-15, 2018-11-21, 2020-04-22, 2022-03-09, 2025-08-13) for all 4 variants, and the weights matched the full-data weights up to each cut exactly (max difference 0.0). All rolling windows (z-score std, 60-day vol, 60-day beta) end at t or earlier, the z-score std excludes the current week, and `lab.run` fills day-t weights at the t+1 close.

## Biases in this test
- **Tiny sample.** 13 supply-shock trades in 12 years, 6 of them in-sample. Parameters were selected on 6 trades, and none of the statistics can tell a modest edge from luck at this sample size.
- **Hand-picked universe.** EWC/NORW as exporters and INDA/EWJ/EWY as importers is a judgement made with hindsight about which countries are oil-sensitive. Canada and Norway also have large non-oil sectors.
- **Copper is a crude demand proxy.** It reacts to China and to supply events of its own. The supply/demand split here (13 vs 32) depends on that proxy.
- **Futures data.** Unadjusted front-month rolls in CL=F/HG=F add noise to weekly returns and can create or hide a "shock" on roll weeks. Futures settle before the 4pm ETF close; this is harmless because signals are acted on with a one-day lag.
- **US-listed country ETFs** trade while Japan, Korea and India are closed. They are tradeable prices, but they can deviate from NAV during stress.
- **Costs and capacity.** Impact is modelled at $1M capital; NORW makes the strategy capacity-constrained well below that. Excess-of-cash returns ignore the short-rebate interest a real account would earn.
- **CV leakage.** CPCV/purged k-fold use lab's fixed 20-day purge, shorter than the up-to-8-week holding period ([LAB_ISSUES.md](LAB_ISSUES.md) #3). That would flatter the strategy, which failed anyway.
- **Ablations were scored on the holdout** (as the test design required). They were declared as 3 extra trials, and nothing was changed after seeing them.

## Verdict
❌ **Rejected.** All 36 parameter sets lost money in-sample before the holdout was opened. The selected set also lost money in the holdout (Sharpe −0.13, t −0.29). It passes 1 of 9 checks, and that one (PBO) is uninformative when every variant loses. Even before costs the Sharpe is only 0.16, and the permutation test can't tell it from random timing (p = 0.30). After costs, mainly NORW impact, it's negative.

The underlying problem is that "supply shock, copper didn't confirm" is a rare event: about one a year. That's too few trades for a weak underreaction effect to show up through noise and costs.

## What I learned
- **Most big oil moves are demand shocks.** 32 of 45 shock weeks had copper confirming: the 2015–16 commodity bust, the COVID crash, even the 2022 invasion spike. Requiring "supply only" leaves about one trade a year.
- **Trading demand shocks in the paper's direction lost money in-sample** (Sharpe −0.85, t −2.7). The copper filter was right to exclude them. But removing losers is not the same as finding winners: the supply trades left over had no edge in the holdout.
- **A 50% cap on a 2-asset leg forces 50/50 weights.** Read the weighting rules against the leg sizes before building. More exporters (e.g. Saudi, UAE, Colombia ETFs) would be needed for inverse-vol to do anything there.
- **A 60-day beta hedge isn't market-neutral during the events you trade.** Ex-ante beta was 0, but realised beta in the holdout was −0.16. Betas measured in calm markets shift during oil shocks.
- **Check liquidity before choosing the universe.** Square-root impact was 6.2 of the 7.0 points of trading costs, and NORW (~$0.3M/day, vs ≥$95M for the others) is the only fund where a $1M book is a meaningful share of daily volume. Any re-test needs a liquid exporter proxy, and it would count as new trials.
- **Run a do-nothing strategy through the pipeline first.** An all-cash strategy had a holdout Sharpe of 27 in the lab as shipped, because T-bill interest was counted as return. Found and worked around here ([LAB_ISSUES.md](LAB_ISSUES.md)).
