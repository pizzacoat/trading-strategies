# 003 — Pairs trading (competitor pairs + S&P 500 cointegration stat-arb)

**Status:** ❌ Rejected
**Date tested:** 2026-10-22
**Asset(s):** US large caps **Frequency:** daily **Type:** statistical arbitrage / mean reversion

> Legacy backtest: run before this repo's validation pipeline existed. Code and raw results are kept exactly as run; see [code/](code/) and [results/](results/).

## Hypothesis
Two stocks driven by the same economics (competitors in the same industry) should move together. When their prices drift apart, short the winner and buy the loser, betting the gap closes. The trade is market-neutral, so returns shouldn't depend on the market's direction.

Tested in two stages: hand-picked competitor pairs first, then a systematic search across the whole S&P 500.

---

## Stage 1: Hand-picked competitor pairs (`code/pairs_backtest.py`)

**Pairs:** KO/PEP, MCD/YUM, V/MA, JPM/BAC, NKE/ADDYY, XOM/CVX, BA/LMT, 2014–2024.
**Rules:** z-score of the price ratio A/B over a rolling window. Enter when |z| > threshold (short the expensive one, buy the cheap one); exit when z crosses 0; stop out at 2× threshold. Dollar-neutral, next-day fills, 0.1% commission per leg.
**Search:** 7 entry thresholds (0.5σ–2.0σ) × 7 windows (20–252 days), best config per pair picked by Sharpe.

| Pair | Best threshold | Best window | Total return | Sharpe | Max DD | Trades |
|---|---|---|---|---|---|---|
| MCD/YUM | 1.75σ | 252d | +41.0% | 0.62 | −8.1% | 18 |
| V/MA | 1.75σ | 252d | +30.5% | 0.55 | −9.9% | 18 |
| XOM/CVX | 2.0σ | 90d | +20.7% | 0.35 | −19.0% | 33 |
| NKE/ADDYY | 1.0σ | 60d | +33.5% | 0.32 | −26.2% | 108 |
| KO/PEP | 1.5σ | 180d | +5.9% | 0.15 | −9.2% | 24 |
| JPM/BAC | 2.0σ | 252d | −0.4% | 0.02 | −21.0% | 14 |
| BA/LMT | 1.75σ | 60d | −30.0% | −0.19 | −38.3% | 46 |

**The catch:** these are the *best* of 14 configs per pair, chosen on the same data they're scored on (~98 trials, no holdout). The **average** config across pairs had a **negative Sharpe at every threshold** in the 60-day sweep (−0.97 at 0.5σ to −0.15 at 2.0σ), and −0.08 across the window sweep. The best-config results are what selection on noise looks like.

Other observations: 29% of trades hit the stop-loss, and most winning configs used high thresholds and long windows, which trade less often.

---

## Stage 2: S&P 500 cointegration stat-arb (`code/stat_arb.py`)

Fixes Stage 1's main flaw with a strict out-of-sample split.

**Formation (2015–2019):** Engle-Granger cointegration test on every same-sector pair; take the top 50 by p-value; OLS hedge ratio.
**Test (2020–2024), no new pairs ever added:** quarterly re-test on the trailing 252 days, dropping pairs with p > 0.10. Enter at |z| > 2, exit at |z| < 0.5, stop at |z| > 3.5. Max 20 open pairs, next-day open fills, 0.1% commission + 0.05% slippage per leg, 0.5%/yr borrow.

| Out-of-sample 2020–2024 | Pairs strategy | SPY |
|---|---|---|
| Total return | +2.4% | +96.4% |
| Sharpe | 0.31 | 0.75 |
| Max drawdown | −4.8% | −33.7% |
| Correlation to SPY | −0.09 | 1.00 |
| Trades | 86 (57% winners) | — |
| Avg gross exposure | 5% of capital | 100% |

**What actually happened:**
- **12,191 pairs tested; 669 passed p < 0.05. About 610 would pass by pure chance.** The screen barely beat random.
- **43 of 50 pairs lost cointegration in 2020 Q2** (COVID broke every relationship), and **all 50 were gone by 2020 Q4.**
- The strategy traded only in 2020, then sat in cash for four years. Exits: 40 mean-reversion, 33 stop-losses, 13 forced by cointegration breakdown.

## Biases in this test
- **Survivorship:** both stages use today's S&P 500 members.
- **Multiple testing:** Stage 1 picks the best of ~98 in-sample configs; Stage 2's formation screen is almost entirely false positives.

## Verdict
❌ **Rejected.** Stage 1 shows no edge once you stop looking only at the best config. Stage 2 shows that statistically cointegrated pairs found in one period don't stay cointegrated in the next.

## What I learned
- **With many tests, p < 0.05 means nothing on its own.** Testing 12,191 pairs at 5% gives ~610 "significant" pairs from noise. This is exactly what the Deflated Sharpe Ratio and PBO in the [lab pipeline](../../METHODOLOGY.md) now correct for.
- **Judge a parameter search by the average config, not the best.** The best of many is mostly luck.
- **Statistical relationships need an economic reason.** Pairs like PGR/PYPL passed the test but have no business reason to move together.
- **Design flaw to fix in a re-test:** never adding new pairs meant the strategy died once the original 50 broke. A rolling re-formation (e.g. re-select pairs every year on the trailing 3–5 years) would keep it trading.
