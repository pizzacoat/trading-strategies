# 002 — Buy the close, sell the open (overnight returns)

**Status:** ❌ Rejected (edge is real gross, destroyed by costs)
**Date tested:** 2026-10-16
**Asset(s):** S&P 500 stocks (491) **Frequency:** daily, overnight hold **Type:** calendar / microstructure
**Period:** 2019–2024

> Legacy backtest: run before this repo's validation pipeline existed. Code and raw results are kept exactly as run; see [code/](code/) and [results/](results/).

## Hypothesis
A large share of US equity returns historically accrues overnight (close → next open) rather than during the trading day. If so, holding stocks only overnight should capture most of the market's return with half the time exposed.

## Rules
- Buy each stock at the close, sell at the next day's open, every day.
- Returns on split/dividend-adjusted prices (adjustment factor applied to the open too, so dividends are credited overnight on the ex-date).
- Two scenarios: frictionless, and with costs of $0.01/share slippage + 0.1% commission per side.
- Results grouped by sector, market-cap bucket, beta bucket and their combinations.

## Results

| | Gross | Net of costs |
|---|---|---|
| Avg overnight return per stock | **+5.4 bps/night** | **−18.0 bps/night** |
| Avg intraday return per stock (comparison) | +2.7 bps/day | — |
| Stocks with positive cumulative overnight return | 93% | 0% |
| Median stock overnight Sharpe | 0.67 | −2.37 |
| Best sector (equal-weight portfolio Sharpe) | Industrials 1.03 | Energy −1.57 |
| Equal-weight sector portfolios, cumulative | +54% to +253% | −92% to −96% |

Gross, overnight returns beat intraday returns in every size and beta bucket, so the overnight premium shows up clearly. But each round trip costs ~23 bps under these assumptions, about **4× the 5.4 bp average edge**. Every sector, size and beta bucket is deeply negative after costs.

## Biases in this test
- **Survivorship:** universe is *today's* S&P 500 members, so stocks that dropped out between 2019 and 2024 are missing.
- **Look-ahead in grouping:** market-cap buckets use current market caps and betas are estimated over the full period.
- **Data mining in the combo table:** ranking 27 sector × size × beta combos and picking the best is a search, not evidence.

None of these change the verdict: costs dominate regardless.

## Verdict
❌ **Rejected as tested.** The overnight premium exists before costs, but a strategy that turns over 200% of capital every day needs costs far below the edge. At retail-style costs it loses almost everything.

## What I learned
- **Edge per trade must beat cost per trade.** A daily round trip is the most expensive way to hold anything.
- A real anomaly isn't the same as a tradable strategy.
- **Open question for a re-test:** at institutional costs (~1–3 bps round trip on liquid large caps), or held in a single futures position overnight, does any of the 5.4 bps survive? Worth re-running through the [lab pipeline](../../METHODOLOGY.md) with point-in-time constituents.
