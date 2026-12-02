# 001 — DK Score (technical undervaluation signal)

**Status:** ✅ Works (signal) / ❌ Rejected (value-trap filter)
**Asset(s):** US large-cap equities **Timeframe:** daily **Type:** mean reversion / quality-gated dip buying
**Live in:** [Observatory](https://observatory-two.vercel.app)

> The indicator's component methodology is proprietary and intentionally not published here.
> This page documents the research process and results only.

## Hypothesis
Large-cap stocks that become *technically* oversold relative to their own history and the market tend to recover — but only if the drawdown isn't a fundamental breakdown (a value trap). Built after getting caught in a value trap on LULU.

## Data
123-stock universe, 2015–present, Python backtest.

## Results
- Signal showed a statistically significant edge at the 95% confidence level across the universe.
- Developed iteratively in Pine Script (TradingView), using MSFT (genuine dip) and LULU (value trap) as primary test cases, then ported to Python for validation and TypeScript for production.

## Value-trap filter — rejected
Six rounds of tests tried to automatically separate real dips from value traps: Piotroski F-Score, Altman Z-Score, 14 individual fundamental metrics, SEC EDGAR risk-language scoring, and others. **All failed out-of-sample** — free fundamental data (yfinance) only reaches back to ~2022–23, too short for valid testing.

**Decision:** don't score fundamentals. Observatory shows raw debt, FCF and CapEx as unscored "worth a closer look" context and leaves the judgment to the user.

## What I learned
- Technical cheapness alone isn't enough; business context matters.
- A filter that looks great in-sample on 2 years of data is not a filter.
- Data availability is a real constraint on what can be validated — saying "this isn't testable yet" is a valid result.
