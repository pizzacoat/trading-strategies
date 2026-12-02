# Trading Strategies

A research log of trading strategies I've found and tested, including the ones that didn't work.

Every strategy is run through the same institutional-style validation pipeline: realistic costs and execution, a locked holdout period, walk-forward and combinatorial purged cross-validation, Deflated Sharpe Ratio, Probability of Backtest Overfitting, permutation and bootstrap tests, and factor attribution. **See [METHODOLOGY.md](METHODOLOGY.md) for how and why.**

## Strategies

| # | Strategy | Type | Asset | Tested | Status | Result |
|---|---|---|---|---|---|---|
| [001](strategies/001-dk-score) | DK Score: technical undervaluation | Mean reversion | US large caps | 2026 | ✅ Signal / ❌ value-trap filter | Significant edge at 95% CI (123 stocks, 2015–); fundamentals filter untestable with free data |
| [002](strategies/002-overnight-returns) | Buy the close, sell the open | Overnight / calendar | S&P 500 stocks | 2026-10-16 | ❌ Rejected | +5.4 bps/night gross, −18 bps after costs; costs are ~4× the edge |
| [003](strategies/003-pairs-trading) | Pairs trading: competitor pairs + cointegration stat-arb | Stat arb | US large caps | 2026-10-22 | ❌ Rejected | Avg config Sharpe < 0; all 50 cointegrated pairs broke down by 2020 Q4 |
| [004](strategies/004-oil-supply-shock-rotation) | Oil supply-shock country rotation (beta-hedged) | Macro / event, market-neutral | Country ETFs | 2026-12-01 | ❌ Rejected | Holdout Sharpe −0.13, 1/9 checks; ~1 supply shock a year is too few trades to beat costs |

002 and 003 are legacy backtests run before the validation pipeline existed; their code and raw results are kept as run.

**Status key:** 🧪 Testing · ✅ Works · ❌ Rejected · 📝 Paper trading · 💰 Live

## Repo layout
```
METHODOLOGY.md       how every strategy is tested
lab/
  engine.py          execution simulator: next-bar fills, drifting weights, leverage caps
  costs.py           commission + spread + square-root market impact, borrow, financing
  metrics.py         performance stats, PSR, Deflated Sharpe, HAC t-stats, alpha/beta
  validation.py      walk-forward, purged k-fold, CPCV, PBO, bootstrap, permutation,
                     parameter / cost / delay / regime robustness
  tearsheet.py       one call -> full report.md + charts
  data.py            Yahoo Finance loader with local cache
strategies/
  _TEMPLATE.md
  NNN-name/          README.md (write-up) · code/ · results/ (report.md, charts, CSVs)
tests/               engine + validation sanity checks (no look-ahead, PBO on noise, etc.)
```

## Usage
```bash
pip install -r requirements.txt
python tests/test_lab.py
```
```python
import lab

def my_strategy(data, lookback=50):
    c = data.close
    return (c > c.rolling(lookback).mean()).astype(float)   # target weights

data = lab.load_market_data(["SPY"], start="2000-01-01")
lab.tearsheet.full_report(
    my_strategy, data,
    param_grid={"lookback": [20, 50, 100, 200]},
    oos_start="2018-01-01",              # locked holdout
    out_dir="strategies/005-my-idea/results",
    extra_trials=0,                      # variants tried outside this grid
)
```

*Research only. Not investment advice.*
