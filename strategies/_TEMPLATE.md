# NNN — Strategy name

**Status:** 🧪 Testing / ✅ Works / ❌ Rejected / 📝 Paper trading / 💰 Live
**Asset(s):** **Frequency:** **Type:** trend / mean reversion / carry / vol / event / options
**Date tested:** YYYY-MM-DD **Holdout starts:** YYYY-MM-DD (fixed before any testing) **Trials declared:** N

## Hypothesis
Why should this make money? Who is on the other side, and why are they willing to lose?
Written before the first backtest.

## Rules
- **Signal:**
- **Entry / exit:**
- **Sizing:**
- **Universe & data:** (note survivorship / point-in-time issues)

## Parameter grid
| Parameter | Values tested | Why this range |
|---|---|---|

## Results
Full report: [results/report.md](results/report.md)

| Check | Pass? |
|---|---|
| Holdout Sharpe > 0 | |
| Holdout HAC t-stat > 2 | |
| Deflated Sharpe > 0.95 | |
| PBO < 0.5 | |
| ≥ 75% CPCV paths profitable | |
| Permutation p < 0.05 | |
| Survives 2x costs | |
| Survives 1-day delay | |
| Alpha t-stat > 2 | |

![equity](results/equity.png)

## Verdict
Keep, kill or iterate, and why.

## What I learned
