"""One-call full validation pipeline -> markdown report + charts.

    from lab import MarketData, load_market_data, tearsheet
    data = load_market_data(["SPY"], start="2000-01-01")
    tearsheet.full_report(my_strategy, data, param_grid={...},
                          out_dir="strategies/005-my-idea", oos_start="2018-01-01")
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from . import validation as V
from .costs import CostModel
from .engine import MarketData, run


def _md(df: pd.DataFrame | dict) -> str:
    if isinstance(df, dict):
        df = pd.DataFrame({"value": df})
    return df.to_markdown() if hasattr(df, "to_markdown") else df.to_string()


def _charts(res, oos_start, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r, b = res.returns, res.benchmark
    fig, ax = plt.subplots(4, 1, figsize=(11, 12), gridspec_kw={"height_ratios": [3, 1, 1, 1]})
    ax[0].plot((1 + r).cumprod(), label="Strategy (net)")
    ax[0].plot((1 + res.gross_returns).cumprod(), label="Strategy (gross)", alpha=0.5, ls="--")
    ax[0].plot((1 + b).cumprod(), label="Benchmark", alpha=0.7)
    ax[0].set_yscale("log"); ax[0].legend(); ax[0].set_title("Equity (log)")
    if oos_start:
        for a in ax[:3]:
            a.axvline(pd.Timestamp(oos_start), color="k", ls=":", lw=1)
    dd = M.drawdown_series(r)
    ax[1].fill_between(dd.index, dd, 0, alpha=0.5); ax[1].set_title("Drawdown")
    ax[2].plot(V.rolling_sharpe(res.excess_returns)); ax[2].axhline(0, color="k", lw=0.5)
    ax[2].set_title("Rolling 1y Sharpe (excess of cash)")
    ax[3].hist(r[r != 0], bins=100); ax[3].set_title("Daily return distribution")
    fig.tight_layout(); fig.savefig(out / "equity.png", dpi=110); plt.close(fig)

    monthly = (1 + r).resample("ME").prod() - 1
    tbl = monthly.groupby([monthly.index.year, monthly.index.month]).first().unstack()
    fig, a = plt.subplots(figsize=(11, max(3, len(tbl) * 0.3)))
    lim = np.nanmax(np.abs(tbl.to_numpy())) if tbl.size else 0.1
    im = a.imshow(tbl, cmap="RdYlGn", vmin=-lim, vmax=lim, aspect="auto")
    a.set_yticks(range(len(tbl))); a.set_yticklabels(tbl.index)
    a.set_xticks(range(tbl.shape[1])); a.set_xticklabels(tbl.columns)
    fig.colorbar(im); a.set_title("Monthly returns")
    fig.tight_layout(); fig.savefig(out / "monthly.png", dpi=110); plt.close(fig)


def full_report(strategy, data: MarketData, param_grid: dict, out_dir: str,
                oos_start: str, benchmark: pd.Series | None = None,
                factors: pd.DataFrame | None = None, costs: CostModel | None = None,
                extra_trials: int = 0, title: str | None = None,
                purge: int = 20, embargo: int = 20, **run_kwargs) -> dict:
    """Runs the whole validation stack and writes report.md, equity.png, monthly.png.

    oos_start    : data from here on is the HOLDOUT. Parameters are chosen on data
                   before it only. Set it before you look at anything.
    extra_trials : variants you tried outside this grid (other ideas, earlier
                   versions). Counted in the Deflated Sharpe Ratio. Be honest.
    purge/embargo: trading days removed around test folds in walk-forward and CV.
                   Set purge to at least the strategy's longest holding period.
    factors      : factor returns for attribution, as EXCESS returns (minus cash).
                   Defaults to the benchmark in excess of the risk-free rate.

    All statistics use returns in excess of the risk-free rate (Result.excess_returns).
    """
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    costs = costs or CostModel()
    kw = dict(costs=costs, benchmark=benchmark, **run_kwargs)

    trials = V.trial_returns(strategy, data, param_grid, **kw)
    n_trials = trials.shape[1] + extra_trials
    pre = V.before(trials, oos_start)          # strictly before the holdout
    trial_srs = list(pre.apply(M.sharpe).fillna(0.0))

    # 1. choose params on pre-holdout data only
    best_key = pre.apply(V._score).idxmax()
    best = V.param_combos(param_grid)[list(trials.columns).index(best_key)]
    res = run(data, strategy(data, **best), params=best, **kw)
    ins, oos = res.split(oos_start)            # non-overlapping

    headline = pd.DataFrame({
        "In-sample": M.summary(ins.excess_returns, n_trials, trial_srs),
        "Holdout (OOS)": M.summary(oos.excess_returns, n_trials, trial_srs),
        "Benchmark OOS": M.summary(oos.benchmark_excess),
    })
    costs_tbl = pd.DataFrame({
        "Gross return (ann.)": [res.gross_returns.mean() * 252],
        "Trading costs (ann.)": [res.trading_costs.mean() * 252],
        "Holding costs (ann.)": [res.holding_costs.mean() * 252],
        "Turnover (ann., x capital)": [res.turnover.mean() * 252],
        "Avg gross exposure": [res.weights.abs().sum(axis=1).mean()],
    }).T.rename(columns={0: "value"}).round(4)

    # 2. validation on pre-holdout history only (holdout stays untouched)
    wf = V.walk_forward(strategy, data, param_grid, purge=purge, trials=pre)
    pk = V.purged_kfold(strategy, data, param_grid, purge=purge, embargo=embargo, trials=pre)
    cv = V.cpcv(strategy, data, param_grid, purge=purge, embargo=embargo, trials=pre)
    pb = V.pbo(pre) if pre.shape[1] > 1 else {"PBO": "n/a (single variant)"}
    boot = V.stationary_bootstrap(oos.excess_returns)
    perm = V.permutation_test(strategy, data, best, **kw)
    sens = V.parameter_sensitivity(pre)
    cstress = V.cost_stress(strategy, data, best, base=costs, benchmark=benchmark, **run_kwargs)
    delay = V.delay_test(strategy, data, best, costs=costs, benchmark=benchmark,
                         **{k: v for k, v in run_kwargs.items() if k != "lag"})
    mkt_px = data.close.mean(axis=1) if benchmark is None else (1 + benchmark).cumprod()
    mkt_r = data.returns.mean(axis=1) if benchmark is None else benchmark
    regimes = V.regime_breakdown(res.excess_returns, mkt_px, mkt_r)
    fac = factors if factors is not None else res.benchmark_excess.rename("market")
    ab = M.alpha_beta(res.excess_returns, fac)

    _charts(res, oos_start, out)

    # 3. verdict checklist
    hs = headline["Holdout (OOS)"]
    checks = {
        "Holdout Sharpe > 0": hs["Sharpe"] > 0,
        "Holdout HAC t-stat > 2": hs["t-stat (HAC)"] > 2,
        "Deflated Sharpe > 0.95": (hs["DSR"] > 0.95) if not np.isnan(hs["DSR"]) else hs["PSR (SR>0)"] > 0.95,
        "PBO < 0.5": (pb["PBO"] < 0.5) if isinstance(pb["PBO"], float) else True,
        ">= 75% of CPCV paths profitable": cv.stats["% paths Sharpe > 0"] >= 0.75,
        "Permutation p-value < 0.05": perm["p-value"] < 0.05,
        "Survives 2x costs": cstress.loc["2x costs", "Sharpe"] > 0,
        "Survives 1 extra day of delay": delay.iloc[1]["Sharpe"] > 0,
        "Alpha t-stat > 2 (not just beta)": ab.loc["alpha", "t-stat"] > 2,
    }
    passed = sum(bool(v) for v in checks.values())
    check_md = "\n".join(f"- [{'x' if v else ' '}] {k}" for k, v in checks.items())

    md = f"""# {title or getattr(strategy, '__name__', 'Strategy')} — validation report

**Selected params (chosen on data before {oos_start}):** `{best_key}`
**Variants tested:** {trials.shape[1]} in grid + {extra_trials} declared elsewhere = **{n_trials} trials**
**Checks passed:** {passed}/{len(checks)}
*All statistics are on returns in excess of the risk-free rate. Purge / embargo: {purge} / {embargo} trading days.*

{check_md}

![equity](equity.png)

## 1. Headline performance (net of all costs)
{_md(headline)}

## 2. Cost breakdown
{_md(costs_tbl)}

## 3. Walk-forward (pre-holdout)
{_md(wf.stats)}

{_md(wf.chosen)}

## 4. Purged k-fold CV
{_md(pk)}

## 5. Combinatorial purged CV
{_md(cv.stats)}

## 6. Probability of backtest overfitting
{_md(pb)}

## 7. Bootstrap confidence interval (holdout Sharpe)
{_md(boot)}

## 8. Permutation test (is the timing skilful?)
{_md(perm)}

## 9. Parameter sensitivity (pre-holdout)
{_md(sens.head(25))}

## 10. Cost stress
{_md(cstress)}

## 11. Execution delay
{_md(delay)}

## 12. Factor attribution (Newey-West t-stats), R² = {ab.attrs.get('r2', float('nan')):.3f}
{_md(ab.round(4))}

## 13. Regimes & calendar years
{_md(regimes)}

![monthly](monthly.png)
"""
    (out / "report.md").write_text(md)
    return {"best_params": best, "result": res, "checks": checks, "headline": headline}
