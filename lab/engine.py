"""Backtest engine.

Contract
--------
A strategy is any function  `strategy(data: MarketData, **params) -> pd.DataFrame`
returning TARGET WEIGHTS (fraction of capital, columns = tickers, index = dates).
+1 = 100% long, -0.5 = 50% short, 0 = flat. Weights are decided using
information available at the close of day t.

Execution
---------
Target weights from day t are executed at day t+`lag` (default 1) close-to-close,
so the earliest return a signal can earn is day t+1's. This removes look-ahead
bias by construction. Positions drift with prices between rebalances (realistic
buy-and-hold behaviour) unless the strategy re-issues targets every day.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .costs import CostModel, TRADING_DAYS


@dataclass
class MarketData:
    """Aligned market data passed to every strategy."""
    close: pd.DataFrame                      # adjusted close
    open: pd.DataFrame | None = None
    high: pd.DataFrame | None = None
    low: pd.DataFrame | None = None
    volume: pd.DataFrame | None = None
    rf_annual: pd.Series | None = None       # risk-free rate, annualised decimal (e.g. 0.05)

    @property
    def returns(self) -> pd.DataFrame:
        return self.close.pct_change()

    @property
    def index(self):
        return self.close.index

    def adv_notional(self, window: int = 20) -> pd.DataFrame | None:
        if self.volume is None:
            return None
        # use yesterday's ADV so cost estimates don't peek at today's volume
        return (self.volume * self.close).rolling(window).mean().shift(1)

    def rf_daily(self) -> pd.Series:
        if self.rf_annual is None:
            return pd.Series(0.0, index=self.index)
        return (self.rf_annual.reindex(self.index).ffill().fillna(0.0)) / TRADING_DAYS


@dataclass
class Result:
    name: str
    returns: pd.Series            # net daily returns
    gross_returns: pd.Series      # before any costs
    trading_costs: pd.Series
    holding_costs: pd.Series
    weights: pd.DataFrame         # weights actually held (start of day)
    turnover: pd.Series           # sum |trade| per day
    benchmark: pd.Series
    params: dict = field(default_factory=dict)
    rf: pd.Series | None = None   # daily risk-free rate used for cash interest

    @property
    def equity(self) -> pd.Series:
        return (1 + self.returns).cumprod()

    @property
    def _rf(self) -> pd.Series:
        if self.rf is None:
            return pd.Series(0.0, index=self.returns.index)
        return self.rf.reindex(self.returns.index).fillna(0.0)

    @property
    def excess_returns(self) -> pd.Series:
        """Net returns minus the risk-free rate. ALL statistics (Sharpe, t-stats,
        PSR/DSR, alpha, validation) are computed on this, so a strategy that sits in
        cash earning T-bills scores a Sharpe of ~0, not a fake edge."""
        return self.returns - self._rf

    @property
    def benchmark_excess(self) -> pd.Series:
        return self.benchmark - self._rf

    def slice(self, start=None, end=None) -> "Result":
        """Label-based slice, inclusive at both ends (pandas .loc semantics)."""
        s = slice(start, end)
        return Result(self.name, self.returns.loc[s], self.gross_returns.loc[s],
                      self.trading_costs.loc[s], self.holding_costs.loc[s],
                      self.weights.loc[s], self.turnover.loc[s], self.benchmark.loc[s],
                      self.params, None if self.rf is None else self.rf.loc[s])

    def split(self, oos_start) -> tuple["Result", "Result"]:
        """Non-overlapping split: in-sample = dates < oos_start, holdout = dates >= oos_start."""
        ts = pd.Timestamp(oos_start)
        idx = self.returns.index
        before, after = idx[idx < ts], idx[idx >= ts]
        ins = self.slice(before[0], before[-1]) if len(before) else self.slice(ts, ts - pd.Timedelta(days=1))
        oos = self.slice(after[0], after[-1]) if len(after) else self.slice(ts, ts - pd.Timedelta(days=1))
        return ins, oos


def run(
    data: MarketData,
    target: pd.DataFrame | pd.Series,
    costs: CostModel | None = None,
    capital: float = 1_000_000,
    lag: int = 1,
    rebalance_threshold: float = 0.0,
    max_gross_leverage: float | None = None,
    benchmark: pd.Series | None = None,
    name: str = "strategy",
    params: dict | None = None,
) -> Result:
    """Simulate a strategy's target weights with realistic execution and costs.

    rebalance_threshold : skip trades smaller than this weight change (no-trade band)
    max_gross_leverage  : scale targets down if sum(|w|) exceeds this
    """
    costs = costs or CostModel()
    close = data.close
    if isinstance(target, pd.Series):
        target = target.to_frame(close.columns[0])
    target = target.reindex(index=close.index, columns=close.columns).ffill().fillna(0.0)

    if max_gross_leverage is not None:
        gross = target.abs().sum(axis=1)
        scale = (max_gross_leverage / gross).clip(upper=1.0).fillna(1.0)
        target = target.mul(scale, axis=0)

    executed_target = target.shift(lag).fillna(0.0)
    rets = data.returns.fillna(0.0)

    # path-dependent loop: weights drift with prices, trade only toward targets
    n, m = rets.shape
    R = rets.to_numpy()
    T = executed_target.to_numpy()
    W = np.zeros((n, m))          # weights held during day i
    trades = np.zeros((n, m))
    w = np.zeros(m)
    for i in range(n):
        desired = T[i]
        delta = desired - w
        if rebalance_threshold > 0:
            delta = np.where(np.abs(delta) >= rebalance_threshold, delta, 0.0)
        w = w + delta
        trades[i] = delta
        W[i] = w
        # drift: after earning today's return, weights change with relative performance
        port = 1 + np.dot(w, R[i])
        w = w * (1 + R[i]) / port if port != 0 else w

    W = pd.DataFrame(W, index=close.index, columns=close.columns)
    trades = pd.DataFrame(trades, index=close.index, columns=close.columns)

    gross_ret = (W * rets).sum(axis=1)
    # cost-model volatility uses past data only: 20d rolling std, falling back to the
    # expanding std (also past-only) early on, then a conservative 2%/day before any history
    past = rets.shift(1)
    vol = past.rolling(20).std().fillna(past.expanding(min_periods=2).std()).fillna(0.02)
    tc = costs.trading_cost(trades, capital, vol, data.adv_notional()).sum(axis=1)
    hc = costs.holding_cost(W, data.rf_daily())
    net = gross_ret - tc - hc

    if benchmark is None:
        benchmark = rets.mean(axis=1)  # equal-weight buy & hold of the universe
    benchmark = benchmark.reindex(net.index).fillna(0.0)

    return Result(name, net, gross_ret, tc, hc, W, trades.abs().sum(axis=1),
                  benchmark, params or {}, data.rf_daily())


def backtest(strategy, data: MarketData, params: dict | None = None, **run_kwargs) -> Result:
    """Convenience: call strategy(data, **params) then run()."""
    params = params or {}
    target = strategy(data, **params)
    name = run_kwargs.pop("name", getattr(strategy, "__name__", "strategy"))
    return run(data, target, name=name, params=params, **run_kwargs)


# ---------- portfolio construction helpers ----------

def vol_target(weights: pd.DataFrame, data: MarketData, target_vol: float = 0.10,
               lookback: int = 60, max_leverage: float = 2.0) -> pd.DataFrame:
    """Scale weights so ex-ante portfolio vol ~= target_vol (annualised).
    Uses only past returns (covariance estimated up to day t)."""
    rets = data.returns.fillna(0.0)
    out = weights.copy() * 0.0
    cov_roll = rets.rolling(lookback).cov()
    for t in weights.index[lookback:]:
        w = weights.loc[t].to_numpy()
        if not np.any(w):
            continue
        cov = cov_roll.loc[t].to_numpy()
        pvol = np.sqrt(max(w @ cov @ w, 0)) * np.sqrt(TRADING_DAYS)
        scale = min(target_vol / pvol, max_leverage) if pvol > 0 else 0.0
        out.loc[t] = w * scale
    return out
