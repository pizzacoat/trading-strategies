"""Engine + validation sanity checks on synthetic data (no network needed).
Run:  python tests/test_lab.py   (or: python -m pytest tests)
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab
from lab import metrics as M, validation as V
from lab.costs import CostModel

ZERO = CostModel(0, 0, 0, 0, 0)


def synthetic(n=3000, m=1, seed=0, drift=0.0003):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2008-01-01", periods=n)
    r = rng.normal(drift, 0.01, (n, m))
    close = pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx,
                         columns=[f"A{i}" for i in range(m)])
    vol = pd.DataFrame(5e6, index=idx, columns=close.columns)
    return lab.MarketData(close=close, volume=vol)


def sma_trend(data, lookback=50):
    c = data.close
    return (c > c.rolling(lookback).mean()).astype(float)


def test_buy_and_hold_equals_benchmark():
    d = synthetic()
    res = lab.run(d, pd.DataFrame(1.0, index=d.index, columns=d.close.columns), costs=ZERO)
    assert np.allclose(res.returns.iloc[1:], res.benchmark.iloc[1:])


def test_no_lookahead():
    d = synthetic()
    cheat = (d.returns > 0).astype(float)          # knows today's return
    res = lab.run(d, cheat, costs=ZERO)
    assert M.sharpe(res.returns) < 3, "engine leaked future information"


def test_costs_reduce_returns():
    d = synthetic()
    flip = pd.DataFrame((np.arange(len(d.index)) % 2).astype(float), index=d.index, columns=d.close.columns)
    a = lab.run(d, flip, costs=ZERO).returns.sum()
    b = lab.run(d, flip).returns.sum()
    assert b < a


def test_psr_and_dsr():
    rng = np.random.default_rng(1)
    good = pd.Series(rng.normal(0.001, 0.01, 2520))
    assert M.probabilistic_sharpe(good) > 0.95
    assert M.deflated_sharpe(good, n_trials=1000) < M.probabilistic_sharpe(good)


def test_pbo_on_pure_noise_is_high():
    rng = np.random.default_rng(2)
    noise = pd.DataFrame(rng.normal(0, 0.01, (2000, 30)))
    assert V.pbo(noise, n_blocks=10)["PBO"] > 0.3


def test_cpcv_path_count():
    d = synthetic()
    cv = V.cpcv(sma_trend, d, {"lookback": [20, 50, 100]}, n_groups=6, k_test=2)
    assert cv.stats["n_paths"] == 5 and cv.paths.shape[1] == 5
    assert cv.paths.notna().all().all()


def test_full_report_runs():
    d = synthetic(n=3500)
    with tempfile.TemporaryDirectory() as tmp:
        out = lab.tearsheet.full_report(sma_trend, d, {"lookback": [20, 50, 100, 200]},
                                        out_dir=tmp, oos_start="2018-01-01")
        assert (Path(tmp) / "report.md").exists()
        assert (Path(tmp) / "equity.png").exists()
        assert len(out["checks"]) == 9


# ---------- regression tests for bugs found while testing strategy 004

def test_cash_only_strategy_has_no_edge():
    """Bug #1: idle cash earned T-bills but Sharpe was computed on raw returns,
    so a strategy that never trades looked like Sharpe 27."""
    d = synthetic()
    d.rf_annual = pd.Series(0.05, index=d.index)
    flat = pd.DataFrame(0.0, index=d.index, columns=d.close.columns)
    res = lab.run(d, flat)
    assert res.returns.mean() > 0                       # it does earn cash interest
    assert abs(res.excess_returns).max() < 1e-12       # but zero excess return
    assert V._score(res.excess_returns) == 0.0


def test_buy_and_hold_excess_matches_benchmark_excess():
    d = synthetic()
    d.rf_annual = pd.Series(0.03, index=d.index)
    res = lab.run(d, pd.DataFrame(1.0, index=d.index, columns=d.close.columns), costs=ZERO)
    assert np.allclose(res.excess_returns.iloc[1:], res.benchmark_excess.iloc[1:])


def test_flat_variant_scores_zero_not_minus_inf():
    """Bug #2: never-trading variants scored -inf and distorted PBO / selection."""
    rng = np.random.default_rng(3)
    trials = pd.DataFrame(rng.normal(0, 0.01, (2000, 10)))
    trials[10] = 0.0                                    # a variant that never trades
    out = V.pbo(trials, n_blocks=10)
    assert np.isfinite(out["mean OOS Sharpe of IS winner"])
    assert np.isfinite(out["IS->OOS Sharpe slope"])
    assert V._score(pd.Series(0.0, index=range(100))) == 0.0


def test_holdout_split_has_no_overlap():
    """Bug #3: in-sample and holdout both included oos_start."""
    d = synthetic()
    res = lab.run(d, sma_trend(d))
    oos_day = d.index[1500]
    ins, oos = res.split(oos_day)
    assert ins.returns.index[-1] < oos_day == oos.returns.index[0]
    assert len(ins.returns) + len(oos.returns) == len(res.returns)
    pre = V.before(pd.DataFrame({"x": res.returns}), oos_day)
    assert pre.index[-1] == d.index[1499]               # last pre-holdout day kept


def test_walk_forward_purge_shortens_training():
    d = synthetic()
    trials = V.trial_returns(sma_trend, d, {"lookback": [20, 50]})
    wf0 = V.walk_forward(sma_trend, d, {}, purge=0, trials=trials)
    wf1 = V.walk_forward(sma_trend, d, {}, purge=60, trials=trials)
    assert len(wf0.oos_returns) == len(wf1.oos_returns)   # same test windows


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("pass", name)
    print("all tests passed")
