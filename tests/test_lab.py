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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("pass", name)
    print("all tests passed")
