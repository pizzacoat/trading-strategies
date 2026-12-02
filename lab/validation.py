"""Validation: is the backtest real, or did we just fit noise?

Every function here takes the same inputs:
    strategy   : callable(data, **params) -> target weights
    data       : MarketData
    param_grid : dict of {param: [values]}  — every combination counts as a "trial"

Parameter selection always happens on training data only; performance is only
ever judged on data the selection never saw.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from math import comb

import numpy as np
import pandas as pd

from . import metrics as M
from .engine import MarketData, Result, run
from .costs import CostModel

TRADING_DAYS = 252


# ---------------------------------------------------------------- helpers

def param_combos(param_grid: dict) -> list[dict]:
    if not param_grid:
        return [{}]
    keys = list(param_grid)
    return [dict(zip(keys, v)) for v in itertools.product(*(param_grid[k] for k in keys))]


def _key(p: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in p.items()) or "default"


def trial_returns(strategy, data: MarketData, param_grid: dict, **run_kwargs) -> pd.DataFrame:
    """Full-history net returns for every parameter combination (T x N matrix).
    Strategies must be causal, so computing on full history and slicing later
    introduces no look-ahead; it just avoids indicator warm-up gaps."""
    cols = {}
    for p in param_combos(param_grid):
        res = run(data, strategy(data, **p), params=p, **run_kwargs)
        cols[_key(p)] = res.excess_returns
    return pd.DataFrame(cols)


def _score(r: pd.Series) -> float:
    """Sharpe used for parameter selection. A variant that never trades (zero
    variance) scores 0, not -inf: 'did nothing' must not rank below 'lost money'."""
    s = M.sharpe(r)
    return 0.0 if np.isnan(s) else s


def before(df, oos_start):
    """Rows strictly before oos_start (no overlap with the holdout)."""
    return df[df.index < pd.Timestamp(oos_start)]


# ---------------------------------------------------------------- 1. walk-forward

@dataclass
class WalkForwardResult:
    oos_returns: pd.Series           # stitched out-of-sample returns
    chosen: pd.DataFrame             # params chosen per window
    stats: dict


def walk_forward(strategy, data: MarketData, param_grid: dict,
                 train_years: float = 5, test_years: float = 1,
                 anchored: bool = False, purge: int = 20,
                 trials: pd.DataFrame | None = None,
                 **run_kwargs) -> WalkForwardResult:
    """Rolling (or anchored/expanding) walk-forward optimisation.
    Optimise on [train], trade the winner on the next [test], roll forward.
    The last `purge` days of each training window are dropped so positions
    still open at the boundary can't leak into the test period. Set purge to
    at least the strategy's maximum holding period (in trading days)."""
    trials = trials if trials is not None else trial_returns(strategy, data, param_grid, **run_kwargs)
    idx = trials.index
    tr, te = int(train_years * TRADING_DAYS), int(test_years * TRADING_DAYS)
    pieces, rows = [], []
    start = 0
    while start + tr < len(idx):
        train_lo = 0 if anchored else start
        train = trials.iloc[train_lo:max(train_lo + 1, start + tr - purge)]
        test = trials.iloc[start + tr:start + tr + te]
        best = train.apply(_score).idxmax()
        pieces.append(test[best])
        rows.append({"train_start": idx[train_lo].date(), "test_start": test.index[0].date(),
                     "test_end": test.index[-1].date(), "params": best,
                     "train_sharpe": round(_score(train[best]), 2),
                     "test_sharpe": round(_score(test[best]), 2)})
        start += te
    oos = pd.concat(pieces)
    return WalkForwardResult(oos, pd.DataFrame(rows),
                             M.summary(oos, n_trials=trials.shape[1],
                                       trial_sharpes=list(trials.apply(M.sharpe).fillna(0.0))))


# ---------------------------------------------------------------- 2. purged k-fold / CPCV

def _purged_train_mask(n: int, test_groups: list[tuple[int, int]], purge: int, embargo: int) -> np.ndarray:
    """True where an observation may be used for training: outside test groups,
    minus `purge` days before each test block (label overlap) and `embargo`
    days after it (serial-correlation leakage)."""
    mask = np.ones(n, dtype=bool)
    for lo, hi in test_groups:
        mask[max(0, lo - purge):min(n, hi + embargo)] = False
    return mask


def _groups(n: int, n_groups: int) -> list[tuple[int, int]]:
    edges = np.linspace(0, n, n_groups + 1).astype(int)
    return [(edges[i], edges[i + 1]) for i in range(n_groups)]


def purged_kfold(strategy, data: MarketData, param_grid: dict, k: int = 5,
                 purge: int = 20, embargo: int = 20, trials: pd.DataFrame | None = None,
                 **run_kwargs) -> pd.DataFrame:
    """Purged k-fold CV (Lopez de Prado, 2018, ch. 7). Each fold is tested by
    params optimised on the other k-1 folds with purge/embargo gaps."""
    trials = trials if trials is not None else trial_returns(strategy, data, param_grid, **run_kwargs)
    n = len(trials)
    rows = []
    for gi, (lo, hi) in enumerate(_groups(n, k)):
        train = trials.iloc[_purged_train_mask(n, [(lo, hi)], purge, embargo)]
        best = train.apply(_score).idxmax()
        test = trials.iloc[lo:hi][best]
        rows.append({"fold": gi + 1, "test_start": trials.index[lo].date(),
                     "test_end": trials.index[hi - 1].date(), "params": best,
                     "train_sharpe": round(_score(train[best]), 2),
                     "test_sharpe": round(_score(test), 2)})
    return pd.DataFrame(rows)


@dataclass
class CPCVResult:
    paths: pd.DataFrame          # each column = one full out-of-sample backtest path
    path_sharpes: pd.Series
    stats: dict


def cpcv(strategy, data: MarketData, param_grid: dict, n_groups: int = 6, k_test: int = 2,
         purge: int = 20, embargo: int = 20, trials: pd.DataFrame | None = None,
         **run_kwargs) -> CPCVResult:
    """Combinatorial Purged Cross-Validation (Lopez de Prado, 2018, ch. 12).

    Split history into N groups; every combination of k groups is a test set
    (C(N,k) splits). Recombining the test pieces yields phi = k/N * C(N,k)
    complete out-of-sample backtest PATHS instead of one. You get a
    *distribution* of Sharpe ratios, not a single lucky number."""
    trials = trials if trials is not None else trial_returns(strategy, data, param_grid, **run_kwargs)
    n = len(trials)
    groups = _groups(n, n_groups)
    splits = list(itertools.combinations(range(n_groups), k_test))
    n_paths = k_test * comb(n_groups, k_test) // n_groups

    # for each split, pick best params on purged train, record test returns per group
    group_results: dict[int, list[pd.Series]] = {g: [] for g in range(n_groups)}
    for split in splits:
        test_blocks = [groups[g] for g in split]
        train = trials.iloc[_purged_train_mask(n, test_blocks, purge, embargo)]
        best = train.apply(_score).idxmax()
        for g in split:
            lo, hi = groups[g]
            group_results[g].append(trials.iloc[lo:hi][best])

    # path j = j-th occurrence of each group, concatenated in time order
    paths = {}
    for j in range(n_paths):
        paths[f"path_{j + 1}"] = pd.concat([group_results[g][j] for g in range(n_groups)])
    paths = pd.DataFrame(paths)
    ps = paths.apply(M.sharpe)
    stats = {
        "n_splits": len(splits), "n_paths": n_paths,
        "Sharpe mean": round(float(ps.mean()), 3), "Sharpe std": round(float(ps.std()), 3),
        "Sharpe min": round(float(ps.min()), 3), "Sharpe max": round(float(ps.max()), 3),
        "% paths Sharpe > 0": round(float((ps > 0).mean()), 3),
    }
    return CPCVResult(paths, ps, stats)


# ---------------------------------------------------------------- 3. overfitting probability

def pbo(trials: pd.DataFrame, n_blocks: int = 16) -> dict:
    """Probability of Backtest Overfitting via CSCV (Bailey, Borwein,
    Lopez de Prado & Zhu, 2017). For every way of splitting history into equal
    IS/OOS halves, take the best-IS variant and see where it ranks OOS.
    PBO = share of splits where the IS winner lands in the bottom half OOS.
    PBO > 0.5 means your selection process is worse than a coin flip."""
    if trials.shape[1] < 2:
        return {"PBO": np.nan, "note": "need >= 2 variants"}
    X = trials.fillna(0.0).to_numpy()
    n, N = X.shape
    blocks = _groups(n, n_blocks)
    S1 = np.array([X[lo:hi].sum(0) for lo, hi in blocks])          # block sums
    S2 = np.array([(X[lo:hi] ** 2).sum(0) for lo, hi in blocks])   # block sums of squares
    C = np.array([hi - lo for lo, hi in blocks], dtype=float)

    def sr(ids):
        cnt = C[ids].sum(); m = S1[ids].sum(0) / cnt
        v = S2[ids].sum(0) / cnt - m ** 2
        # zero-variance (never traded in this half) scores 0, not -inf
        return np.where(v > 1e-20, m / np.sqrt(np.maximum(v, 1e-20)), 0.0) * np.sqrt(TRADING_DAYS)

    logits, d = [], []
    allb = set(range(n_blocks))
    for is_ids in itertools.combinations(range(n_blocks), n_blocks // 2):
        oos_ids = sorted(allb - set(is_ids))
        is_s, oos_s = sr(list(is_ids)), sr(oos_ids)
        b = int(np.argmax(is_s))
        rank = (oos_s < oos_s[b]).sum() / N + 0.5 / N        # mid-rank in (0,1)
        rank = min(max(rank, 1e-6), 1 - 1e-6)
        logits.append(np.log(rank / (1 - rank)))
        d.append((is_s[b], oos_s[b]))
    logits, d = np.array(logits), np.array(d)
    slope = np.polyfit(d[:, 0], d[:, 1], 1)[0] if len(d) > 2 else np.nan
    return {"PBO": round(float((logits <= 0).mean()), 3),
            "n_combinations": len(logits),
            "IS->OOS Sharpe slope": round(float(slope), 3),
            "mean OOS Sharpe of IS winner": round(float(d[:, 1].mean()), 3)}


# ---------------------------------------------------------------- 4. resampling tests

def stationary_bootstrap(r: pd.Series, n_boot: int = 2000, mean_block: int = 20,
                         seed: int = 0) -> dict:
    """Politis-Romano stationary bootstrap of the Sharpe ratio. Resamples random-
    length blocks (geometric, mean `mean_block` days) so autocorrelation and
    volatility clustering are preserved. Returns a 95% confidence interval."""
    x = r.dropna().to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    out = []
    for chunk in range(0, n_boot, 200):
        b = min(200, n_boot - chunk)
        new = rng.random((b, n)) < 1 / mean_block
        new[:, 0] = True
        bid = np.cumsum(new, axis=1) - 1                      # block id per position
        starts = rng.integers(0, n, size=(b, n))              # candidate start per block id
        pos = np.arange(n)[None, :]
        first = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
        idx = (np.take_along_axis(starts, bid, axis=1) + pos - first) % n
        s = x[idx]
        sd = s.std(axis=1)
        out.append(np.where(sd > 0, s.mean(axis=1) / np.where(sd > 0, sd, 1), 0) * np.sqrt(TRADING_DAYS))
    out = np.concatenate(out)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {"Sharpe": round(M.sharpe(r), 3), "CI 2.5%": round(float(lo), 3),
            "CI 97.5%": round(float(hi), 3), "P(Sharpe<=0)": round(float((out <= 0).mean()), 3)}


def permutation_test(strategy, data: MarketData, params: dict | None = None,
                     n_perm: int = 500, block: int = 20, seed: int = 0, **run_kwargs) -> dict:
    """Monte Carlo permutation test on the signal. Shuffle the strategy's
    positions in blocks (keeping its exposure and holding-period structure but
    destroying its timing) and re-score. p-value = share of random timings that
    did as well as the real one. Tests 'is the TIMING skilful?'"""
    params = params or {}
    target = strategy(data, **params)
    if isinstance(target, pd.Series):
        target = target.to_frame(data.close.columns[0])
    real = M.sharpe(run(data, target, **run_kwargs).excess_returns)
    rng = np.random.default_rng(seed)
    n = len(target)
    starts = np.arange(0, n, block)
    T = target.reindex(data.index).ffill().fillna(0.0).to_numpy()
    rets = data.returns.fillna(0.0).to_numpy()
    def _gross_sharpe(W):
        held = np.vstack([np.zeros((1, W.shape[1])), W[:-1]])
        pr = (held * rets).sum(axis=1)
        return pr.mean() / pr.std() * np.sqrt(TRADING_DAYS) if pr.std() > 0 else 0.0

    real_gross = _gross_sharpe(T)
    null = np.empty(n_perm)
    for i in range(n_perm):
        order = rng.permutation(len(starts))
        Tp = np.concatenate([T[s:s + block] for s in starts[order]])[:n]
        null[i] = _gross_sharpe(Tp)
    return {"Sharpe (net)": round(real, 3), "Sharpe (gross)": round(real_gross, 3),
            "null mean": round(float(null.mean()), 3),
            "null 95th pct": round(float(np.percentile(null, 95)), 3),
            "p-value": round(float((null >= real_gross).mean()), 4)}


# ---------------------------------------------------------------- 5. robustness

def parameter_sensitivity(trials: pd.DataFrame) -> pd.DataFrame:
    """Sharpe for every variant. A robust edge is a plateau, not a spike:
    neighbouring parameters should perform similarly."""
    s = trials.apply(M.sharpe).rename("Sharpe")
    c = trials.apply(M.cagr).rename("CAGR")
    d = trials.apply(M.max_drawdown).rename("Max DD")
    return pd.concat([s, c, d], axis=1).sort_values("Sharpe", ascending=False).round(3)


def cost_stress(strategy, data: MarketData, params: dict | None = None,
                multipliers=(0, 1, 2, 3, 5), base: CostModel | None = None, **run_kwargs) -> pd.DataFrame:
    """Re-run at 0x..5x the cost assumptions. If the edge disappears at 2x,
    it probably won't survive real execution."""
    base = base or CostModel()
    params = params or {}
    target = strategy(data, **params)
    rows = {}
    for m in multipliers:
        r = run(data, target, costs=base.scaled(m), **run_kwargs).excess_returns
        rows[f"{m}x costs"] = {"Sharpe": M.sharpe(r), "CAGR": M.cagr(r)}
    return pd.DataFrame(rows).T.round(3)


def delay_test(strategy, data: MarketData, params: dict | None = None,
               lags=(1, 2, 3, 5), **run_kwargs) -> pd.DataFrame:
    """Execute 1, 2, 3, 5 days late. Edges that vanish with a 1-day delay are
    fragile (or secretly using information that isn't tradable in time)."""
    params = params or {}
    target = strategy(data, **params)
    rows = {}
    for L in lags:
        r = run(data, target, lag=L, **run_kwargs).excess_returns
        rows[f"lag {L}"] = {"Sharpe": M.sharpe(r), "CAGR": M.cagr(r)}
    return pd.DataFrame(rows).T.round(3)


def regime_breakdown(r: pd.Series, market: pd.Series, market_returns: pd.Series) -> pd.DataFrame:
    """Performance by year and by market regime (bull/bear by 200d SMA,
    high/low vol by rolling 60d vol vs its median). Regimes use only past data."""
    r = r.dropna()
    trend = (market > market.rolling(200).mean()).shift(1).reindex(r.index)
    vol = market_returns.rolling(60).std().shift(1)
    hv = (vol > vol.expanding().median()).reindex(r.index)
    rows = {}
    for label, mask in [("Bull (mkt > 200d)", trend == True), ("Bear (mkt < 200d)", trend == False),
                        ("High vol", hv == True), ("Low vol", hv == False)]:
        rr = r[mask.fillna(False)]
        if len(rr) > 20:
            rows[label] = {"Sharpe": M.sharpe(rr), "Ann. return": rr.mean() * TRADING_DAYS,
                           "Days": len(rr)}
    for y, rr in r.groupby(r.index.year):
        rows[str(y)] = {"Sharpe": M.sharpe(rr), "Ann. return": (1 + rr).prod() - 1, "Days": len(rr)}
    return pd.DataFrame(rows).T.round(3)


def rolling_sharpe(r: pd.Series, window: int = 252) -> pd.Series:
    return r.rolling(window).mean() / r.rolling(window).std() * np.sqrt(TRADING_DAYS)
