"""Performance and statistical-significance metrics. Inputs are daily simple returns."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252
EULER_GAMMA = 0.5772156649


# ---------- basic performance ----------

def cagr(r: pd.Series) -> float:
    r = r.dropna()
    if len(r) == 0:
        return np.nan
    growth = (1 + r).prod()
    return float(growth ** (TRADING_DAYS / len(r)) - 1) if growth > 0 else -1.0


def ann_vol(r: pd.Series) -> float:
    return float(r.std() * np.sqrt(TRADING_DAYS))


def sharpe(r: pd.Series, rf_daily: float | pd.Series = 0.0) -> float:
    ex = (r - rf_daily).dropna()
    sd = ex.std()
    return float(ex.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else np.nan


def sortino(r: pd.Series) -> float:
    dd = np.sqrt((np.minimum(r, 0) ** 2).mean())
    return float(r.mean() / dd * np.sqrt(TRADING_DAYS)) if dd > 0 else np.nan


def drawdown_series(r: pd.Series) -> pd.Series:
    eq = (1 + r).cumprod()
    return eq / eq.cummax() - 1


def max_drawdown(r: pd.Series) -> float:
    return float(drawdown_series(r).min())


def max_drawdown_duration(r: pd.Series) -> int:
    """Longest stretch (trading days) spent below a previous equity high."""
    under = drawdown_series(r) < 0
    longest = cur = 0
    for u in under:
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    return int(longest)


def calmar(r: pd.Series) -> float:
    mdd = max_drawdown(r)
    return cagr(r) / abs(mdd) if mdd < 0 else np.nan


def var_cvar(r: pd.Series, q: float = 0.05) -> tuple[float, float]:
    """Historical daily VaR and CVaR (expected shortfall) at level q."""
    var = float(np.quantile(r.dropna(), q))
    cvar = float(r[r <= var].mean())
    return var, cvar


def hit_rate(r: pd.Series) -> float:
    active = r[r != 0]
    return float((active > 0).mean()) if len(active) else np.nan


def profit_factor(r: pd.Series) -> float:
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    return float(gains / losses) if losses > 0 else np.nan


# ---------- statistical significance ----------

def probabilistic_sharpe(r: pd.Series, sr_benchmark: float = 0.0) -> float:
    """PSR (Bailey & Lopez de Prado, 2012): probability the true Sharpe exceeds
    sr_benchmark (annualised), adjusting for sample length, skew and fat tails."""
    r = r.dropna()
    n = len(r)
    if n < 30 or r.std() == 0:
        return np.nan
    sr = r.mean() / r.std()                           # per-period
    sr_b = sr_benchmark / np.sqrt(TRADING_DAYS)
    g3 = stats.skew(r)
    g4 = stats.kurtosis(r, fisher=False)
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf((sr - sr_b) * np.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected maximum Sharpe (per-period) among n_trials *unskilled* strategies
    whose Sharpe estimates have variance sr_variance (False Strategy Theorem)."""
    if n_trials <= 1:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * np.e))
    return float(np.sqrt(sr_variance) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(r: pd.Series, n_trials: int, trial_sharpes: list[float] | None = None) -> float:
    """DSR (Bailey & Lopez de Prado, 2014): PSR measured against the Sharpe you'd
    expect from the best of n_trials pure-luck strategies.

    trial_sharpes : annualised Sharpes of all variants you tried. If omitted, the
                    variance of a Sharpe estimate under the null (~1/n) is used.
    """
    r = r.dropna()
    n = len(r)
    if trial_sharpes is not None and len(trial_sharpes) > 1:
        var = np.var(np.asarray(trial_sharpes) / np.sqrt(TRADING_DAYS), ddof=1)
    else:
        var = 1.0 / n
    sr0 = expected_max_sharpe(n_trials, var) * np.sqrt(TRADING_DAYS)
    return probabilistic_sharpe(r, sr_benchmark=sr0)


def mean_tstat_hac(r: pd.Series, lags: int | None = None) -> float:
    """t-stat of mean return with Newey-West (HAC) standard errors —
    robust to autocorrelation from overlapping/held positions."""
    x = r.dropna().to_numpy()
    n = len(x)
    if n < 10:
        return np.nan
    lags = lags if lags is not None else int(4 * (n / 100) ** (2 / 9))
    e = x - x.mean()
    s = e @ e / n
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        s += 2 * w * (e[L:] @ e[:-L]) / n
    se = np.sqrt(s / n)
    return float(x.mean() / se) if se > 0 else np.nan


def alpha_beta(r: pd.Series, factors: pd.DataFrame | pd.Series, lags: int = 5) -> pd.DataFrame:
    """OLS of strategy returns on factor returns (market, or Fama-French factors)
    with Newey-West t-stats. Alpha is annualised. Answers: is this real alpha or
    just leveraged beta / a known factor in disguise?"""
    if isinstance(factors, pd.Series):
        factors = factors.to_frame("market")
    df = pd.concat([r.rename("y"), factors], axis=1).dropna()
    y = df["y"].to_numpy()
    X = np.column_stack([np.ones(len(df)), df.drop(columns="y").to_numpy()])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * resid[:, None]).T @ (X * resid[:, None]) / n
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = (X[L:] * resid[L:, None]).T @ (X[:-L] * resid[:-L, None]) / n
        S += w * (G + G.T)
    cov = n * XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(cov))
    names = ["alpha"] + list(df.columns.drop("y"))
    out = pd.DataFrame({"coef": beta, "t-stat": beta / se}, index=names)
    out.loc["alpha", "coef"] *= TRADING_DAYS
    r2 = 1 - resid.var() / y.var() if y.var() > 0 else np.nan
    out.attrs["r2"] = r2
    return out


# ---------- summary ----------

def summary(r: pd.Series, n_trials: int = 1, trial_sharpes: list[float] | None = None) -> dict:
    r = r.dropna()
    var, cvar = var_cvar(r) if len(r) > 20 else (np.nan, np.nan)
    out = {
        "CAGR": cagr(r),
        "Ann. vol": ann_vol(r),
        "Sharpe": sharpe(r),
        "Sortino": sortino(r),
        "Max DD": max_drawdown(r),
        "Max DD days": max_drawdown_duration(r),
        "Calmar": calmar(r),
        "Skew": float(stats.skew(r)) if len(r) > 2 else np.nan,
        "Excess kurt": float(stats.kurtosis(r)) if len(r) > 3 else np.nan,
        "VaR 95% (1d)": var,
        "CVaR 95% (1d)": cvar,
        "Hit rate": hit_rate(r),
        "Profit factor": profit_factor(r),
        "t-stat (HAC)": mean_tstat_hac(r),
        "PSR (SR>0)": probabilistic_sharpe(r),
        "DSR": deflated_sharpe(r, n_trials, trial_sharpes) if n_trials > 1 else np.nan,
        "Years": len(r) / TRADING_DAYS,
    }
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}
