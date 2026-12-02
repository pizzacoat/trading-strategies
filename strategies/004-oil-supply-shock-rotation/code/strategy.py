"""
004 — Oil supply-shock country rotation (beta-hedged).

Hypothesis: investors underreact to oil shocks (Driesprong, Jacobsen & Maat,
2008). Trade only SUPPLY-driven oil moves (oil moves, copper doesn't confirm)
and express them market-neutral: long oil exporters / short oil importers when
oil jumps, the reverse when it falls.

Tradeable : EWC, NORW (exporters) · INDA, EWJ, EWY (importers)
Signals   : CL=F (WTI), HG=F (copper), ACWI (world equities, for beta only)

Run from anywhere:
    python strategies/004-oil-supply-shock-rotation/code/strategy.py
This reproduces every number in the README: results/report.md, equity.png,
monthly.png, ablations.csv, sanity_checks.csv and country_weights.csv.

Timing: every weight is computed from data up to and including the close of
day t. lab.run() executes it at t+1, so no signal can earn the return of the
day it was computed on. A truncation test in __main__ checks this.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True                      # don't drop __pycache__ into lab/
STRAT_DIR = Path(__file__).resolve().parents[1]     # strategies/004-.../
ROOT = STRAT_DIR.parents[1]                         # repo root
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

import lab
import lab.data
from lab import metrics as M

# Keep this strategy's price cache inside its own folder (lab's default is <root>/data/cache).
lab.data.CACHE_DIR = STRAT_DIR / "data" / "cache"
RESULTS = STRAT_DIR / "results"

# ---------------------------------------------------------------- configuration
EXPORTERS = ["EWC", "NORW"]
IMPORTERS = ["INDA", "EWJ", "EWY"]
TRADED = EXPORTERS + IMPORTERS
OIL, COPPER, WORLD = "CL=F", "HG=F", "ACWI"
SIGNALS = [OIL, COPPER, WORLD]

END = "2026-11-27"           # last complete week before the test date (pinned for reproducibility)
OOS_START = "2021-01-01"     # holdout, fixed before any testing
Z_WEEKS = 156                # 3 years of weekly observations for the z-score std
VOL_WIN = 60                 # days, inverse-vol weights
BETA_WIN = 60                # days, leg beta vs ACWI
CAP = 0.50                   # max weight of one country inside its leg
BETA_FLOOR = 0.10            # guard against division by ~0 if a leg beta collapses

COSTS = lab.CostModel(commission_bps=0.5, half_spread_bps=3.0, impact_k=0.7,
                      borrow_bps_annual=100, financing_spread_bps_annual=50)
PARAM_GRID = {"L": [1, 2, 4], "z_thresh": [1.5, 2.0], "H": [2, 4, 8], "copper_max": [0.0, 0.5]}
EXTRA_TRIALS = 3             # the three ablations below


@dataclass
class OilData(lab.MarketData):
    """lab.MarketData for the 5 tradeable ETFs, plus signal-only series.
    `close` holds only tradeable tickers, so the engine can never trade CL=F/HG=F/ACWI."""
    signals: pd.DataFrame | None = None   # CL=F, HG=F, ACWI closes on the ETF calendar


# ---------------------------------------------------------------- data
def load_data(end: str = END) -> tuple[OilData, dict]:
    """Load prices, start at the first date every ticker has data, clean CL=F."""
    trade = lab.load_market_data(TRADED, start="2005-01-01", end=end, rf=False)
    # rf=False: see LAB_ISSUES.md. Idle cash earning T-bills inflates lab's (non-excess) Sharpe.
    sig = lab.load_prices(SIGNALS, start="2005-01-01", end=end)

    start = max(trade.close[t].first_valid_index() for t in TRADED)
    start = max([start] + [sig[t].first_valid_index() for t in SIGNALS])

    # CL=F settled at -$37.63 on 2020-04-20 (expiry squeeze). A negative price
    # breaks returns, so carry the last positive price forward on those days.
    bad_oil = sig.index[sig[OIL] <= 0]
    sig[OIL] = sig[OIL].where(sig[OIL] > 0).ffill()

    idx = trade.close.loc[start:].index
    # Futures trade on a slightly different calendar: align to ETF days, carrying
    # the last known value forward (never backward).
    sig = sig.reindex(sig.index.union(idx)).ffill().reindex(idx)

    s = lambda df: df.loc[start:] if df is not None else None
    data = OilData(close=s(trade.close), open=s(trade.open), high=s(trade.high),
                   low=s(trade.low), volume=s(trade.volume), rf_annual=None, signals=sig)
    notes = {"start": idx[0].date(), "end": idx[-1].date(), "days": len(idx),
             "cl_nonpositive_days_ffilled": [d.date() for d in bad_oil]}
    return data, notes


def truncate(data: OilData, end) -> OilData:
    """Copy of the data cut at `end` (for the look-ahead test)."""
    s = lambda df: df.loc[:end] if df is not None else None
    return OilData(close=s(data.close), open=s(data.open), high=s(data.high), low=s(data.low),
                   volume=s(data.volume), rf_annual=None, signals=s(data.signals))


# ---------------------------------------------------------------- building blocks
def decision_days(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each Friday-ending week (Thursday if Friday is a holiday).
    A final week that isn't complete yet is dropped: we can't know it's the last day."""
    s = pd.Series(index, index=index)
    last = s.groupby(index.to_period("W-FRI")).max()
    if len(last) and last.iloc[-1].weekday() != 4:
        last = last.iloc[:-1]
    return pd.DatetimeIndex(last.values)


def weekly_z(px_weekly: pd.Series, L: int) -> pd.Series:
    """L-week return divided by the std of L-week returns over the previous
    3 years. shift(1): the std excludes the current week, so a shock can't
    shrink its own z-score."""
    ret = px_weekly / px_weekly.shift(L) - 1
    sd = ret.rolling(Z_WEEKS, min_periods=Z_WEEKS).std().shift(1)
    return ret / sd


def cap_weights(W: np.ndarray, cap: float) -> tuple[np.ndarray, np.ndarray]:
    """Cap each row's weights at `cap`, redistributing the excess proportionally
    to the uncapped names (repeat until nothing exceeds the cap).
    Returns (capped weights, bool per row: was the cap binding)."""
    W = W.copy()
    hit = np.zeros(len(W), dtype=bool)
    fixed = np.zeros_like(W, dtype=bool)
    for _ in range(W.shape[1]):
        over = np.nan_to_num(W, nan=0.0) > cap + 1e-12
        if not over.any():
            break
        hit |= over.any(axis=1)
        excess = np.where(over, W - cap, 0.0).sum(axis=1, keepdims=True)
        fixed |= over
        W = np.where(over, cap, W)
        free = ~fixed
        base = np.where(free, W, 0.0).sum(axis=1, keepdims=True)
        W = W + np.where(free, W / np.where(base > 0, base, 1.0) * excess, 0.0)
    return W, hit


def leg_weights(rets: pd.DataFrame, tickers: list[str], inv_vol: bool) -> tuple[pd.DataFrame, pd.Series]:
    """Within-leg weights summing to 1: inverse 60-day vol (data up to t), capped at 50%."""
    if inv_vol:
        raw = 1.0 / rets[tickers].rolling(VOL_WIN, min_periods=VOL_WIN).std()
    else:
        raw = pd.DataFrame(1.0, index=rets.index, columns=tickers)
    w = raw.div(raw.sum(axis=1), axis=0)
    capped, hit = cap_weights(w.to_numpy(), CAP)
    w = pd.DataFrame(capped, index=w.index, columns=tickers)
    return w, pd.Series(hit, index=w.index)


def rolling_beta(r: pd.Series, mkt: pd.Series, win: int = BETA_WIN) -> pd.Series:
    """Rolling OLS beta of r on mkt using the `win` days ending at t."""
    cov = r.rolling(win, min_periods=win).cov(mkt)
    return cov / mkt.rolling(win, min_periods=win).var()


# ---------------------------------------------------------------- strategy
def build(data: OilData, L: int, z_thresh: float, H: int, copper_max: float,
          hedge: bool = True, copper_filter: bool = True, inv_vol: bool = True) -> dict:
    """Everything the strategy computes, for the signal and the sanity checks."""
    rets = data.returns
    sig = data.signals

    # 1-3. Weekly z-scores on Friday closes, shock & supply/demand classification
    days = decision_days(data.index)
    oil_z = weekly_z(sig[OIL].loc[days], L)
    cu_z = weekly_z(sig[COPPER].loc[days], L)
    shock = oil_z.abs() > z_thresh                       # NaN z (warm-up) -> False
    confirms = cu_z * np.sign(oil_z) >= copper_max       # copper moved with oil -> demand
    supply = shock & ~confirms & cu_z.notna()
    demand = shock & ~supply
    trigger = shock & cu_z.notna() if not copper_filter else supply

    # 4-5. Direction, held for H weeks; a new trigger resets direction and clock.
    state, direction, left = [], 0.0, 0
    for d in days:
        if trigger[d]:
            direction, left = float(np.sign(oil_z[d])), H
        if left > 0:
            state.append(direction); left -= 1
        else:
            state.append(0.0)
    weekly_pos = pd.Series(state, index=days)
    pos = weekly_pos.reindex(data.index).ffill().fillna(0.0)   # target from decision day on

    # Within-leg weights, recomputed daily
    w_exp, hit_exp = leg_weights(rets, EXPORTERS, inv_vol)
    w_imp, hit_imp = leg_weights(rets, IMPORTERS, inv_vol)

    # Leg betas vs ACWI: leg return on day t uses weights known at t-1
    mkt = sig[WORLD].pct_change()
    leg_exp = (w_exp.shift(1) * rets[EXPORTERS]).sum(axis=1, min_count=len(EXPORTERS))
    leg_imp = (w_imp.shift(1) * rets[IMPORTERS]).sum(axis=1, min_count=len(IMPORTERS))
    b_exp, b_imp = rolling_beta(leg_exp, mkt), rolling_beta(leg_imp, mkt)

    # Beta-neutral leg sizing: g_long*b_long = g_short*b_short and g_long + g_short = 1.
    # The solution doesn't depend on which leg is long: g_exp = b_imp/(b_exp+b_imp).
    if hedge:
        be, bi = b_exp.clip(lower=BETA_FLOOR), b_imp.clip(lower=BETA_FLOOR)
        g_exp, g_imp = bi / (be + bi), be / (be + bi)
    else:
        g_exp = g_imp = pd.Series(0.5, index=data.index)

    weights = pd.concat([w_exp.mul(g_exp * pos, axis=0),
                         w_imp.mul(-g_imp * pos, axis=0)], axis=1)[TRADED].fillna(0.0)

    return {"weights": weights, "pos": pos, "days": days, "oil_z": oil_z, "cu_z": cu_z,
            "shock": shock, "supply": supply, "demand": demand, "trigger": trigger,
            "w_exp": w_exp, "w_imp": w_imp, "hit_exp": hit_exp, "hit_imp": hit_imp,
            "b_exp": b_exp, "b_imp": b_imp, "g_exp": g_exp, "g_imp": g_imp,
            "beta_floor_hits": int(((b_exp < BETA_FLOOR) | (b_imp < BETA_FLOOR))[pos != 0].sum())}


def signal(data: OilData, L: int, z_thresh: float, H: int, copper_max: float,
           hedge: bool = True, copper_filter: bool = True, inv_vol: bool = True) -> pd.DataFrame:
    """Daily target weights (fraction of capital) for EWC, NORW, INDA, EWJ, EWY.
    Gross exposure is 1.0 while in a position and 0 otherwise."""
    return build(data, L, z_thresh, H, copper_max, hedge, copper_filter, inv_vol)["weights"]


# ---------------------------------------------------------------- reporting helpers
def realised_beta(r: pd.Series, mkt: pd.Series) -> float:
    df = pd.concat([r, mkt], axis=1).dropna()
    return float(np.polyfit(df.iloc[:, 1], df.iloc[:, 0], 1)[0]) if len(df) > 20 else np.nan


def stats_block(res, mkt: pd.Series, held: pd.Series, label: str) -> dict:
    r = res.returns
    return {f"{label} Sharpe": M.sharpe(r), f"{label} HAC t": M.mean_tstat_hac(r),
            f"{label} CAGR": M.cagr(r), f"{label} vol": M.ann_vol(r),
            f"{label} max DD": M.max_drawdown(r),
            f"{label} % days in position": float(held.mean()),
            f"{label} beta to ACWI (in-position days)": realised_beta(r[held], mkt[held])}


def pbo_flat_as_zero(trials: pd.DataFrame, n_blocks: int = 16) -> dict:
    """Workaround for LAB_ISSUES.md #2: same CSCV as lab.validation.pbo, except
    a variant with zero variance over a half-sample (it never traded) scores
    Sharpe 0 instead of -inf. Diagnostic only; it does not change the strategy."""
    import itertools
    X = trials.fillna(0.0).to_numpy()
    n, N = X.shape
    edges = np.linspace(0, n, n_blocks + 1).astype(int)
    blocks = list(zip(edges[:-1], edges[1:]))
    S1 = np.array([X[lo:hi].sum(0) for lo, hi in blocks])
    S2 = np.array([(X[lo:hi] ** 2).sum(0) for lo, hi in blocks])
    C = np.array([hi - lo for lo, hi in blocks], dtype=float)

    def sr(ids):
        cnt = C[ids].sum(); m = S1[ids].sum(0) / cnt
        v = S2[ids].sum(0) / cnt - m ** 2
        return np.where(v > 1e-18, m / np.sqrt(np.maximum(v, 1e-18)), 0.0) * np.sqrt(252)

    logits, d = [], []
    for is_ids in itertools.combinations(range(n_blocks), n_blocks // 2):
        oos_ids = sorted(set(range(n_blocks)) - set(is_ids))
        is_s, oos_s = sr(list(is_ids)), sr(oos_ids)
        b = int(np.argmax(is_s))
        rank = min(max((oos_s < oos_s[b]).sum() / N + 0.5 / N, 1e-6), 1 - 1e-6)
        logits.append(np.log(rank / (1 - rank)))
        d.append((is_s[b], oos_s[b]))
    d = np.array(d)
    return {"PBO": round(float((np.array(logits) <= 0).mean()), 3),
            "IS->OOS Sharpe slope": round(float(np.polyfit(d[:, 0], d[:, 1], 1)[0]), 3),
            "mean OOS Sharpe of IS winner": round(float(d[:, 1].mean()), 3)}


def main():
    pd.set_option("display.width", 160)
    data, notes = load_data()
    mkt = data.signals[WORLD].pct_change().rename("ACWI")
    oil_r = data.signals[OIL].pct_change().rename("WTI")
    factors = pd.concat([mkt, oil_r], axis=1)
    print("Data:", notes)

    # ---- full validation pipeline (selection on pre-holdout data only)
    out = lab.tearsheet.full_report(
        signal, data, PARAM_GRID, out_dir=str(RESULTS), oos_start=OOS_START,
        benchmark=mkt, factors=factors, costs=COSTS, extra_trials=EXTRA_TRIALS,
        title="004 Oil supply-shock country rotation (beta-hedged)")
    best = out["best_params"]
    print("\nSelected params:", best)
    print("Checks:", {k: bool(v) for k, v in out["checks"].items()})
    print(out["headline"].to_string())

    # ---- ablations with the selected params
    variants = {
        "Baseline (copper filter, beta hedge, inverse vol)": {},
        "a) No copper filter (every oil shock)": {"copper_filter": False},
        "b) No beta hedge (dollar-neutral)": {"hedge": False},
        "c) Equal weights within legs": {"inv_vol": False},
    }
    rows, builds = {}, {}
    for name, flags in variants.items():
        b = build(data, **best, **flags)
        builds[name] = b
        res = lab.run(data, b["weights"], costs=COSTS, benchmark=mkt)
        held = (res.weights.abs().sum(axis=1) > 0)
        row = {}
        for lbl, s, e in [("IS", None, OOS_START), ("OOS", OOS_START, None)]:
            sl = res.slice(s, e)
            row.update(stats_block(sl, mkt.loc[s:e], held.loc[s:e], lbl))
        for lbl, m in [("IS", b["days"] < pd.Timestamp(OOS_START)), ("OOS", b["days"] >= pd.Timestamp(OOS_START))]:
            row[f"{lbl} signal weeks (open or reset a position)"] = int((b["trigger"] & m).sum())
        rows[name] = row
    abl = pd.DataFrame(rows).T
    abl.to_csv(RESULTS / "ablations.csv", float_format="%.4f")
    print("\nAblations:\n", abl.round(3).T.to_string())

    # ---- sanity checks
    base = builds["Baseline (copper filter, beta hedge, inverse vol)"]
    unh = builds["b) No beta hedge (dollar-neutral)"]
    res_b = lab.run(data, base["weights"], costs=COSTS, benchmark=mkt)
    res_u = lab.run(data, unh["weights"], costs=COSTS, benchmark=mkt)
    held = res_b.weights.abs().sum(axis=1) > 0
    held_u = res_u.weights.abs().sum(axis=1) > 0
    valid = base["oil_z"].notna() & base["cu_z"].notna()
    oos_w = base["days"] >= pd.Timestamp(OOS_START)

    sanity = {}
    for lbl, m in [("full", valid), ("in-sample", valid & ~oos_w), ("holdout", valid & oos_w)]:
        sanity[f"Weeks with valid z-scores ({lbl})"] = int(m.sum())
        sanity[f"Shock weeks ({lbl})"] = int((base["shock"] & m).sum())
        sanity[f"  supply shocks ({lbl})"] = int((base["supply"] & m).sum())
        sanity[f"  demand shocks ({lbl})"] = int((base["demand"] & m).sum())
        sanity[f"  supply, oil up / oil down ({lbl})"] = (
            f"{int((base['supply'] & m & (base['oil_z'] > 0)).sum())} / "
            f"{int((base['supply'] & m & (base['oil_z'] < 0)).sum())}")
    sanity["First week with a valid z-score"] = base["oil_z"].first_valid_index().date()
    for lbl, s, e in [("full", None, None), ("in-sample", None, OOS_START), ("holdout", OOS_START, None)]:
        sanity[f"% days in a position ({lbl})"] = round(float(held.loc[s:e].mean()), 4)
    for lbl, s, e in [("full", None, None), ("holdout", OOS_START, None)]:
        r_b, r_u = res_b.returns.loc[s:e], res_u.returns.loc[s:e]
        h_b, h_u = held.loc[s:e], held_u.loc[s:e]
        sanity[f"Realised beta to ACWI, hedged, in-position days ({lbl})"] = round(realised_beta(r_b[h_b], mkt.loc[s:e][h_b]), 3)
        sanity[f"Realised beta to ACWI, unhedged, in-position days ({lbl})"] = round(realised_beta(r_u[h_u], mkt.loc[s:e][h_u]), 3)
        sanity[f"Realised beta to ACWI, hedged, all days ({lbl})"] = round(realised_beta(r_b, mkt.loc[s:e]), 3)
    # ex-ante portfolio beta from the leg betas the hedge used
    exp_beta = (base["pos"] * (base["g_exp"] * base["b_exp"] - base["g_imp"] * base["b_imp"]))[base["pos"] != 0]
    sanity["Ex-ante portfolio beta, hedged (mean |beta|, in position)"] = round(float(exp_beta.abs().mean()), 4)
    sanity["Average exporter leg gross weight when hedged (in position)"] = round(float(base["g_exp"][base["pos"] != 0].mean()), 3)
    sanity["Leg beta below floor (days in position)"] = base["beta_floor_hits"]
    in_pos = base["pos"] != 0
    sanity["50% cap binding, exporter leg (% of in-position days)"] = round(float(base["hit_exp"][in_pos].mean()), 4)
    sanity["50% cap binding, importer leg (% of in-position days)"] = round(float(base["hit_imp"][in_pos].mean()), 4)
    sanity["50% cap binding, importer leg (% of all days)"] = round(float(base["hit_imp"].loc[base["w_imp"].dropna().index].mean()), 4)

    # look-ahead test: cut the data at several dates, recompute, compare weights up to the cut
    max_diff = 0.0
    for cut in ["2016-06-15", "2018-11-21", "2020-04-22", "2022-03-09", "2025-08-13"]:
        for flags in variants.values():
            w_cut = signal(truncate(data, cut), **best, **flags)
            w_full = signal(data, **best, **flags).loc[:cut]
            max_diff = max(max_diff, float((w_cut - w_full).abs().to_numpy().max()))
    sanity["Look-ahead test: max |weight diff| full vs truncated data (5 cut dates x 4 variants)"] = max_diff
    sanity["Look-ahead test passed"] = bool(max_diff < 1e-10)
    sanity["Execution lag (lab.run)"] = "weights at close t, filled at close t+1"

    # Where do trading costs come from? (diagnostic only, never used for selection)
    no_imp = lab.run(data, base["weights"], benchmark=mkt,
                     costs=lab.CostModel(COSTS.commission_bps, COSTS.half_spread_bps, 0.0,
                                         COSTS.borrow_bps_annual, COSTS.financing_spread_bps_annual))
    sanity["Total gross P&L, full period (sum of daily returns)"] = round(float(res_b.gross_returns.sum()), 4)
    sanity["Total trading costs, full period"] = round(float(res_b.trading_costs.sum()), 4)
    sanity["  of which commission + spread"] = round(float(no_imp.trading_costs.sum()), 4)
    sanity["  of which square-root impact"] = round(float(res_b.trading_costs.sum() - no_imp.trading_costs.sum()), 4)
    adv = data.adv_notional()
    for t in TRADED:
        sanity[f"Median 20d ADV $M, {t} (holdout)"] = round(float(adv[t].loc[OOS_START:].median() / 1e6), 2)
    sanity["Holdout Sharpe with impact_k = 0 (diagnostic)"] = round(M.sharpe(no_imp.returns.loc[OOS_START:]), 3)

    # PBO re-scored with flat variants = Sharpe 0 (LAB_ISSUES.md #2), pre-holdout trials only
    trials = lab.validation.trial_returns(signal, data, PARAM_GRID, costs=COSTS, benchmark=mkt)
    pre = trials.loc[:OOS_START].iloc[:-1]                  # same slice full_report uses
    for k, v in pbo_flat_as_zero(pre).items():
        sanity[f"PBO diagnostic, flat = Sharpe 0: {k}"] = v
    sanity["Grid variants with positive in-sample Sharpe"] = f"{int((pre.apply(M.sharpe) > 0).sum())} / {pre.shape[1]}"
    sanity["CL=F non-positive days forward-filled"] = ", ".join(map(str, notes["cl_nonpositive_days_ffilled"]))

    # every shock week the selected params saw, with its classification and the P&L of the trade it opened
    sw = pd.DataFrame({"oil_z": base["oil_z"], "copper_z": base["cu_z"],
                       "type": np.where(base["supply"], "supply", "demand")})[base["shock"]]
    # trade id increments on each trigger's decision day; the position set at close t earns day t+1
    trade_id = base["trigger"].astype(int).reindex(data.index).fillna(0).cumsum()
    held_mask = base["pos"].shift(1).fillna(0) != 0
    pnl = res_b.gross_returns[held_mask].groupby(trade_id.shift(1)[held_mask]).sum()
    net = res_b.returns[held_mask].groupby(trade_id.shift(1)[held_mask]).sum()
    sw["trade gross P&L"] = [pnl.get(trade_id[d], np.nan) if t == "supply" else np.nan
                             for d, t in zip(sw.index, sw["type"])]
    sw["trade net P&L"] = [net.get(trade_id[d], np.nan) if t == "supply" else np.nan
                           for d, t in zip(sw.index, sw["type"])]
    print("\nShock weeks (selected params):\n", sw.round(3).to_string())

    sc = pd.Series(sanity, name="value")
    sc.to_csv(RESULTS / "sanity_checks.csv", header=True, index_label="check")
    print("\nSanity checks:\n", sc.to_string())

    # country weights within their leg
    cw = {}
    for leg, w, hit in [("exporter", base["w_exp"], base["hit_exp"]), ("importer", base["w_imp"], base["hit_imp"])]:
        eq = builds["c) Equal weights within legs"]["w_exp" if leg == "exporter" else "w_imp"]
        for t in w.columns:
            cw[t] = {"leg": leg,
                     "avg weight in leg (in position)": w[t][in_pos].mean(),
                     "avg weight in leg (in position, holdout)": w[t][in_pos].loc[OOS_START:].mean(),
                     "avg weight in leg (all days)": w[t].mean(),
                     "min": w[t].min(), "max": w[t].max(),
                     "% days at 50% cap (in position)": float((w[t][in_pos] >= CAP - 1e-9).mean()),
                     "equal-weight ablation": eq[t].mean(),
                     "avg portfolio weight |w| (in position)": base["weights"][t][in_pos].abs().mean()}
    cw = pd.DataFrame(cw).T
    cw.to_csv(RESULTS / "country_weights.csv", float_format="%.4f", index_label="ticker")
    print("\nCountry weights:\n", cw.to_string())


if __name__ == "__main__":
    main()
