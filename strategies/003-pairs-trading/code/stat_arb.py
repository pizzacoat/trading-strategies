"""
Statistical-arbitrage pairs trading on S&P 500 stocks with a strict out-of-sample split.

Formation (2015-2019): within-GICS-sector Engle-Granger tests, top 50 pairs by p-value,
                       OLS hedge ratio of A on B.
Test (2020-2024):      trade only. Each quarter, re-test cointegration on the trailing 252
                       days; drop pairs with p > 0.10, refresh the hedge ratio for the rest.
                       No new pairs are ever added.

Signals on day t's close, fills at day t+1's open. Costs: 0.1% commission + 0.05% slippage
per leg per trade, 0.5%/yr borrow on the short leg (charged daily).
"""

import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from data import load_constituents, load_prices

warnings.filterwarnings("ignore")

DATA_START, DATA_END = "2015-01-01", "2025-01-01"  # yfinance end is exclusive
FORM_END = "2019-12-31"
TEST_START = "2020-01-01"
MIN_YEARS = 8
MIN_FORM_OBS = 756  # a pair needs >= 3 years of overlapping formation data to be tested

P_SELECT = 0.05
TOP_N = 50
P_DROP = 0.10
LOOKBACK = 252

ENTRY_Z, EXIT_Z, STOP_Z, REENTRY_Z = 2.0, 0.5, 3.5, 1.5
MAX_OPEN = 20
CAPITAL = 1_000_000.0
# Each pair is allotted 1/20 of equity as gross exposure (half long, half short),
# so 20 open pairs = 100% gross, i.e. no leverage.
LEG_FRACTION = 1.0 / (2 * MAX_OPEN)

COMMISSION = 0.001
SLIPPAGE = 0.0005
BORROW_RATE = 0.005

OUT_DIR = "results"
COINT_CACHE = os.path.join("cache", "coint_formation.csv")


# ----------------------------------------------------------------------------- formation

_FORM = None


def _init_worker(form):
    global _FORM
    _FORM = form


def _coint_pair(pair):
    a, b = pair
    d = _FORM[[a, b]].dropna()
    if len(d) < MIN_FORM_OBS:
        return a, b, np.nan, len(d)
    _, p, _ = coint(d[a].values, d[b].values)
    return a, b, p, len(d)


def fit_hedge(ya, yb):
    """OLS of A on B with intercept. Returns hedge ratio and spread mean/std."""
    X = np.column_stack([np.ones(len(yb)), yb])
    h = np.linalg.lstsq(X, ya, rcond=None)[0][1]
    spread = ya - h * yb
    return h, spread.mean(), spread.std()


def formation(close, sectors):
    form = close.loc[:FORM_END]
    candidates = []
    for sec, tick in sectors.groupby(sectors):
        candidates += [(a, b) for a, b in combinations(sorted(tick.index), 2)]

    if os.path.exists(COINT_CACHE):
        res = pd.read_csv(COINT_CACHE)
        if set(zip(res["a"], res["b"])) != set(candidates):
            res = None
    else:
        res = None

    if res is None:
        print(f"  running Engle-Granger on {len(candidates):,} within-sector pairs "
              f"({os.cpu_count()} processes)...")
        with ProcessPoolExecutor(initializer=_init_worker, initargs=(form,)) as ex:
            out = list(ex.map(_coint_pair, candidates, chunksize=100))
        res = pd.DataFrame(out, columns=["a", "b", "pvalue", "n_obs"])
        res.to_csv(COINT_CACHE, index=False)
    else:
        print(f"  loaded cached cointegration results for {len(res):,} pairs")

    res["sector"] = res["a"].map(sectors)
    res = res.dropna(subset=["pvalue"])
    passed = res[res["pvalue"] < P_SELECT].sort_values("pvalue").copy()

    rows = []
    for _, r in passed.iterrows():
        d = form[[r.a, r.b]].dropna()
        h, mu, sd = fit_hedge(d[r.a].values, d[r.b].values)
        if h <= 0:  # not a long/short spread
            continue
        rows.append({"pair": f"{r.a}/{r.b}", "a": r.a, "b": r.b, "sector": r.sector,
                     "pvalue": r.pvalue, "hedge_ratio": h, "spread_mean": mu, "spread_std": sd,
                     "n_obs": int(r.n_obs)})
        if len(rows) == TOP_N:
            break
    selected = pd.DataFrame(rows)

    by_sector = pd.DataFrame({
        "pairs_tested": res.groupby("sector").size(),
        "passed_p<0.05": passed.groupby("sector").size(),
        "selected_top50": selected.groupby("sector").size() if len(selected) else pd.Series(dtype=int),
    }).fillna(0).astype(int)
    by_sector.loc["TOTAL"] = by_sector.sum()
    by_sector["pass_rate_%"] = (by_sector["passed_p<0.05"] / by_sector["pairs_tested"] * 100).round(1)
    return selected, by_sector, len(passed)


# ----------------------------------------------------------------------------- test-period params

def quarterly_params(close_ff, pairs, test_rows, dates):
    """
    For every pair and quarter: re-test cointegration on the trailing LOOKBACK days, refresh the
    hedge ratio, and compute the daily z-score for that quarter (rolling LOOKBACK mean/std of the
    spread under that quarter's hedge ratio). Only data before the quarter's first day is used for
    the re-test; z on day t uses data through day t's close.
    """
    n_pairs, n_rows = len(pairs), len(dates)
    Z = np.full((n_pairs, n_rows), np.nan)
    drop_row = np.full(n_pairs, np.iinfo(np.int64).max)
    quarters = dates[test_rows].to_period("Q")
    q_bounds = []  # (label, start_row, end_row)
    for q in quarters.unique():
        rows = test_rows[quarters == q]
        q_bounds.append((str(q), rows[0], rows[-1]))

    log = []
    for k, p in pairs.iterrows():
        a, b = p.a, p.b
        h = p.hedge_ratio
        for qi, (label, s, e) in enumerate(q_bounds):
            pval = p.pvalue
            if qi > 0:
                win = close_ff.iloc[s - LOOKBACK:s][[a, b]].dropna()
                if len(win) < LOOKBACK * 0.8:
                    pval, status = np.nan, "dropped_no_data"
                else:
                    _, pval, _ = coint(win[a].values, win[b].values)
                    h_new, _, _ = fit_hedge(win[a].values, win[b].values)
                    if pval > P_DROP:
                        status = "dropped_coint"
                    elif h_new <= 0:
                        status = "dropped_neg_hedge"
                    else:
                        status, h = "kept", h_new
                if status != "kept":
                    drop_row[k] = s
                    log.append({"quarter": label, "pair": p.pair, "pvalue": pval, "hedge_ratio": np.nan,
                                "status": status})
                    break
            else:
                status = "formation"
            span = close_ff.iloc[s - LOOKBACK + 1:e + 1]
            spread = span[a] - h * span[b]
            mu = spread.rolling(LOOKBACK, min_periods=int(LOOKBACK * 0.8)).mean()
            sd = spread.rolling(LOOKBACK, min_periods=int(LOOKBACK * 0.8)).std()
            z = ((spread - mu) / sd).iloc[-(e - s + 1):]
            Z[k, s:e + 1] = z.values
            log.append({"quarter": label, "pair": p.pair, "pvalue": pval, "hedge_ratio": h,
                        "spread_mean": spread.iloc[-LOOKBACK - (e - s + 1):-(e - s + 1)].mean()
                        if qi > 0 else p.spread_mean,
                        "status": status})
    return Z, drop_row, q_bounds, pd.DataFrame(log)


# ----------------------------------------------------------------------------- simulation

def leg_cash(shares, price):
    """Cash flow from trading `shares` (+buy / -sell) at `price`, incl. slippage and commission."""
    fill = price * (1 + SLIPPAGE) if shares > 0 else price * (1 - SLIPPAGE)
    value = shares * fill
    return -value - abs(value) * COMMISSION


def simulate(pairs, Z, drop_row, O, C, last_valid, dates, test_rows, q_bounds):
    ia = pairs["a_idx"].values
    ib = pairs["b_idx"].values
    q_start = {s: label for label, s, _ in q_bounds}

    cash = CAPITAL
    open_pos = {}  # k -> position dict
    blocked = set()
    pending_exit = {}  # k -> reason
    pending_entry = []  # (k, side, notional, z)
    trades = []
    equity = pd.Series(np.nan, index=dates[test_rows])
    open_count = pd.Series(0, index=dates[test_rows])
    gross = pd.Series(0.0, index=dates[test_rows])
    quarter_log = []

    def close_pos(k, i, pa, pb, reason, exit_z):
        nonlocal cash
        pos = open_pos.pop(k)
        cf = leg_cash(-pos["sh_a"], pa) + leg_cash(-pos["sh_b"], pb)
        cash += cf
        pnl = pos["cash_flow"] + cf
        trades.append({
            "pair": pairs.at[k, "pair"], "sector": pairs.at[k, "sector"],
            "side": "long_spread" if pos["side"] == 1 else "short_spread",
            "entry_date": dates[pos["entry_i"]].date(), "exit_date": dates[i].date(),
            "holding_days": int(np.searchsorted(test_rows, i) - np.searchsorted(test_rows, pos["entry_i"])),
            "entry_z": pos["entry_z"], "exit_z": exit_z, "hedge_ratio_at_entry": pos["h"],
            "notional_per_leg": pos["notional"], "pnl": pnl,
            "return_on_gross_pct": pnl / (2 * pos["notional"]) * 100,
            "exit_reason": reason,
        })
        if reason == "stop_loss":
            blocked.add(k)

    last_row = test_rows[-1]
    for i in test_rows:
        # --- quarter boundary: log + close pairs that lost cointegration
        if i in q_start:
            newly_dropped = [k for k in range(len(pairs)) if drop_row[k] == i]
            for k in newly_dropped:
                pending_exit.pop(k, None)
                if k in open_pos:
                    pa, pb = O[i, ia[k]], O[i, ib[k]]
                    pa = pa if not np.isnan(pa) else C[i - 1, ia[k]]
                    pb = pb if not np.isnan(pb) else C[i - 1, ib[k]]
                    close_pos(k, i, pa, pb, "coint_breakdown", np.nan)
            pending_entry = [x for x in pending_entry if drop_row[x[0]] > i]
            quarter_log.append({"quarter": q_start[i],
                                "pairs_active": int((drop_row > i).sum()),
                                "dropped_this_quarter": len(newly_dropped),
                                "cumulative_dropped": int((drop_row <= i).sum())})

        # --- delisting: close immediately at last available close
        for k in list(open_pos):
            for leg in (ia[k], ib[k]):
                if last_valid[leg] < i:
                    pending_exit.pop(k, None)
                    la, lb = last_valid[ia[k]], last_valid[ib[k]]
                    close_pos(k, i, C[min(la, i), ia[k]], C[min(lb, i), ib[k]], "delisted", np.nan)
                    break

        # --- fills at today's open: exits, then entries
        for k, reason in list(pending_exit.items()):
            if k not in open_pos:
                pending_exit.pop(k)
                continue
            pa, pb = O[i, ia[k]], O[i, ib[k]]
            if np.isnan(pa) or np.isnan(pb):
                continue  # no open print today; retry tomorrow
            close_pos(k, i, pa, pb, reason, Z[k, i - 1])
            pending_exit.pop(k)
        for k, side, notional, z in pending_entry:
            if len(open_pos) >= MAX_OPEN or k in open_pos:
                continue
            pa, pb = O[i, ia[k]], O[i, ib[k]]
            if np.isnan(pa) or np.isnan(pb):
                continue
            sh_a, sh_b = side * notional / pa, -side * notional / pb
            cf = leg_cash(sh_a, pa) + leg_cash(sh_b, pb)
            cash += cf
            open_pos[k] = {"side": side, "sh_a": sh_a, "sh_b": sh_b, "entry_i": i, "entry_z": z,
                           "cash_flow": cf, "notional": notional, "h": pairs.at[k, "h_now"][i]}
        pending_entry = []

        # --- borrow cost on short legs, then mark to market
        mv = 0.0
        g = 0.0
        for k, pos in open_pos.items():
            va, vb = pos["sh_a"] * C[i, ia[k]], pos["sh_b"] * C[i, ib[k]]
            short_val = -min(va, 0) - min(vb, 0)
            borrow = short_val * BORROW_RATE / 252
            cash -= borrow
            pos["cash_flow"] -= borrow
            mv += va + vb
            g += abs(va) + abs(vb)
        eq = cash + mv

        if i == last_row:
            for k in list(open_pos):
                close_pos(k, i, C[i, ia[k]], C[i, ib[k]], "end_of_data", Z[k, i])
            eq = cash
        equity[dates[i]] = eq
        open_count[dates[i]] = len(open_pos)
        gross[dates[i]] = g / eq if eq > 0 else np.nan
        if i == last_row:
            break

        # --- signals on today's close
        for k in list(blocked):
            if not np.isnan(Z[k, i]) and abs(Z[k, i]) < REENTRY_Z:
                blocked.discard(k)
        for k in open_pos:
            z = Z[k, i]
            if np.isnan(z):
                continue
            if abs(z) > STOP_Z:
                pending_exit[k] = "stop_loss"
            elif abs(z) < EXIT_Z:
                pending_exit[k] = "mean_reversion"
        slots = MAX_OPEN - (len(open_pos) - len(pending_exit))
        if slots > 0:
            cands = []
            for k in range(len(pairs)):
                if k in open_pos or k in blocked or drop_row[k] <= i + 1:
                    continue
                if last_valid[ia[k]] <= i or last_valid[ib[k]] <= i:
                    continue
                z = Z[k, i]
                if not np.isnan(z) and ENTRY_Z < abs(z) < STOP_Z:
                    cands.append((abs(z), k, z))
            cands.sort(reverse=True)
            notional = eq * LEG_FRACTION
            pending_entry = [(k, -int(np.sign(z)), notional, z) for _, k, z in cands[:slots]]

    return equity, pd.DataFrame(trades), pd.DataFrame(quarter_log), open_count, gross


# ----------------------------------------------------------------------------- metrics

def perf_metrics(equity):
    rets = equity.pct_change().dropna()
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    total = equity.iloc[-1] / equity.iloc[0] - 1
    cagr = (1 + total) ** (1 / years) - 1
    vol = rets.std() * np.sqrt(252)
    sharpe = rets.mean() / rets.std() * np.sqrt(252) if rets.std() > 0 else np.nan
    downside = np.sqrt((np.minimum(rets, 0) ** 2).mean()) * np.sqrt(252)
    sortino = rets.mean() * 252 / downside if downside > 0 else np.nan
    max_dd = (equity / equity.cummax() - 1).min()
    calmar = cagr / abs(max_dd) if max_dd < 0 else np.nan
    return {"Total return %": total * 100, "Annualised return %": cagr * 100,
            "Annualised vol %": vol * 100, "Sharpe": sharpe, "Sortino": sortino,
            "Max drawdown %": max_dd * 100, "Calmar": calmar}


def monthly_table(equity):
    m = equity.resample("ME").last()
    rets = m.pct_change()
    rets.iloc[0] = m.iloc[0] / equity.iloc[0] - 1
    df = pd.DataFrame({"year": rets.index.year, "month": rets.index.strftime("%b"), "ret": rets.values * 100})
    table = df.pivot(index="month", columns="year", values="ret")
    order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    table = table.reindex(order)
    yearly = equity.resample("YE").last()
    yr = yearly.pct_change()
    yr.iloc[0] = yearly.iloc[0] / equity.iloc[0] - 1
    table.loc["Year"] = yr.values * 100
    return table[[c for c in table.columns if c >= int(TEST_START[:4])]]


def show(title, df, fmt="{:,.2f}", index=True):
    bar = "=" * 96
    print(f"\n{bar}\n{title}\n{bar}")
    print(df.to_string(index=index, float_format=lambda x: fmt.format(x)))


# ----------------------------------------------------------------------------- main

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading data...")
    cons = load_constituents()
    opn, close = load_prices(sorted(cons["ticker"]) + ["SPY"], DATA_START, DATA_END)
    spy = close["SPY"].dropna()
    opn, close = opn.drop(columns="SPY"), close.drop(columns="SPY")
    counts = close.notna().sum()
    keep = counts[counts >= MIN_YEARS * 252].index
    print(f"  {len(cons)} constituents, {close.shape[1]} with price data, "
          f"{len(keep)} with >= {MIN_YEARS} years of data")
    opn, close = opn[keep], close[keep]
    sectors = cons.set_index("ticker")["sector"].reindex(keep)

    # ---------------- formation (2015-2019 only)
    print("\nFormation period 2015-2019...")
    selected, by_sector, n_passed = formation(close, sectors)
    show("FORMATION: COINTEGRATION RESULTS BY SECTOR (2015-2019)", by_sector, "{:,.1f}")
    print(f"  ({by_sector.loc['TOTAL', 'pairs_tested'] * P_SELECT:,.0f} pairs would pass p<{P_SELECT} "
          "by chance alone if nothing were cointegrated)")
    if len(selected) < 5:
        print(f"\nWARNING: only {len(selected)} pairs survived cointegration — universe too small. Stopping.")
        sys.exit(1)
    top = selected.head(20)[["pair", "sector", "pvalue", "hedge_ratio", "spread_mean", "spread_std"]].copy()
    top["pvalue"] = top["pvalue"].map("{:.5f}".format)
    show("FORMATION: TOP 20 PAIRS BY P-VALUE", top, "{:,.4f}", index=False)
    selected.to_csv(os.path.join(OUT_DIR, "formation_pairs.csv"), index=False)

    # ---------------- test period
    dates = close.index
    test_rows = np.where(dates >= TEST_START)[0]
    last_valid = np.array([close[c].last_valid_index() for c in close.columns])
    last_valid = np.array([dates.get_loc(d) for d in last_valid])
    close_ff = close.ffill()
    for j, c in enumerate(close.columns):  # never carry prices past a delisting
        close_ff.iloc[last_valid[j] + 1:, j] = np.nan

    pairs = selected.reset_index(drop=True).copy()
    col = {c: j for j, c in enumerate(close.columns)}
    pairs["a_idx"] = pairs["a"].map(col)
    pairs["b_idx"] = pairs["b"].map(col)

    print("\nTest period 2020-2024: quarterly re-tests on trailing 252 days...")
    Z, drop_row, q_bounds, param_log = quarterly_params(close_ff, pairs, test_rows, dates)

    # hedge ratio in force on each row (for trade records)
    h_now = []
    for k, p in pairs.iterrows():
        arr = np.full(len(dates), np.nan)
        plog = param_log[(param_log["pair"] == p.pair) & param_log["hedge_ratio"].notna()]
        for (label, s, e) in q_bounds:
            r = plog[plog["quarter"] == label]
            if len(r):
                arr[s:e + 1] = r["hedge_ratio"].iloc[0]
        h_now.append(arr)
    pairs["h_now"] = h_now

    equity, trades, qlog, open_count, gross = simulate(
        pairs, Z, drop_row, opn.values, close_ff.values, last_valid, dates, test_rows, q_bounds)

    start_day = dates[test_rows[0] - 1]
    equity = pd.concat([pd.Series([CAPITAL], index=[start_day]), equity])
    spy_eq = spy.loc[start_day:dates[test_rows[-1]]]
    spy_eq = spy_eq / spy_eq.iloc[0] * CAPITAL

    # ---------------- metrics
    strat = perf_metrics(equity)
    bench = perf_metrics(spy_eq)
    n = len(trades)
    strat.update({"Trades": n,
                  "Win rate %": (trades["pnl"] > 0).mean() * 100 if n else np.nan,
                  "Avg holding (days)": trades["holding_days"].mean() if n else np.nan,
                  "Avg open pairs": open_count.mean(),
                  "Avg gross exposure %": gross.mean() * 100})
    bench.update({"Trades": 1, "Win rate %": np.nan, "Avg holding (days)": np.nan,
                  "Avg open pairs": np.nan, "Avg gross exposure %": 100.0})
    comp = pd.DataFrame({"Pairs strategy": strat, "SPY buy & hold": bench})
    comp.loc["Correlation to SPY"] = [equity.pct_change().corr(spy_eq.pct_change()), 1.0]

    monthly = monthly_table(equity)

    # quarterly activity
    if n:
        tq = pd.to_datetime(trades["entry_date"]).dt.to_period("Q").astype(str).value_counts()
        qlog["trades_opened"] = qlog["quarter"].map(tq).fillna(0).astype(int)
    q_eq = equity.groupby(equity.index.to_period("Q")).last()
    q_ret = q_eq.pct_change()
    q_ret.iloc[0] = q_eq.iloc[1] / CAPITAL - 1 if len(q_eq) > 1 else np.nan
    q_ret = q_ret.iloc[1:] if q_eq.index[0] < pd.Period(TEST_START, "Q") else q_ret
    qlog["return_%"] = qlog["quarter"].map({str(k): v * 100 for k, v in q_ret.items()})

    # per-pair summary
    ps = pairs[["pair", "sector", "pvalue", "hedge_ratio"]].rename(
        columns={"pvalue": "formation_pvalue", "hedge_ratio": "formation_hedge"})
    ps["dropped_in"] = [next((lab for lab, s, _ in q_bounds if s == drop_row[k]), "never")
                        for k in range(len(pairs))]
    if n:
        g = trades.groupby("pair")
        agg = pd.DataFrame({
            "total_pnl": g["pnl"].sum(), "trades": g.size(),
            "win_rate_%": g["pnl"].apply(lambda s: (s > 0).mean() * 100),
            "avg_hold_days": g["holding_days"].mean(),
            "stop_losses": g["exit_reason"].apply(lambda s: (s == "stop_loss").sum()),
        })
        ps = ps.merge(agg, left_on="pair", right_index=True, how="left")
    ps[["total_pnl", "trades", "stop_losses"]] = ps[["total_pnl", "trades", "stop_losses"]].fillna(0)
    ps = ps.sort_values("total_pnl", ascending=False)

    # sector breakdown
    ps["trades"] = ps["trades"].astype(int)
    ps["stop_losses"] = ps["stop_losses"].astype(int)
    sec = ps.groupby("sector").agg(pairs=("pair", "size"), trades=("trades", "sum"),
                                   total_pnl=("total_pnl", "sum"),
                                   avg_pnl_per_pair=("total_pnl", "mean"),
                                   pairs_profitable=("total_pnl", lambda s: int((s > 0).sum())))
    if n:
        sec["win_rate_%"] = trades.groupby("sector")["pnl"].apply(lambda s: (s > 0).mean() * 100)
        sec["avg_hold_days"] = trades.groupby("sector")["holding_days"].mean()
    sec["best_pair"] = ps.groupby("sector").apply(lambda d: d.iloc[0]["pair"])
    sec = sec.sort_values("total_pnl", ascending=False)

    # ---------------- save
    trades.to_csv(os.path.join(OUT_DIR, "full_results.csv"), index=False)
    monthly.to_csv(os.path.join(OUT_DIR, "monthly_returns.csv"))
    ps.to_csv(os.path.join(OUT_DIR, "pair_summary.csv"), index=False)
    comp.to_csv(os.path.join(OUT_DIR, "performance_vs_spy.csv"))
    qlog.to_csv(os.path.join(OUT_DIR, "quarterly_activity.csv"), index=False)
    sec.to_csv(os.path.join(OUT_DIR, "sector_breakdown.csv"))
    param_log.to_csv(os.path.join(OUT_DIR, "quarterly_params.csv"), index=False)
    equity.rename("equity").to_csv(os.path.join(OUT_DIR, "equity_curve.csv"))

    fig, ax = plt.subplots(figsize=(12, 5.5))
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.plot(equity.index, equity / 1e6, color="#2a78d6", linewidth=2, label="Pairs strategy")
    ax.plot(spy_eq.index, spy_eq / 1e6, color="#eb6834", linewidth=2, label="SPY buy & hold")
    ax.axhline(CAPITAL / 1e6, color="#52514e", linewidth=0.8, linestyle=":")
    ax.set_title("Out-of-sample equity, 2020–2024 ($M)", loc="left", fontsize=13)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(True, color="#e4e3df")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "equity_curve.png"), dpi=150)
    plt.close(fig)

    # ---------------- terminal summary
    show("TEST PERIOD 2020-2024 (OUT-OF-SAMPLE): STRATEGY vs SPY", comp)
    if n:
        print("\n  Exit reasons: " + ", ".join(
            f"{k} {v}" for k, v in trades["exit_reason"].value_counts().items()))
    show("MONTHLY RETURNS % (strategy)", monthly)
    show("QUARTERLY ACTIVITY", qlog, index=False)
    show("SECTOR BREAKDOWN", sec)
    pc = ps[["pair", "sector", "formation_pvalue", "dropped_in", "trades", "total_pnl",
             "win_rate_%", "avg_hold_days", "stop_losses"]].copy()
    pc["formation_pvalue"] = pc["formation_pvalue"].map("{:.5f}".format)
    pc[["trades", "stop_losses"]] = pc[["trades", "stop_losses"]].astype(int)
    show("PAIR CONTRIBUTION (all 50 selected pairs)", pc, index=False)
    print(f"\nSaved to {OUT_DIR}/: full_results.csv, monthly_returns.csv, pair_summary.csv, "
          "formation_pairs.csv,\n  performance_vs_spy.csv, quarterly_activity.csv, sector_breakdown.csv, "
          "quarterly_params.csv, equity_curve.csv/.png")


if __name__ == "__main__":
    main()
