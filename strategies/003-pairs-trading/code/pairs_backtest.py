"""
Pairs trading backtest on competitor stock pairs (2014-2024).

Signal: rolling z-score of the price ratio A/B.
  z >  +thr -> short A / long B      z < -thr -> long A / short B
  exit when z crosses back through 0, or stop-loss when |z| >= 2 * thr.

Execution: signals are computed on day t's close and filled at day t+1's close
(avoids look-ahead). Dollar-neutral, no leverage: half of current equity long,
half short. 0.1% commission per leg on every entry and exit.
"""

import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PAIRS = [
    ("KO", "PEP"),
    ("MCD", "YUM"),
    ("V", "MA"),
    ("JPM", "BAC"),
    ("NKE", "ADDYY"),
    ("XOM", "CVX"),
    ("BA", "LMT"),
]
START, END = "2014-01-01", "2025-01-01"  # yfinance end is exclusive -> through 2024-12-31
THRESHOLDS = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
WINDOWS = [20, 30, 60, 90, 120, 180, 252]
DEFAULT_WINDOW = 60  # window used during the threshold sweep
WARMUP = 252
CAPITAL = 100_000.0
COMMISSION = 0.001
STOP_MULT = 2.0
HOLD_BUCKETS = [5, 10, 20, 30, 60, 90]
OUT_DIR = "results"


def load_prices(tickers):
    raw = yf.download(tickers, start=START, end=END, auto_adjust=True, progress=False)
    px = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    return px.dropna(how="all")


def backtest(pa, pb, threshold, window):
    """Run one pair/threshold/window. Returns (metrics dict, trades DataFrame, frame)."""
    df = pd.DataFrame({"a": pa, "b": pb}).dropna()
    ratio = df["a"] / df["b"]
    mean = ratio.rolling(window).mean()
    std = ratio.rolling(window).std()
    z = (ratio - mean) / std

    a, b, zv = df["a"].values, df["b"].values, z.values
    dates = df.index
    n = len(df)
    start = max(WARMUP, window)
    stop = STOP_MULT * threshold

    equity = np.full(n, np.nan)
    cash = CAPITAL  # realised equity when flat
    pos = 0  # +1 = long A/short B, -1 = short A/long B
    sh_a = sh_b = 0.0
    entry_i = None
    entry_val = 0.0
    blocked_side = 0  # after a stop-out, no re-entry on that side until |z| < thr
    pending = None  # ("enter", side) or ("exit", reason), filled next bar
    trades = []

    for i in range(start, n):
        # 1) fill yesterday's signal at today's close
        if pending is not None:
            kind, arg = pending
            if kind == "enter":
                entry_val = cash  # equity committed to the trade
                notional = cash / 2.0
                sh_a = arg * notional / a[i]
                sh_b = -arg * notional / b[i]
                cash -= 2 * notional * COMMISSION
                pos, entry_i = arg, i
            else:
                pnl = sh_a * (a[i] - a[entry_i]) + sh_b * (b[i] - b[entry_i])
                cost = (abs(sh_a) * a[i] + abs(sh_b) * b[i]) * COMMISSION
                cash = cash + pnl - cost
                # trade P&L includes entry and exit commissions on both legs
                trade_pnl = pnl - cost - entry_val * COMMISSION
                trades.append({
                    "entry_date": dates[entry_i], "exit_date": dates[i],
                    "side": "long_A" if pos == 1 else "short_A",
                    "entry_z": zv[entry_i - 1], "exit_z": zv[i - 1],
                    "holding_days": i - entry_i,
                    "pnl": trade_pnl,
                    "return_pct": trade_pnl / entry_val * 100,
                    "exit_reason": arg,
                })
                if arg == "stop":
                    blocked_side = pos
                pos, sh_a, sh_b, entry_i = 0, 0.0, 0.0, None
            pending = None

        # 2) mark to market
        if pos != 0:
            equity[i] = cash + sh_a * (a[i] - a[entry_i]) + sh_b * (b[i] - b[entry_i])
        else:
            equity[i] = cash

        # 3) generate signal on today's close (no fills on the final bar)
        zi = zv[i]
        if np.isnan(zi) or i == n - 1:
            continue
        if blocked_side and abs(zi) < threshold:
            blocked_side = 0
        if pos == 0:
            if zi > threshold and blocked_side != -1:
                pending = ("enter", -1)
            elif zi < -threshold and blocked_side != 1:
                pending = ("enter", 1)
        elif pos == -1:
            if zi >= stop:
                pending = ("exit", "stop")
            elif zi <= 0:
                pending = ("exit", "mean_revert")
        elif pos == 1:
            if zi <= -stop:
                pending = ("exit", "stop")
            elif zi >= 0:
                pending = ("exit", "mean_revert")

    # force-close any open position on the last bar
    if pos != 0:
        i = n - 1
        pnl = sh_a * (a[i] - a[entry_i]) + sh_b * (b[i] - b[entry_i])
        cost = (abs(sh_a) * a[i] + abs(sh_b) * b[i]) * COMMISSION
        trade_pnl = pnl - cost - entry_val * COMMISSION
        trades.append({
            "entry_date": dates[entry_i], "exit_date": dates[i],
            "side": "long_A" if pos == 1 else "short_A",
            "entry_z": zv[entry_i - 1], "exit_z": zv[i],
            "holding_days": i - entry_i, "pnl": trade_pnl,
            "return_pct": trade_pnl / entry_val * 100,
            "exit_reason": "end_of_data",
        })
        equity[i] = cash + pnl - cost

    eq = pd.Series(equity, index=dates).dropna()
    rets = eq.pct_change().dropna()
    trades = pd.DataFrame(trades)
    sharpe = rets.mean() / rets.std() * np.sqrt(252) if rets.std() > 0 else 0.0
    max_dd = (eq / eq.cummax() - 1).min()
    metrics = {
        "threshold": threshold,
        "window": window,
        "total_return_pct": (eq.iloc[-1] / CAPITAL - 1) * 100,
        "sharpe": sharpe,
        "max_drawdown_pct": max_dd * 100,
        "num_trades": len(trades),
        "win_rate_pct": (trades["pnl"] > 0).mean() * 100 if len(trades) else np.nan,
        "avg_holding_days": trades["holding_days"].mean() if len(trades) else np.nan,
        "stop_outs": int((trades["exit_reason"] == "stop").sum()) if len(trades) else 0,
    }
    frame = pd.DataFrame({"ratio": ratio, "mean": mean, "std": std, "z": z})
    return metrics, trades, frame


def pick_best(rows):
    """Best config = highest Sharpe; require at least 5 trades so a lucky handful can't win."""
    df = pd.DataFrame(rows)
    eligible = df[df["num_trades"] >= 5]
    return (eligible if len(eligible) else df).sort_values("sharpe", ascending=False).iloc[0]


def holding_distribution(hold_days):
    hold_days = pd.Series(hold_days)
    out = {"n_trades": len(hold_days)}
    for d in HOLD_BUCKETS:
        out[f"<= {d}d"] = (hold_days <= d).mean() * 100 if len(hold_days) else np.nan
    return out


def plot_pair(name_a, name_b, frame, trades, threshold, window, path):
    f = frame.iloc[max(WARMUP, window):]
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    c_long, c_short, c_exit, c_stop = "#1baf7a", "#eb6834", "#2a78d6", "#e34948"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 9), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1.4]})
    fig.patch.set_facecolor("#fcfcfb")
    for ax in (ax1, ax2):
        ax.set_facecolor("#fcfcfb")
        ax.grid(True, color=grid, linewidth=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(muted)
        ax.tick_params(colors=muted)

    upper = f["mean"] + threshold * f["std"]
    lower = f["mean"] - threshold * f["std"]
    ax1.fill_between(f.index, lower, upper, color="#d9d8d3", alpha=0.5, linewidth=0,
                     label=f"±{threshold}σ entry band")
    ax1.plot(f.index, f["mean"], color=muted, linewidth=1.2, linestyle="--",
             label=f"{window}d rolling mean")
    ax1.plot(f.index, f["ratio"], color=ink, linewidth=1.0, label=f"{name_a}/{name_b} ratio")

    ax2.plot(f.index, f["z"], color=ink, linewidth=0.9)
    ax2.axhline(0, color=muted, linewidth=1)
    for lvl, ls in ((threshold, "--"), (STOP_MULT * threshold, ":")):
        ax2.axhline(lvl, color=muted, linewidth=1, linestyle=ls)
        ax2.axhline(-lvl, color=muted, linewidth=1, linestyle=ls)

    if len(trades):
        ent_long = trades[trades["side"] == "long_A"]
        ent_short = trades[trades["side"] == "short_A"]
        mr = trades[trades["exit_reason"] != "stop"]
        st = trades[trades["exit_reason"] == "stop"]
        marks = [
            (ent_long["entry_date"], "^", c_long, f"Entry: long {name_a} / short {name_b}"),
            (ent_short["entry_date"], "v", c_short, f"Entry: short {name_a} / long {name_b}"),
            (mr["exit_date"], "o", c_exit, "Exit: mean reversion"),
            (st["exit_date"], "X", c_stop, "Exit: stop-loss"),
        ]
        for dates_, m, c, lab in marks:
            if len(dates_):
                ax1.scatter(dates_, f["ratio"].reindex(dates_), marker=m, s=64, color=c,
                            edgecolor="#fcfcfb", linewidth=1.2, zorder=5, label=lab)
                ax2.scatter(dates_, f["z"].reindex(dates_), marker=m, s=40, color=c,
                            edgecolor="#fcfcfb", linewidth=1.0, zorder=5)

    ax1.set_title(f"{name_a} / {name_b} price ratio — {len(trades)} trades "
                  f"(entry ±{threshold}σ, stop ±{STOP_MULT * threshold}σ, {window}d window)",
                  loc="left", color=ink, fontsize=13)
    ax1.set_ylabel("Price ratio", color=muted)
    ax2.set_ylabel("Z-score", color=muted)
    ax1.legend(loc="upper left", frameon=False, fontsize=9, ncol=2, labelcolor=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def fmt_table(df, floatfmt="{:.2f}"):
    return df.to_string(index=False, float_format=lambda x: floatfmt.format(x))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tickers = sorted({t for p in PAIRS for t in p})
    print(f"Downloading {len(tickers)} tickers {START} -> 2024-12-31 ...")
    prices = load_prices(tickers)

    all_rows, summary_rows, hold_rows, all_trades = [], [], [], []

    for a, b in PAIRS:
        pair = f"{a}/{b}"
        if a not in prices or b not in prices or prices[[a, b]].dropna().empty:
            print(f"  ! skipping {pair}: missing data")
            continue

        # 1) threshold sweep at the default window
        t_rows = []
        for thr in THRESHOLDS:
            m, _, _ = backtest(prices[a], prices[b], thr, DEFAULT_WINDOW)
            t_rows.append(m)
            all_rows.append({"pair": pair, "stage": "threshold_sweep", **m})
        best_thr = pick_best(t_rows)["threshold"]

        # 2) window sweep at this pair's best threshold
        w_rows = []
        for w in WINDOWS:
            m, _, _ = backtest(prices[a], prices[b], best_thr, w)
            w_rows.append(m)
            all_rows.append({"pair": pair, "stage": "window_sweep", **m})
        best = pick_best(w_rows)
        best_win = int(best["window"])

        # 3) final config -> trades + holding periods
        m, trades, frame = backtest(prices[a], prices[b], best_thr, best_win)
        all_rows.append({"pair": pair, "stage": "best_config", **m})
        trades.insert(0, "pair", pair)
        all_trades.append(trades)
        summary_rows.append({
            "pair": pair, "best_threshold": best_thr, "best_window": best_win,
            "total_return_pct": m["total_return_pct"], "sharpe": m["sharpe"],
            "max_drawdown_pct": m["max_drawdown_pct"], "num_trades": m["num_trades"],
            "win_rate_pct": m["win_rate_pct"], "avg_holding_days": m["avg_holding_days"],
        })
        hold_rows.append({"pair": pair, **holding_distribution(trades["holding_days"])})

        if (a, b) == ("KO", "PEP"):
            plot_pair(a, b, frame, trades, best_thr, best_win,
                      os.path.join(OUT_DIR, "KO_PEP_ratio_trades.png"))
        print(f"  done {pair:10s} best thr={best_thr:<5} window={best_win}")

    results = pd.DataFrame(all_rows)
    summary = pd.DataFrame(summary_rows)
    trades_df = pd.concat(all_trades, ignore_index=True)
    pooled = trades_df["holding_days"]
    hold_rows.append({"pair": "ALL PAIRS", **holding_distribution(pooled)})
    mr_only = trades_df.loc[trades_df["exit_reason"] == "mean_revert", "holding_days"]
    hold_rows.append({"pair": "ALL (mean-revert exits only)", **holding_distribution(mr_only)})
    hold = pd.DataFrame(hold_rows)

    # cross-pair aggregates
    t_sweep = results[results["stage"] == "threshold_sweep"]
    thr_summary = t_sweep.groupby("threshold").agg(
        avg_sharpe=("sharpe", "mean"), median_sharpe=("sharpe", "median"),
        avg_return_pct=("total_return_pct", "mean"), avg_max_dd_pct=("max_drawdown_pct", "mean"),
        avg_trades=("num_trades", "mean"), avg_win_rate_pct=("win_rate_pct", "mean"),
        avg_hold_days=("avg_holding_days", "mean"),
        pairs_positive=("total_return_pct", lambda s: int((s > 0).sum())),
    ).reset_index()
    w_sweep = results[results["stage"] == "window_sweep"]
    win_summary = w_sweep.groupby("window").agg(
        avg_sharpe=("sharpe", "mean"), median_sharpe=("sharpe", "median"),
        avg_return_pct=("total_return_pct", "mean"), avg_max_dd_pct=("max_drawdown_pct", "mean"),
        avg_trades=("num_trades", "mean"), avg_win_rate_pct=("win_rate_pct", "mean"),
        avg_hold_days=("avg_holding_days", "mean"),
        pairs_positive=("total_return_pct", lambda s: int((s > 0).sum())),
    ).reset_index()

    # save
    results.to_csv(os.path.join(OUT_DIR, "pairs_trading_results.csv"), index=False)
    summary.to_csv(os.path.join(OUT_DIR, "best_config_per_pair.csv"), index=False)
    trades_df.to_csv(os.path.join(OUT_DIR, "trades.csv"), index=False)
    hold.to_csv(os.path.join(OUT_DIR, "holding_period_distribution.csv"), index=False)

    # holding period histogram (pooled, best configs)
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    bins = np.arange(0, max(pooled.max(), 90) + 5, 5)
    ax.hist(pooled, bins=bins, color="#2a78d6", edgecolor="#fcfcfb", linewidth=2)
    for d in HOLD_BUCKETS:
        ax.axvline(d, color="#52514e", linewidth=0.8, linestyle=":")
    ax.set_title(f"Holding period distribution — {len(pooled)} trades, all pairs (best configs)",
                 loc="left", fontsize=12)
    ax.set_xlabel("Trading days held")
    ax.set_ylabel("Number of trades")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, axis="y", color="#e4e3df")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "holding_period_distribution.png"), dpi=150)
    plt.close(fig)

    # terminal summary
    bar = "=" * 100
    print(f"\n{bar}\nTHRESHOLD SWEEP (window={DEFAULT_WINDOW}d) — per pair\n{bar}")
    cols = ["pair", "threshold", "total_return_pct", "sharpe", "max_drawdown_pct",
            "num_trades", "win_rate_pct", "avg_holding_days", "stop_outs"]
    print(fmt_table(t_sweep[cols]))

    print(f"\n{bar}\nWINDOW SWEEP (each pair at its best threshold)\n{bar}")
    print(fmt_table(w_sweep[cols[:1] + ["window"] + cols[1:]]))

    print(f"\n{bar}\nBEST CONFIG PER PAIR (selected by Sharpe, min 5 trades)\n{bar}")
    print(fmt_table(summary))

    print(f"\n{bar}\nTHRESHOLD — averaged across pairs\n{bar}")
    print(fmt_table(thr_summary))
    print(f"\n{bar}\nROLLING WINDOW — averaged across pairs\n{bar}")
    print(fmt_table(win_summary))

    bt = thr_summary.sort_values("avg_sharpe", ascending=False).iloc[0]
    bw = win_summary.sort_values("avg_sharpe", ascending=False).iloc[0]
    print(f"\n  Best threshold across pairs: {bt['threshold']}σ "
          f"(avg Sharpe {bt['avg_sharpe']:.2f}, {int(bt['pairs_positive'])}/{len(summary)} pairs positive)")
    print(f"  Best window across pairs:    {int(bw['window'])}d "
          f"(avg Sharpe {bw['avg_sharpe']:.2f}, {int(bw['pairs_positive'])}/{len(summary)} pairs positive)")

    print(f"\n{bar}\nHOLDING PERIOD DISTRIBUTION (% of trades closed within N trading days, best configs)\n{bar}")
    print(fmt_table(hold, "{:.1f}"))
    exit_mix = trades_df["exit_reason"].value_counts(normalize=True) * 100
    print("\n  Exit mix: " + ", ".join(f"{k} {v:.1f}%" for k, v in exit_mix.items()))

    print(f"\nSaved to {OUT_DIR}/: pairs_trading_results.csv, best_config_per_pair.csv, trades.csv,")
    print("  holding_period_distribution.csv, holding_period_distribution.png, KO_PEP_ratio_trades.png")


if __name__ == "__main__":
    main()
