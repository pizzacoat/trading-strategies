"""
Overnight-return backtest across current S&P 500 constituents (2019-2024).

Strategy: buy at the close, sell at the next session's open.
Returns are computed on dividend/split-adjusted prices: the adjustment factor
(Adj Close / Close) is applied to Open as well, so close->open and open->close
legs are on the same basis and dividends are credited on the ex-date overnight.

Run twice: frictionless, then with $0.01/share slippage + 0.1% commission per side.
"""

import io
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import yfinance as yf

START, END = "2019-01-01", "2025-01-01"  # END is exclusive in yfinance
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "cache")
OUT_DIR = os.path.join(BASE_DIR, "results")
SLIPPAGE_PER_SHARE = 0.01
COMMISSION_PCT = 0.001
MIN_OBS = 252 * 3  # require ~3 years of data to include a stock
MIN_COMBO_STOCKS = 5
ANN = 252

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def cached(name, fn):
    path = os.path.join(CACHE_DIR, name)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    obj = fn()
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    return obj


def load_constituents():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    html = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
    df = pd.read_html(io.StringIO(html), attrs={"id": "constituents"})[0]
    df["Symbol"] = df["Symbol"].str.replace(".", "-", regex=False)  # BRK.B -> BRK-B
    return df[["Symbol", "Security", "GICS Sector"]].rename(
        columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector"}
    )


def download_prices(tickers):
    return yf.download(
        tickers, start=START, end=END, auto_adjust=False, actions=False,
        group_by="column", threads=True, progress=True,
    )


def fetch_market_caps(tickers):
    def one(t):
        try:
            return t, yf.Ticker(t).fast_info["market_cap"]
        except Exception:
            return t, np.nan
    with ThreadPoolExecutor(max_workers=16) as ex:
        return dict(ex.map(one, tickers))


def cap_bucket(mc):
    if pd.isna(mc):
        return "Unknown"
    if mc > 200e9:
        return "Mega (>$200B)"
    if mc >= 10e9:
        return "Large ($10-200B)"
    if mc >= 2e9:
        return "Mid ($2-10B)"
    return "Small (<$2B)"


def beta_bucket(b):
    if pd.isna(b):
        return "Unknown"
    if b < 0.8:
        return "Low (<0.8)"
    if b <= 1.2:
        return "Medium (0.8-1.2)"
    return "High (>1.2)"


def sharpe(r):
    sd = r.std()
    return np.nan if sd == 0 or np.isnan(sd) else r.mean() / sd * np.sqrt(ANN)


def stock_stats(on, intra):
    """on/intra: DataFrames (date x ticker) of daily returns."""
    return pd.DataFrame({
        "n_days": on.count(),
        "mean_overnight_bps": on.mean() * 1e4,
        "mean_intraday_bps": intra.mean() * 1e4,
        "win_rate_overnight": (on > 0).sum() / on.count(),
        "sharpe_overnight": on.mean() / on.std() * np.sqrt(ANN),
        "sharpe_intraday": intra.mean() / intra.std() * np.sqrt(ANN),
        "cum_overnight_ret": np.exp(np.log1p(on).sum()) - 1,
        "cum_intraday_ret": np.exp(np.log1p(intra).sum()) - 1,
    })


def group_stats(stats, on, key):
    """Per-group: averages of per-stock metrics plus an equal-weight daily
    portfolio of the group's stocks (one overnight position per stock per day)."""
    rows = []
    for g, sub in stats.groupby(key):
        port = on[sub.index].mean(axis=1, skipna=True).dropna()
        rows.append({
            key if isinstance(key, str) else "group": g if isinstance(key, str) else " | ".join(g),
            "n_stocks": len(sub),
            "mean_overnight_bps": sub["mean_overnight_bps"].mean(),
            "mean_intraday_bps": sub["mean_intraday_bps"].mean(),
            "avg_win_rate": sub["win_rate_overnight"].mean(),
            "avg_stock_sharpe": sub["sharpe_overnight"].mean(),
            "median_stock_sharpe": sub["sharpe_overnight"].median(),
            "ew_port_sharpe": sharpe(port),
            "ew_port_cum_ret": (1 + port).prod() - 1,
            "median_stock_cum_ret": sub["cum_overnight_ret"].median(),
        })
    df = pd.DataFrame(rows)
    return df.sort_values("ew_port_sharpe", ascending=False).reset_index(drop=True)


def main():
    meta = cached("constituents.pkl", load_constituents).set_index("ticker")
    tickers = sorted(meta.index)
    print(f"Universe: {len(tickers)} current S&P 500 constituents")

    px = cached("prices.pkl", lambda: download_prices(tickers + ["SPY"]))
    close, adj, opn = px["Close"], px["Adj Close"], px["Open"]

    # Adjusted open = raw open * (adj close / close) for the same day.
    factor = adj / close
    adj_open = opn * factor

    # Overnight: adjusted close t-1 -> adjusted open t.  Intraday: open t -> close t.
    overnight = adj_open / adj.shift(1) - 1
    intraday = close / opn - 1
    overnight = overnight.iloc[1:]
    intraday = intraday.iloc[1:]

    # Friction: buy at close + $0.01, sell at open - $0.01, 0.1% commission each side.
    # Per-share slippage is applied as a fraction of the (split-adjusted) quoted price.
    slip_buy = 1 + SLIPPAGE_PER_SHARE / close.shift(1)
    slip_sell = 1 - SLIPPAGE_PER_SHARE / opn
    overnight_net = (1 + overnight) * slip_sell.iloc[1:] * (1 - COMMISSION_PCT) / (
        slip_buy.iloc[1:] * (1 + COMMISSION_PCT)) - 1

    # Clean: drop bad prints (zero/neg prices) and stocks with too little history.
    overnight = overnight.where(np.isfinite(overnight))
    overnight_net = overnight_net.where(overnight.notna())
    intraday = intraday.where(np.isfinite(intraday) & overnight.notna())

    spy_on = overnight.pop("SPY")
    overnight_net.pop("SPY")
    intraday.pop("SPY")

    keep = overnight.columns[overnight.count() >= MIN_OBS]
    dropped = sorted(set(tickers) - set(keep))
    overnight, overnight_net, intraday = overnight[keep], overnight_net[keep], intraday[keep]
    print(f"Stocks with >= {MIN_OBS} overnight obs: {len(keep)} (dropped {len(dropped)})")

    # Beta vs SPY on daily adjusted close-to-close returns.
    cc = adj.pct_change(fill_method=None).iloc[1:]
    spy_cc = cc["SPY"]
    betas = cc[keep].apply(lambda s: s.cov(spy_cc) / spy_cc[s.notna()].var())

    mcaps = cached("market_caps.pkl", lambda: fetch_market_caps(list(keep)))

    attrs = pd.DataFrame(index=keep)
    attrs["name"] = meta.loc[keep, "name"]
    attrs["sector"] = meta.loc[keep, "sector"]
    attrs["market_cap_bn"] = pd.Series(mcaps).reindex(keep) / 1e9
    attrs["cap_bucket"] = (attrs["market_cap_bn"] * 1e9).map(cap_bucket)
    attrs["beta"] = betas
    attrs["beta_bucket"] = attrs["beta"].map(beta_bucket)

    scenarios = {"gross": overnight, "net": overnight_net}
    all_stock, all_group = [], []
    results = {}
    for scen, on in scenarios.items():
        st = attrs.join(stock_stats(on, intraday))
        st["scenario"] = scen
        groups = {
            "sector": group_stats(st, on, "sector"),
            "cap_bucket": group_stats(st, on, "cap_bucket"),
            "beta_bucket": group_stats(st, on, "beta_bucket"),
        }
        combo = group_stats(st, on, ["sector", "cap_bucket", "beta_bucket"])
        groups["combo"] = combo[combo["n_stocks"] >= MIN_COMBO_STOCKS].reset_index(drop=True)
        results[scen] = (st, groups)
        all_stock.append(st.reset_index(names="ticker"))
        for gname, gdf in groups.items():
            g = gdf.rename(columns={gdf.columns[0]: "group"})
            g.insert(0, "grouping", gname)
            g.insert(0, "scenario", scen)
            all_group.append(g)

    stock_csv = os.path.join(OUT_DIR, "overnight_per_stock.csv")
    group_csv = os.path.join(OUT_DIR, "overnight_groups.csv")
    pd.concat(all_stock).to_csv(stock_csv, index=False, float_format="%.6f")
    pd.concat(all_group).to_csv(group_csv, index=False, float_format="%.6f")

    report(results, spy_on, overnight, intraday)
    print(f"\nSaved:\n  {stock_csv}\n  {group_csv}")


def fmt(df, cols):
    out = df[cols].copy()
    for c in out.columns:
        if "bps" in c:
            out[c] = out[c].map("{:+.2f}".format)
        elif "win" in c:
            out[c] = out[c].map("{:.1%}".format)
        elif "cum" in c:
            out[c] = out[c].map("{:+.1%}".format)
        elif "sharpe" in c or c == "beta":
            out[c] = out[c].map("{:+.2f}".format)
        elif c == "market_cap_bn":
            out[c] = out[c].map("{:,.0f}".format)
    return out.to_string()


def report(results, spy_on, overnight, intraday):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 40)
    bar = "=" * 110
    gcols = ["n_stocks", "mean_overnight_bps", "mean_intraday_bps", "avg_win_rate",
             "avg_stock_sharpe", "ew_port_sharpe", "ew_port_cum_ret"]
    scols = ["name", "sector", "cap_bucket", "beta", "mean_overnight_bps",
             "mean_intraday_bps", "win_rate_overnight", "sharpe_overnight", "cum_overnight_ret"]

    print(f"\n{bar}\nPERIOD {START} -> 2024-12-31 | {overnight.shape[1]} stocks | "
          f"SPY overnight: mean {spy_on.mean()*1e4:+.2f} bps, Sharpe {sharpe(spy_on):+.2f}, "
          f"cum {(1+spy_on).prod()-1:+.1%}")
    ew_on = overnight.mean(axis=1)
    ew_in = intraday.mean(axis=1)
    print(f"Equal-weight universe: overnight Sharpe {sharpe(ew_on):+.2f} cum {(1+ew_on).prod()-1:+.1%} | "
          f"intraday Sharpe {sharpe(ew_in):+.2f} cum {(1+ew_in).prod()-1:+.1%}")
    print("bps = basis points per trade; ew_port = equal-weight daily portfolio of the group's stocks")

    for scen, label in [("gross", "FRICTIONLESS (0 slippage, $0 commission)"),
                        ("net", "WITH COSTS ($0.01/share slippage + 0.1% commission per side)")]:
        st, groups = results[scen]
        print(f"\n{bar}\n{label}\n{bar}")
        for g, title in [("sector", "SECTORS"), ("cap_bucket", "MARKET-CAP BUCKETS"),
                         ("beta_bucket", "BETA BUCKETS")]:
            df = groups[g].set_index(groups[g].columns[0])
            print(f"\n-- {title} (ranked by equal-weight portfolio Sharpe) --")
            print(fmt(df, gcols))
            by_mean = df["mean_overnight_bps"].sort_values(ascending=False)
            print("   Ranked by mean overnight bps: " +
                  " > ".join(f"{k} ({v:+.2f})" for k, v in by_mean.items()))
        print("\n-- TOP 20 STOCKS BY OVERNIGHT SHARPE --")
        print(fmt(st.sort_values("sharpe_overnight", ascending=False).head(20), scols))
        print("\n-- BOTTOM 20 STOCKS BY OVERNIGHT CUMULATIVE RETURN --")
        print(fmt(st.sort_values("cum_overnight_ret").head(20), scols))
        combo = groups["combo"]
        print(f"\n-- TOP 10 SECTOR x SIZE x BETA COMBOS (>= {MIN_COMBO_STOCKS} stocks) --")
        print(fmt(combo.set_index("group").head(10), gcols))

    # Conclusion
    print(f"\n{bar}\nCONCLUSION\n{bar}")
    for scen in ["gross", "net"]:
        st, groups = results[scen]
        best = groups["combo"].iloc[0]
        best_mean = groups["combo"].sort_values("mean_overnight_bps", ascending=False).iloc[0]
        print(f"[{scen}] Best combo by EW-portfolio Sharpe: {best['group']} "
              f"(n={best['n_stocks']}, Sharpe {best['ew_port_sharpe']:+.2f}, "
              f"mean {best['mean_overnight_bps']:+.2f} bps, cum {best['ew_port_cum_ret']:+.1%})")
        print(f"[{scen}] Best combo by mean overnight return: {best_mean['group']} "
              f"(n={best_mean['n_stocks']}, mean {best_mean['mean_overnight_bps']:+.2f} bps, "
              f"Sharpe {best_mean['ew_port_sharpe']:+.2f})")
        print(f"[{scen}] Best sector: {groups['sector'].iloc[0, 0]} | best size: "
              f"{groups['cap_bucket'].iloc[0, 0]} | best beta: {groups['beta_bucket'].iloc[0, 0]} | "
              f"stocks with positive cum overnight: {(st['cum_overnight_ret'] > 0).mean():.0%}")


if __name__ == "__main__":
    sys.exit(main())
