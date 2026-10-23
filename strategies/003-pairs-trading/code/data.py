"""
Data loading with on-disk caching (cache/).

- S&P 500 constituents + GICS sectors scraped from Wikipedia
- Daily split/dividend-adjusted Open and Close from yfinance
"""

import io
import os
import time

import pandas as pd
import requests
import yfinance as yf

CACHE_DIR = "cache"
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
HEADERS = {"User-Agent": "Mozilla/5.0 (pairs-trading-research)"}


def _path(name):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, name)


def load_constituents():
    """Current S&P 500 list with GICS sector. Tickers converted to Yahoo format (BRK.B -> BRK-B)."""
    path = _path("sp500_constituents.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    html = requests.get(WIKI_URL, headers=HEADERS, timeout=30).text
    table = pd.read_html(io.StringIO(html), attrs={"id": "constituents"})[0]
    df = table[["Symbol", "Security", "GICS Sector"]].rename(
        columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector"})
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)
    df.to_csv(path, index=False)
    return df


def _download_chunk(tickers, start, end, retries=3):
    for attempt in range(retries):
        try:
            raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                              progress=False, threads=True, group_by="column")
            if not raw.empty:
                return raw[["Open", "Close"]]
        except Exception as e:  # network / rate limit
            print(f"    chunk failed ({e}); retry {attempt + 1}/{retries}")
        time.sleep(5 * (attempt + 1))
    return None


def load_prices(tickers, start, end, chunk=100):
    """Returns (open_df, close_df), columns = tickers. Only missing tickers are downloaded."""
    path = _path(f"prices_{start}_{end}.pkl")
    cached = pd.read_pickle(path) if os.path.exists(path) else None
    have = set(cached["Close"].columns) if cached is not None else set()
    attempted_path = _path(f"attempted_{start}_{end}.txt")
    attempted = set(open(attempted_path).read().split()) if os.path.exists(attempted_path) else set()
    missing = [t for t in tickers if t not in have and t not in attempted]

    if missing:
        print(f"  downloading {len(missing)} tickers from yfinance (cached after this run)...")
        frames = [cached] if cached is not None else []
        for i in range(0, len(missing), chunk):
            part = missing[i:i + chunk]
            got = _download_chunk(part, start, end)
            if got is not None:
                frames.append(got)
            print(f"    {min(i + chunk, len(missing))}/{len(missing)}")
        data = pd.concat(frames, axis=1)
        data = data.loc[:, ~data.columns.duplicated()].sort_index()
        data.to_pickle(path)
        with open(attempted_path, "w") as f:
            f.write("\n".join(sorted(attempted | set(missing))))
    else:
        data = cached

    cols = [t for t in tickers if t in data["Close"].columns]
    return data["Open"][cols], data["Close"][cols]


if __name__ == "__main__":
    c = load_constituents()
    print(f"{len(c)} constituents")
    o, cl = load_prices(sorted(c["ticker"]) + ["SPY"], "2015-01-01", "2025-01-01")
    print(cl.shape, cl.index.min().date(), cl.index.max().date())
    print("tickers with no data:", [t for t in cl.columns if cl[t].notna().sum() == 0])
