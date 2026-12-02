"""Price data loading with a local parquet/csv cache so backtests are reproducible."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"


def load_prices(
    tickers: str | list[str],
    start: str = "2005-01-01",
    end: str | None = None,
    field: str = "Close",
    refresh: bool = False,
) -> pd.DataFrame:
    """Return a DataFrame of adjusted prices (one column per ticker).

    Downloads from Yahoo Finance via yfinance on first call, then reads from the
    local cache. Pass refresh=True to re-download.
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    frames = []
    for t in tickers:
        path = CACHE_DIR / f"{t.replace('^', '_')}.csv"
        if path.exists() and not refresh:
            df = pd.read_csv(path, index_col=0, parse_dates=True)
        else:
            import yfinance as yf

            df = yf.download(t, start="1990-01-01", auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.to_csv(path)
        frames.append(df[field].rename(t))

    out = pd.concat(frames, axis=1).sort_index()
    out = out.loc[start:end] if end else out.loc[start:]
    return out.dropna(how="all")


def load_market_data(tickers: str | list[str], start: str = "2005-01-01",
                     end: str | None = None, rf: bool = True):
    """Aligned OHLCV for a universe as a MarketData object. rf=True adds the
    13-week T-bill yield (^IRX) as the cash rate."""
    from .engine import MarketData

    if isinstance(tickers, str):
        tickers = [tickers]
    frames = {t: load_ohlcv(t, start, end) for t in tickers}
    field = lambda f: pd.DataFrame({t: df[f] for t, df in frames.items()}).sort_index()
    close = field("Close").dropna(how="all")
    rf_series = None
    if rf:
        try:
            rf_series = load_prices("^IRX", start, end)["^IRX"].reindex(close.index).ffill() / 100
        except Exception:
            rf_series = None
    return MarketData(close=close, open=field("Open").reindex(close.index),
                      high=field("High").reindex(close.index), low=field("Low").reindex(close.index),
                      volume=field("Volume").reindex(close.index), rf_annual=rf_series)


def load_ohlcv(ticker: str, start: str = "2005-01-01", end: str | None = None) -> pd.DataFrame:
    """Full OHLCV for a single ticker (uses the same cache)."""
    load_prices(ticker, start, end)  # ensures cache exists
    df = pd.read_csv(CACHE_DIR / f"{ticker.replace('^', '_')}.csv", index_col=0, parse_dates=True)
    return df.loc[start:end] if end else df.loc[start:]
