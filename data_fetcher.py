import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import yfinance as yf

try:
    from nse_feed import NSEDirectClient
except Exception:
    NSEDirectClient = None


# ------------------------------------------------------------------------------
# THREAD-SAFE TTL CACHE (PREVENTS RATE-LIMITS & SPEEDS UP MULTI-TAB SCANS)
# ------------------------------------------------------------------------------
_CACHE_LOCK = threading.Lock()
_CACHE: dict[tuple, tuple[float, object]] = {}
_NSE_CLIENT = NSEDirectClient(timeout=8) if NSEDirectClient is not None else None


def _cache_get(key: tuple, ttl: float):
    now = time.time()
    with _CACHE_LOCK:
        entry = _CACHE.get(key)
        if entry is not None and (now - entry[0]) < ttl:
            val = entry[1]
            return val.copy() if isinstance(val, pd.DataFrame) else val
    return None


def _cache_set(key: tuple, value):
    with _CACHE_LOCK:
        stored = value.copy() if isinstance(value, pd.DataFrame) else value
        _CACHE[key] = (time.time(), stored)


def _sanitize_ohlcv(df: pd.DataFrame, interval: str = "1d") -> pd.DataFrame | None:
    """Flatten MultiIndex, drop duplicates, enforce numeric OHLCV, and normalize timestamps."""
    if df is None or df.empty:
        return None

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out.loc[:, ~out.columns.duplicated()]

    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in out.columns for col in required_cols):
        return None

    out = out[required_cols].copy()
    for col in required_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out = out[out["Close"] > 0]
    out["Volume"] = out["Volume"].fillna(0).clip(lower=0)

    if isinstance(out.index, pd.DatetimeIndex):
        if out.index.tz is not None:
            out.index = out.index.tz_localize(None)
        if interval in ("1d", "5d", "1wk", "1mo", "3mo"):
            out.index = out.index.normalize()
        out = out[~out.index.duplicated(keep="last")].sort_index()

    return out if len(out) >= 10 else None


# ------------------------------------------------------------------------------
# PRIMARY OHLCV FETCHER (NSE DIRECT + RETRYING YFINANCE + TTL CACHE)
# ------------------------------------------------------------------------------
def fetch_nse_data(ticker: str, period: str = "2y", interval: str = "1d", use_cache: bool = True) -> pd.DataFrame | None:
    """
    Fetch clean, validated historical OHLCV market data.
    Uses thread-safe TTL caching, automatic retry on transient failures, and
    strict column/timezone sanitization for ML & portfolio engines.
    """
    ttl = 60.0 if interval.endswith(("m", "h")) else 600.0
    cache_key = ("ohlcv", ticker, period, interval)
    if use_cache:
        cached = _cache_get(cache_key, ttl)
        if cached is not None:
            return cached

    # 1. Try direct NSE historical feed for short-window daily Indian equities
    if _NSE_CLIENT is not None and ticker.endswith(".NS") and interval == "1d" and period in ("3mo", "6mo", "1y"):
        days_map = {"3mo": 95, "6mo": 185, "1y": 370}
        try:
            df_nse = _NSE_CLIENT.get_historical_equity_ohlcv(ticker, days=days_map[period])
            cleaned_nse = _sanitize_ohlcv(df_nse, interval=interval)
            if cleaned_nse is not None and len(cleaned_nse) >= 25:
                _cache_set(cache_key, cleaned_nse)
                return cleaned_nse
        except Exception:
            pass

    # 2. Fetch via yfinance with 2-attempt retry
    for attempt in range(2):
        try:
            tk = yf.Ticker(ticker)
            df = tk.history(period=period, interval=interval, auto_adjust=False)
            cleaned = _sanitize_ohlcv(df, interval=interval)
            if cleaned is not None:
                _cache_set(cache_key, cleaned)
                return cleaned
        except Exception:
            if attempt == 0:
                time.sleep(0.4)
    return None


def fetch_batch_ohlcv(
    tickers: list[str], period: str = "2y", interval: str = "1d", max_workers: int = 8
) -> dict[str, pd.DataFrame]:
    """Parallel multi-threaded OHLCV fetcher for batch screeners and portfolio engines."""
    results: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fetch_nse_data, sym, period, interval): sym for sym in tickers}
        for fut in as_completed(futures):
            sym = futures[fut]
            try:
                df = fut.result()
                if df is not None and not df.empty:
                    results[sym] = df
            except Exception:
                continue
    return results


# ------------------------------------------------------------------------------
# COMPLETE LIQUID NIFTY 50 FALLBACK UNIVERSE
# ------------------------------------------------------------------------------
def get_all_nse_tickers() -> list[str]:
    """Return full liquid NIFTY 50 equity universe as reliable fallback."""
    return sorted(
        [
            "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "AXISBANK.NS",
            "BAJAJ-AUTO.NS", "BAJAJFINSV.NS", "BAJFINANCE.NS", "BEL.NS", "BHARTIARTL.NS",
            "BPCL.NS", "BRITANNIA.NS", "CIPLA.NS", "COALINDIA.NS", "DRREDDY.NS",
            "EICHERMOT.NS", "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS",
            "HEROMOTOCO.NS", "HINDALCO.NS", "HINDUNILVR.NS", "ICICIBANK.NS", "INDUSINDBK.NS",
            "INFY.NS", "ITC.NS", "JSWSTEEL.NS", "KOTAKBANK.NS", "LT.NS",
            "M&M.NS", "MARUTI.NS", "NESTLEIND.NS", "NTPC.NS", "ONGC.NS",
            "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS", "SHRIRAMFIN.NS",
            "SUNPHARMA.NS", "TATACONSUM.NS", "TATAMOTORS.NS", "TATASTEEL.NS", "TCS.NS",
            "TECHM.NS", "TITAN.NS", "TRENT.NS", "ULTRACEMCO.NS", "WIPRO.NS",
        ]
    )


# ------------------------------------------------------------------------------
# PARALLEL LIVE MACRO BENCHMARKS (NSE DIRECT FIRST + YFINANCE FALLBACK)
# ------------------------------------------------------------------------------
def fetch_macro_data() -> dict:
    """
    Fetch live macro benchmarks (NIFTY 50, INDIA VIX, USD/INR, BSE SENSEX).
    Prefers direct NSE allIndices for Indian benchmarks and falls back in parallel.
    """
    cache_key = ("macro_data",)
    cached = _cache_get(cache_key, ttl=90.0)
    if cached is not None:
        return cached

    results: dict[str, dict] = {}

    # 1. Pull live NIFTY 50 & INDIA VIX directly from NSE
    if _NSE_CLIENT is not None:
        try:
            indices = _NSE_CLIENT.get_all_indices()
            if "NIFTY 50" in indices:
                r = indices["NIFTY 50"]
                results["NIFTY"] = {"close": float(r.get("last", 0.0)), "pct": float(r.get("percentChange", 0.0))}
            if "INDIA VIX" in indices:
                r = indices["INDIA VIX"]
                results["VIX"] = {"close": float(r.get("last", 0.0)), "pct": float(r.get("percentChange", 0.0))}
        except Exception:
            pass

    # 2. Fill remaining benchmarks (USD/INR, SENSEX, or fallback NIFTY/VIX) in parallel
    fallback_map = {"NIFTY": "^NSEI", "VIX": "^INDIAVIX", "INR": "INR=X", "SENSEX": "^BSESN"}
    missing = {k: sym for k, sym in fallback_map.items() if k not in results}

    def _fetch_one(key: str, sym: str):
        try:
            hist = yf.Ticker(sym).history(period="5d", interval="1d")
            if hist is not None and len(hist) >= 2:
                curr = float(hist["Close"].iloc[-1])
                prev = float(hist["Close"].iloc[-2])
                pct = ((curr - prev) / prev) * 100.0 if prev else 0.0
                return key, {"close": curr, "pct": pct}
        except Exception:
            pass
        return key, None

    if missing:
        with ThreadPoolExecutor(max_workers=len(missing)) as pool:
            for key, payload in pool.map(lambda kv: _fetch_one(kv[0], kv[1]), missing.items()):
                if payload is not None:
                    results[key] = payload

    if results:
        _cache_set(cache_key, results)
    return results