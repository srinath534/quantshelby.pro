import time
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import requests


class NSEDirectClient:
    """
    Direct NSE India live data client using official nseindia.com JSON endpoints.
    Handles session cookie priming, headers, retries, and clean parsing for:
      - Live Equity Quotes & Fundamentals
      - Live 5-Level Market Depth (Order Book / DOM)
      - Live Indices (NIFTY 50, INDIA VIX, NIFTY BANK, Sectoral Indices)
      - Live F&O Option Chains (Equities & Indices)
      - Live Corporate Announcements / Regulatory Filings
      - Chunked Historical Equity OHLCV
    """

    BASE_URL = "https://www.nseindia.com"
    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/128.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
        "Referer": "https://www.nseindia.com/",
    }

    INDEX_NAME_MAP = {
        "^NSEI": "NIFTY 50",
        "^NSEBANK": "NIFTY BANK",
        "^CNXIT": "NIFTY IT",
        "^CNXAUTO": "NIFTY AUTO",
        "^CNXPHARMA": "NIFTY PHARMA",
        "^INDIAVIX": "INDIA VIX",
    }

    FNO_INDEX_MAP = {
        "^NSEI": "NIFTY",
        "^NSEBANK": "BANKNIFTY",
        "^CNXFIN": "FINNIFTY",
    }

    def __init__(self, timeout: int = 10):
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(self.HEADERS)
        self._cookies_primed_at = 0.0

    @staticmethod
    def clean_symbol(ticker: str) -> str:
        """Convert Yahoo-style ticker (RELIANCE.NS) to pure NSE symbol (RELIANCE)."""
        return ticker.replace(".NS", "").replace(".BO", "").strip().upper()

    def _prime_cookies(self, force: bool = False):
        """Prime NSE session cookies (required by NSE Akamai WAF)."""
        now = time.time()
        if not force and (now - self._cookies_primed_at) < 240 and self.session.cookies:
            return
        try:
            self.session.cookies.clear()
            self.session.get(self.BASE_URL, timeout=self.timeout)
            self.session.get(f"{self.BASE_URL}/option-chain", timeout=self.timeout)
            self._cookies_primed_at = time.time()
        except Exception:
            pass

    def _get_json(self, path: str, params: dict | None = None, referer: str | None = None):
        """Execute GET request against NSE API with automatic cookie refresh on 401/403."""
        self._prime_cookies()
        url = f"{self.BASE_URL}{path}"
        req_headers = {"Referer": referer or f"{self.BASE_URL}/"}

        for attempt in range(2):
            try:
                resp = self.session.get(url, params=params, headers=req_headers, timeout=self.timeout)
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code in (401, 403) and attempt == 0:
                    self._prime_cookies(force=True)
                    time.sleep(0.5)
                    continue
                return None
            except Exception:
                if attempt == 0:
                    self._prime_cookies(force=True)
                    time.sleep(0.5)
                else:
                    return None
        return None

    # ------------------------------------------------------------------
    # LIVE INDICES
    # ------------------------------------------------------------------
    def get_all_indices(self) -> dict:
        """Return dict keyed by official NSE index name (e.g., 'NIFTY 50', 'INDIA VIX')."""
        payload = self._get_json("/api/allIndices")
        if not payload or "data" not in payload:
            return {}
        return {item.get("index", "").upper(): item for item in payload["data"] if item.get("index")}

    def get_index_quote(self, ticker: str) -> dict | None:
        """Return normalized live quote dict for an NSE index ticker (e.g., '^NSEI')."""
        idx_name = self.INDEX_NAME_MAP.get(ticker, ticker.upper())
        indices = self.get_all_indices()
        row = indices.get(idx_name.upper())
        if not row:
            return None
        return {
            "source": "NSE DIRECT",
            "symbol": idx_name,
            "ltp": float(row.get("last", 0.0)),
            "open": float(row.get("open", 0.0)),
            "high": float(row.get("high", 0.0)),
            "low": float(row.get("low", 0.0)),
            "prev_close": float(row.get("previousClose", 0.0)),
            "pct_change": float(row.get("percentChange", 0.0)),
            "pe": row.get("pe"),
            "pb": row.get("pb"),
            "div_yield": row.get("dy"),
        }

    # ------------------------------------------------------------------
    # LIVE EQUITY QUOTE & 5-LEVEL MARKET DEPTH (ORDER BOOK)
    # ------------------------------------------------------------------
    def get_equity_quote(self, ticker: str) -> dict | None:
        """Fetch live equity quote, price info, and metadata directly from NSE."""
        sym = self.clean_symbol(ticker)
        referer = f"{self.BASE_URL}/get-quotes/equity?symbol={sym}"
        data = self._get_json("/api/quote-equity", params={"symbol": sym}, referer=referer)
        if not data or "priceInfo" not in data:
            return None

        pinfo = data.get("priceInfo", {})
        meta = data.get("metadata", {})
        info = data.get("info", {})
        ind_info = data.get("industryInfo", {})
        hl_week = pinfo.get("weekHighLow", {}) or {}
        intra = pinfo.get("intraDayHighLow", {}) or {}

        return {
            "source": "NSE DIRECT",
            "symbol": sym,
            "company_name": info.get("companyName", sym),
            "ltp": float(pinfo.get("lastPrice", 0.0)),
            "open": float(pinfo.get("open", 0.0)),
            "high": float(intra.get("max", 0.0)),
            "low": float(intra.get("min", 0.0)),
            "prev_close": float(pinfo.get("previousClose", 0.0)),
            "pct_change": float(pinfo.get("pChange", 0.0)),
            "vwap": float(pinfo.get("vwap", 0.0)),
            "week_high": hl_week.get("max"),
            "week_low": hl_week.get("min"),
            "pe": meta.get("pdSymbolPe"),
            "sector_pe": meta.get("pdSectorPe"),
            "sector": ind_info.get("sector") or meta.get("industry"),
            "industry": ind_info.get("basicIndustry") or ind_info.get("industry"),
            "last_update": meta.get("lastUpdateTime", ""),
        }

    def get_market_depth(self, ticker: str) -> dict | None:
        """Fetch REAL 5-level Level 2 Order Book (Bids/Asks), delivery %, and market cap from NSE."""
        sym = self.clean_symbol(ticker)
        referer = f"{self.BASE_URL}/get-quotes/equity?symbol={sym}"
        data = self._get_json(
            "/api/quote-equity", params={"symbol": sym, "section": "trade_info"}, referer=referer
        )
        if not data or "marketDeptOrderBook" not in data:
            return None

        book = data.get("marketDeptOrderBook", {})
        trade_info = book.get("tradeInfo", {}) or {}
        dp = data.get("securityWiseDP", {}) or {}

        bids = [
            {"Price": float(b.get("price", 0.0)), "Quantity": int(b.get("quantity", 0))}
            for b in book.get("bid", [])
        ]
        asks = [
            {"Price": float(a.get("price", 0.0)), "Quantity": int(a.get("quantity", 0))}
            for a in book.get("ask", [])
        ]

        return {
            "source": "NSE DIRECT",
            "bids": bids,
            "asks": asks,
            "total_buy_qty": int(book.get("totalBuyQuantity", 0)),
            "total_sell_qty": int(book.get("totalSellQuantity", 0)),
            "total_traded_volume": trade_info.get("totalTradedVolume"),
            "total_traded_value_cr": trade_info.get("totalTradedValue"),
            "market_cap_cr": trade_info.get("totalMarketCap"),
            "delivery_pct": dp.get("deliveryToTradedQuantity"),
        }

    # ------------------------------------------------------------------
    # LIVE NSE F&O OPTION CHAIN (EQUITIES & INDICES)
    # ------------------------------------------------------------------
    def get_option_chain(self, ticker: str) -> dict | None:
        """Fetch live official NSE F&O option chain for an equity or index."""
        is_index = ticker in self.FNO_INDEX_MAP or ticker.upper() in ("NIFTY", "BANKNIFTY", "FINNIFTY")
        if is_index:
            sym = self.FNO_INDEX_MAP.get(ticker, ticker.upper())
            path = "/api/option-chain-indices"
        else:
            sym = self.clean_symbol(ticker)
            path = "/api/option-chain-equities"

        payload = self._get_json(path, params={"symbol": sym}, referer=f"{self.BASE_URL}/option-chain")
        if not payload or "records" not in payload:
            return None

        records = payload["records"]
        return {
            "source": "NSE DIRECT",
            "symbol": sym,
            "underlying_value": float(records.get("underlyingValue", 0.0)),
            "timestamp": records.get("timestamp", ""),
            "expiries": records.get("expiryDates", []),
            "data": records.get("data", []),
        }

    # ------------------------------------------------------------------
    # LIVE NSE CORPORATE ANNOUNCEMENTS / REGULATORY FILINGS
    # ------------------------------------------------------------------
    def get_corporate_announcements(self, ticker: str, limit: int = 15) -> pd.DataFrame:
        """Fetch official NSE corporate filings/announcements for an equity."""
        sym = self.clean_symbol(ticker)
        data = self._get_json(
            "/api/corporate-announcements",
            params={"index": "equities", "symbol": sym},
            referer=f"{self.BASE_URL}/companies-listing/corporate-filings-announcements",
        )
        if not data or not isinstance(data, list):
            return pd.DataFrame()

        rows = []
        for item in data[:limit]:
            att = item.get("attchmntFile") or ""
            rows.append(
                {
                    "Date": item.get("an_dt", ""),
                    "Subject": item.get("desc", ""),
                    "Details": item.get("attchmntText", ""),
                    "Filing PDF": att if att.startswith("http") else (f"{self.BASE_URL}{att}" if att else "#"),
                }
            )
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # CHUNKED NSE HISTORICAL OHLCV (FOR EQUITIES)
    # ------------------------------------------------------------------
    def get_historical_equity_ohlcv(self, ticker: str, days: int = 365) -> pd.DataFrame:
        """
        Fetch official historical daily OHLCV from NSE in 85-day chunks.
        Returns DataFrame with standard columns: Open, High, Low, Close, Volume.
        """
        sym = self.clean_symbol(ticker)
        end_dt = datetime.now()
        start_dt = end_dt - timedelta(days=days)
        all_rows = []

        cursor_end = end_dt
        while cursor_end > start_dt:
            cursor_start = max(start_dt, cursor_end - timedelta(days=85))
            params = {
                "symbol": sym,
                "series": '["EQ"]',
                "from": cursor_start.strftime("%d-%m-%Y"),
                "to": cursor_end.strftime("%d-%m-%Y"),
            }
            payload = self._get_json(
                "/api/historical/cm/equity",
                params=params,
                referer=f"{self.BASE_URL}/report-detail/eq_security",
            )
            if payload and isinstance(payload.get("data"), list):
                all_rows.extend(payload["data"])
            cursor_end = cursor_start - timedelta(days=1)

        if not all_rows:
            return pd.DataFrame()

        df = pd.DataFrame(all_rows)
        rename_map = {
            "CH_TIMESTAMP": "Date",
            "CH_OPENING_PRICE": "Open",
            "CH_TRADE_HIGH_PRICE": "High",
            "CH_TRADE_LOW_PRICE": "Low",
            "CH_CLOSING_PRICE": "Close",
            "CH_TOT_TRADED_QTY": "Volume",
        }
        available = {k: v for k, v in rename_map.items() if k in df.columns}
        df = df.rename(columns=available)
        required = ["Date", "Open", "High", "Low", "Close", "Volume"]
        if not all(c in df.columns for c in required):
            return pd.DataFrame()

        df["Date"] = pd.to_datetime(df["Date"])
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df[required].dropna().drop_duplicates(subset=["Date"]).sort_values("Date").set_index("Date")
        return df