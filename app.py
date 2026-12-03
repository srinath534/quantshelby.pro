from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import io
import json
import time
import warnings
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import yfinance as yf

from data_fetcher import fetch_macro_data, fetch_nse_data, get_all_nse_tickers
from indicators import add_technical_indicators
from ml_model import AdvisoryEngine, QuantModel, AIDeskEngine
from nse_feed import NSEDirectClient
from screener import run_batch_screener

try:
    from cpp_bridge import CPP_ENABLED, run_mc_fast, run_markowitz_fast, run_risk_fast
except Exception:
    CPP_ENABLED = False
    run_mc_fast = None
    run_markowitz_fast = None
    run_risk_fast = None

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="QUANTRIX PRO // C++17 OPENMP INSTITUTIONAL TERMINAL v6.0",
    layout="wide",
    page_icon="⬛",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------------------------
# SINGLETON NSE CLIENT & HELPERS
# ------------------------------------------------------------------------------
@st.cache_resource
def get_nse_client() -> NSEDirectClient:
    return NSEDirectClient(timeout=4)


nse_client = get_nse_client()


def _safe_future(fut, default, timeout: float = 14.0):
    """Timeout-proof future unwrapper so slow network/WAF calls never crash any tab."""
    try:
        res = fut.result(timeout=timeout)
        return res if res is not None else default
    except Exception:
        return default


def set_terminal_theme():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:ital,wght@0,300;0,500;0,700;0,800;1,400&display=swap');

        .stApp {
            background-color: #020204 !important;
            color: #00F0FF !important;
            font-family: 'JetBrains Mono', monospace !important;
        }

        .main .block-container {
            padding-top: 0.8rem !important;
            padding-bottom: 2rem !important;
            padding-left: 1.2rem !important;
            padding-right: 1.2rem !important;
            max-width: 100% !important;
        }

        p, span:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded), label, div, a, li {
            font-family: 'JetBrains Mono', monospace !important;
            color: #D0D0D5 !important;
        }
        [data-testid="stIconMaterial"], .material-symbols-rounded {
            font-family: 'Material Symbols Rounded' !important;
        }

        h1, h2, h3, h4 {
            font-family: 'JetBrains Mono', monospace !important;
            color: #00F0FF !important;
            text-transform: uppercase !important;
            letter-spacing: 1.2px !important;
            font-weight: 800 !important;
            border-bottom: 1px solid #151520 !important;
            padding-bottom: 6px !important;
            margin-top: 0.8rem !important;
        }

        [data-testid="stMetric"] {
            background: linear-gradient(135deg, rgba(10, 10, 18, 0.9) 0%, rgba(3, 3, 7, 0.95) 100%) !important;
            border: 1px solid #1a1a2e !important;
            border-left: 2px solid #00F0FF !important;
            padding: 12px 16px !important;
            border-radius: 3px !important;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.7) !important;
        }
        [data-testid="stMetricValue"] {
            color: #00FF66 !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 1.65rem !important;
            font-weight: 800 !important;
            text-shadow: 0 0 12px rgba(0, 255, 102, 0.25);
        }
        [data-testid="stMetricLabel"] {
            color: #7A7A90 !important;
            font-size: 0.75rem !important;
            text-transform: uppercase !important;
            letter-spacing: 1px !important;
        }

        .stButton>button {
            background: linear-gradient(180deg, #0d0d15 0%, #050508 100%) !important;
            color: #00F0FF !important;
            border: 1px solid #00F0FF !important;
            border-radius: 2px !important;
            text-transform: uppercase !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-weight: 800 !important;
            font-size: 0.88rem !important;
            letter-spacing: 1.5px !important;
            padding: 10px 16px !important;
            box-shadow: 0 0 12px rgba(0, 240, 255, 0.1) !important;
            transition: all 0.2s ease-in-out !important;
            width: 100%;
        }
        .stButton>button:hover {
            background: #00F0FF !important;
            color: #020204 !important;
            box-shadow: 0 0 25px rgba(0, 240, 255, 0.5) !important;
        }

        [data-testid="stSidebar"] {
            background-color: #050508 !important;
            border-right: 1px solid #151520 !important;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 2px !important;
            border-bottom: 1px solid #151520 !important;
            background-color: transparent !important;
            overflow-x: auto;
            flex-wrap: nowrap;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #0a0a12 !important;
            border: 1px solid #151520 !important;
            border-bottom: none !important;
            border-radius: 2px 2px 0px 0px !important;
            color: #8888A0 !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.62rem !important;
            font-weight: 700 !important;
            padding: 6px 8px !important;
            white-space: nowrap;
        }
        .stTabs [aria-selected="true"] {
            background-color: #020204 !important;
            color: #00F0FF !important;
            border-color: #00F0FF !important;
            border-bottom: 2px solid #020204 !important;
        }

        [data-testid="stDataFrame"], div[data-testid="stTable"] {
            border: 1px solid #151520 !important;
            background-color: #050508 !important;
            border-radius: 2px !important;
        }

        .pulse-cyan {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #00F0FF;
            box-shadow: 0 0 0 rgba(0, 240, 255, 0.4);
            animation: pulse 2s infinite;
            margin-right: 6px;
        }
        @keyframes pulse {
            0% { box-shadow: 0 0 0 0 rgba(0, 240, 255, 0.7); }
            70% { box-shadow: 0 0 0 8px rgba(0, 240, 255, 0); }
            100% { box-shadow: 0 0 0 0 rgba(0, 240, 255, 0); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_currency_symbol(ticker: str, asset_class: str) -> str:
    if asset_class == "COMMODITIES" or ticker.endswith("=F"):
        return "$"
    if asset_class == "MARKET INDEX" or ticker.startswith("^"):
        return ""
    if ticker.endswith(".NS") or ticker.endswith(".BO"):
        return "₹"
    return "$"


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out.loc[:, ~out.columns.duplicated()]
    if isinstance(out.index, pd.DatetimeIndex):
        if out.index.tz is not None:
            out.index = out.index.tz_localize(None)
        out.index = out.index.normalize()
        out = out[~out.index.duplicated(keep="last")]
    return out


def extract_series(df: pd.DataFrame, col: str) -> pd.Series:
    s = df[col]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return pd.to_numeric(s, errors="coerce")


@st.cache_data(ttl=30, show_spinner=False)
def get_live_ltp(ticker: str, asset_class: str, fallback_close: float | None = None) -> tuple[float | None, str]:
    """
    Fetch live LTP directly from NSE first for equities/indices.
    Falls back to yfinance only for non-NSE commodities or if NSE WAF blocks the server IP.
    """
    if asset_class == "EQUITY" and ticker.endswith(".NS"):
        q = nse_client.get_equity_quote(ticker)
        if q and q.get("ltp", 0) > 0:
            return float(q["ltp"]), "NSE DIRECT"
    elif asset_class == "MARKET INDEX" and ticker in NSEDirectClient.INDEX_NAME_MAP:
        q = nse_client.get_index_quote(ticker)
        if q and q.get("ltp", 0) > 0:
            return float(q["ltp"]), "NSE DIRECT"

    # Fallback for commodities (GC=F, CL=F) or if NSE WAF blocks datacenter IP
    try:
        tk = yf.Ticker(ticker)
        ltp = tk.fast_info.get("last_price")
        if ltp is not None and not np.isnan(ltp) and float(ltp) > 0:
            return float(ltp), "FALLBACK FEED"
    except Exception:
        pass
    return fallback_close, "HISTORICAL CLOSE"


@st.cache_data(ttl=300, show_spinner=False)
def fetch_historical_data(ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """
    Direct NSE India First: pulls historical OHLCV directly from nseindia.com for <= 2y NSE equities,
    falls back to yfinance for > 2y/intraday/global tickers, and stitches TODAY's live NSE intraday
    candle (Open/High/Low/LTP) onto the latest bar so charts & ML models stay 100% live.
    """
    period_to_days = {"1mo": 35, "3mo": 95, "6mo": 185, "1y": 365, "2y": 730, "5y": 1825, "10y": 3650, "max": 3650}
    df_out = pd.DataFrame()
    if ticker.endswith(".NS") and interval == "1d" and period in ("1mo", "3mo", "6mo", "1y", "2y"):
        try:
            df_nse = nse_client.get_historical_equity_ohlcv(ticker, days=period_to_days[period])
            if df_nse is not None and not df_nse.empty and len(df_nse) >= 25:
                df_out = clean_ohlcv(df_nse)
        except Exception:
            df_out = pd.DataFrame()

    if df_out.empty:
        df_out = clean_ohlcv(fetch_nse_data(ticker, period=period, interval=interval))

    # Stitch live NSE intraday OHLC bar onto the tail for .NS daily charts
    if ticker.endswith(".NS") and interval == "1d" and not df_out.empty:
        try:
            q_live = nse_client.get_equity_quote(ticker)
            if q_live and float(q_live.get("ltp") or 0) > 0:
                ltp_v = float(q_live["ltp"])
                op_v = float(q_live.get("open") or ltp_v)
                hi_v = max(float(q_live.get("high") or ltp_v), ltp_v, op_v)
                lo_v = min(float(q_live.get("low") or ltp_v), ltp_v, op_v)
                today_ts = pd.Timestamp(datetime.now().date())
                last_ts = pd.Timestamp(df_out.index[-1]).normalize()
                if last_ts == today_ts:
                    df_out.iloc[-1, df_out.columns.get_loc("Open")] = op_v
                    df_out.iloc[-1, df_out.columns.get_loc("High")] = max(float(df_out["High"].iloc[-1]), hi_v)
                    df_out.iloc[-1, df_out.columns.get_loc("Low")] = min(float(df_out["Low"].iloc[-1]), lo_v)
                    df_out.iloc[-1, df_out.columns.get_loc("Close")] = ltp_v
                elif today_ts > last_ts and datetime.now().weekday() < 5:
                    new_row = pd.DataFrame(
                        {"Open": [op_v], "High": [hi_v], "Low": [lo_v], "Close": [ltp_v], "Volume": [float(df_out["Volume"].iloc[-1])]},
                        index=[today_ts],
                    )
                    df_out = pd.concat([df_out, new_row])
        except Exception:
            pass
    return df_out


@st.cache_data(ttl=60, show_spinner=False)
def load_macro_live():
    """Pull live NIFTY 50, INDIA VIX, NIFTY BANK directly from NSE allIndices; supplement USD/INR."""
    items = []
    source_tag = "NSE DIRECT"
    indices = nse_client.get_all_indices()
    for idx_name in ["NIFTY 50", "INDIA VIX", "NIFTY BANK"]:
        row = indices.get(idx_name)
        if row:
            items.append((idx_name, float(row.get("last", 0.0)), float(row.get("percentChange", 0.0))))

    # USD/INR is FX (not on NSE allIndices); fetch from macro fallback
    try:
        macro_fb = fetch_macro_data()
        if isinstance(macro_fb, dict):
            if not items:
                source_tag = "FALLBACK FEED"
                for k, lbl in [("NIFTY", "NIFTY 50"), ("VIX", "INDIA VIX")]:
                    if k in macro_fb and isinstance(macro_fb[k], dict):
                        items.append((lbl, macro_fb[k].get("close", 0.0), macro_fb[k].get("pct", 0.0)))
            if "INR" in macro_fb and isinstance(macro_fb["INR"], dict):
                items.append(("USD / INR", macro_fb["INR"].get("close", 0.0), macro_fb["INR"].get("pct", 0.0)))
    except Exception:
        pass
    return items, source_tag


@st.cache_data(ttl=86400, show_spinner=False)
def load_tickers():
    try:
        url = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            df_nse = pd.read_csv(io.StringIO(response.text))
            df_nse.columns = df_nse.columns.str.strip()
            if "SYMBOL" in df_nse.columns:
                return sorted(
                    list(set(f"{str(sym).strip()}.NS" for sym in df_nse["SYMBOL"].dropna().tolist()))
                )
    except Exception:
        pass
    return get_all_nse_tickers()


@st.cache_data(ttl=120, show_spinner=False)
def fetch_live_macro_pulse():
    """Live NSE indices + global macro benchmarks."""
    rows = []
    nse_idx = nse_client.get_all_indices()
    for idx_name in ["NIFTY 50", "NIFTY BANK", "NIFTY IT", "INDIA VIX"]:
        r = nse_idx.get(idx_name)
        if r:
            chg = float(r.get("percentChange", 0.0))
            rows.append(
                {
                    "Benchmark": idx_name,
                    "Source": "NSE DIRECT",
                    "Last": round(float(r.get("last", 0.0)), 2),
                    "1D Change (%)": round(chg, 2),
                    "Signal": "RISK-ON 🟢" if chg > 0 else ("RISK-OFF 🔴" if chg < 0 else "FLAT ⚪"),
                }
            )

    global_syms = {"USD / INR": "INR=X", "US 10Y YIELD (%)": "^TNX", "WTI CRUDE ($)": "CL=F", "GOLD FUTURES ($)": "GC=F"}
    for name, sym in global_syms.items():
        try:
            hist = yf.Ticker(sym).history(period="5d")
            if hist is not None and len(hist) >= 2:
                last_v = float(hist["Close"].iloc[-1])
                prev_v = float(hist["Close"].iloc[-2])
                chg = ((last_v - prev_v) / prev_v) * 100.0 if prev_v else 0.0
                rows.append(
                    {
                        "Benchmark": name,
                        "Source": "GLOBAL FEED",
                        "Last": round(last_v, 2),
                        "1D Change (%)": round(chg, 2),
                        "Signal": "RISK-ON 🟢" if chg > 0 else ("RISK-OFF 🔴" if chg < 0 else "FLAT ⚪"),
                    }
                )
        except Exception:
            continue
    return pd.DataFrame(rows)


@st.cache_data(ttl=600, show_spinner=False)
def fetch_fundamentals_bundle(ticker: str):
    """Fetch NSE quote, NSE market depth, and Yahoo audited financials in parallel (10m cache)."""
    nse_q, nse_depth, info, fin, bs, cf = None, None, {}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    def _get_nse_q():
        return nse_client.get_equity_quote(ticker) if ticker.endswith(".NS") else None

    def _get_nse_d():
        return nse_client.get_market_depth(ticker) if ticker.endswith(".NS") else None

    def _get_yf_all():
        tk = yf.Ticker(ticker)
        _info = tk.info if hasattr(tk, "info") else {}
        _fin = tk.financials if hasattr(tk, "financials") else pd.DataFrame()
        _bs = tk.balance_sheet if hasattr(tk, "balance_sheet") else pd.DataFrame()
        _cf = tk.cashflow if hasattr(tk, "cashflow") else pd.DataFrame()
        return _info, _fin, _bs, _cf

    with ThreadPoolExecutor(max_workers=3) as ex:
        f_q = ex.submit(_get_nse_q)
        f_d = ex.submit(_get_nse_d)
        f_y = ex.submit(_get_yf_all)
        try:
            nse_q = f_q.result(timeout=8)
        except Exception:
            nse_q = None
        try:
            nse_depth = f_d.result(timeout=8)
        except Exception:
            nse_depth = None
        try:
            info, fin, bs, cf = f_y.result(timeout=10)
        except Exception:
            pass

    return nse_q, nse_depth, info, fin, bs, cf


@st.cache_data(ttl=300, show_spinner=False)
def run_terminal_pipeline_cached(ticker: str, asset_class: str, req_period: str, interval: str, horizon_days: int):
    """Sub-second cached ML + C++17 OpenMP Monte Carlo pipeline."""
    raw_data = fetch_historical_data(ticker, period=req_period, interval=interval)
    df_ind = add_technical_indicators(raw_data) if not raw_data.empty else None
    if df_ind is None or len(df_ind) < 25:
        return None

    effective_horizon = min(horizon_days, max(1, len(df_ind) - 25))
    close_series = extract_series(df_ind, "Close")
    high_series = extract_series(df_ind, "High")
    low_series = extract_series(df_ind, "Low")

    current_price, ltp_source = get_live_ltp(
        ticker, asset_class, fallback_close=float(close_series.iloc[-1])
    )

    quant = QuantModel(n_jobs=-1)
    mae, r2, dir_acc, df_importance = quant.train_and_evaluate(df_ind, horizon=effective_horizon)
    pred = quant.predict_next_period(df_ind.iloc[-1], current_price, horizon=effective_horizon)
    simulation_matrix, mc_mean, mc_std, mc_percentiles = quant.run_monte_carlo(
        df_ind,
        horizon=effective_horizon,
        sims=10000 if CPP_ENABLED else 2500,
        tp=pred["take_profit"],
        sl=pred["stop_loss"],
    )

    returns = close_series.pct_change().dropna()
    ann_ret = float(returns.mean() * 252)
    ann_vol_dec = float(returns.std() * np.sqrt(252))
    sharpe = (ann_ret / ann_vol_dec) if ann_vol_dec > 0 else 0.0
    downside = returns[returns < 0]
    downside_vol = float(downside.std() * np.sqrt(252)) if len(downside) > 1 else 0.0
    sortino = (ann_ret / downside_vol) if downside_vol > 0 else 0.0
    cum_curve = (1.0 + returns).cumprod()
    max_dd = float(((cum_curve / cum_curve.cummax()) - 1.0).min() * 100.0) if not cum_curve.empty else 0.0
    calmar = (ann_ret * 100.0 / abs(max_dd)) if max_dd < 0 else 0.0

    tr = pd.concat(
        [
            high_series - low_series,
            (high_series - close_series.shift(1)).abs(),
            (low_series - close_series.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = float(tr.rolling(14).mean().iloc[-1]) if len(tr) >= 14 else 0.0
    realized_vol_20d = float(returns.tail(20).std() * np.sqrt(252) * 100.0) if len(returns) >= 20 else ann_vol_dec * 100.0
    sma_20_last = float(close_series.rolling(20).mean().iloc[-1]) if len(close_series) >= 20 else current_price
    std_20_last = float(close_series.rolling(20).std().iloc[-1]) if len(close_series) >= 20 else 1.0
    z_score_20 = (current_price - sma_20_last) / (std_20_last + 1e-8)

    # Precompute all chart series ONCE inside cache so zoom & overlay switches have ~0 ms latency
    ema20_full = close_series.ewm(span=20, adjust=False).mean()
    ema50_full = close_series.ewm(span=50, adjust=False).mean()
    ema200_full = close_series.ewm(span=200, adjust=False).mean()
    bb_mid_full = close_series.rolling(20).mean()
    bb_std_full = close_series.rolling(20).std()
    bb_up_full = bb_mid_full + 2.0 * bb_std_full
    bb_dn_full = bb_mid_full - 2.0 * bb_std_full
    vol_series = extract_series(df_ind, "Volume")
    tp_ser = (high_series + low_series + close_series) / 3.0
    vwap_20_full = (tp_ser * vol_series).rolling(20).sum() / (vol_series.rolling(20).sum() + 1e-8)
    vol_ma20_full = vol_series.rolling(20).mean()
    delta_c = close_series.diff()
    gain_c = delta_c.clip(lower=0).rolling(window=14).mean()
    loss_c = (-delta_c.clip(upper=0)).rolling(window=14).mean()
    rsi_full = 100.0 - (100.0 / (1.0 + (gain_c / (loss_c + 1e-8))))
    ema12_c = close_series.ewm(span=12).mean()
    ema26_c = close_series.ewm(span=26).mean()
    macd_full = ema12_c - ema26_c
    sig_full = macd_full.ewm(span=9).mean()
    hist_full = macd_full - sig_full

    return {
        "ticker": ticker,
        "ltp_source": ltp_source,
        "horizon": effective_horizon,
        "current_price": current_price,
        "pred": pred,
        "metrics": {"r2": r2, "dir_acc": dir_acc, "mae": mae},
        "recent_data": df_ind.tail(5),
        "mc_data": {"mean": mc_mean, "std": mc_std},
        "df_importance": df_importance,
        "mc_percentiles": mc_percentiles,
        "simulation_matrix": simulation_matrix,
        "ann_vol": ann_vol_dec * 100.0,
        "realized_vol_20d": realized_vol_20d,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_dd": max_dd,
        "calmar": calmar,
        "atr_14": atr_14,
        "z_score_20": z_score_20,
        "df_ind": df_ind,
        "mc_engine": getattr(quant, "last_mc_engine", "C++17 OpenMP" if CPP_ENABLED else "NumPy Fallback"),
        "mc_summary": getattr(quant, "last_mc_summary", {}),
        "ensemble_weights": list(getattr(quant, "ensemble_weights", [0.50, 0.30, 0.20])),
        "chart_cache": {
            "ema20": ema20_full,
            "ema50": ema50_full,
            "ema200": ema200_full,
            "bb_up": bb_up_full,
            "bb_dn": bb_dn_full,
            "vwap20": vwap_20_full,
            "vol_ma20": vol_ma20_full,
            "rsi": rsi_full,
            "macd": macd_full,
            "sig": sig_full,
            "hist": hist_full,
        },
    }


set_terminal_theme()

# ------------------------------------------------------------------------------
# HEADER & LIVE NSE MACRO BENCHMARKS
# ------------------------------------------------------------------------------
macro_items, macro_source = load_macro_live()

_eng_badge_text = "ENGINE: C++17 OPENMP" if CPP_ENABLED else "ENGINE: NUMPY FALLBACK"
_eng_badge_color = "#00FF66" if CPP_ENABLED else "#FFCC00"
_eng_badge_bg = "rgba(0,255,102,0.10)" if CPP_ENABLED else "rgba(255,204,0,0.10)"

st.markdown(
    f"""
<div style="background: linear-gradient(90deg, #0a0a12 0%, #020204 100%); border: 1px solid #1a1a2e; border-left: 4px solid #00F0FF; padding: 12px 20px; margin-bottom: 16px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
    <div>
        <span style="font-size: 1.3rem; font-weight: 800; color: #00F0FF; letter-spacing: 1.5px;">⬛ QUANTRIX PRO</span>
        <span style="font-size: 0.82rem; color: #00FF66; margin-left: 14px; font-weight: 700; letter-spacing: 1px;">// C++17 OPENMP INSTITUTIONAL TERMINAL v6.0</span>
    </div>
    <div style="display: flex; align-items: center; gap: 10px;">
        <span style="background-color: {_eng_badge_bg}; color: {_eng_badge_color}; border: 1px solid {_eng_badge_color}; font-size: 0.70rem; font-weight: 800; padding: 3px 10px; letter-spacing: 1px;">⚡ {_eng_badge_text}</span>
        <span class="pulse-cyan"></span>
        <span style="background-color: rgba(0,240,255,0.1); color: #00F0FF; border: 1px solid #00F0FF; font-size: 0.70rem; font-weight: 800; padding: 3px 10px; letter-spacing: 1px;">FEED: {macro_source}</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown("### 🌐 LIVE NSE & GLOBAL MACRO BENCHMARKS")
if macro_items:
    macro_cols = st.columns(len(macro_items))
    for col, (label, close_v, pct_v) in zip(macro_cols, macro_items):
        col.metric(label, f"{close_v:,.2f}", f"{pct_v:+.2f}%")
else:
    st.warning("SYSTEM ALERT: Macro benchmark feed temporarily unavailable.")

st.markdown("---")

# ------------------------------------------------------------------------------
# SIDEBAR CONFIGURATION
# ------------------------------------------------------------------------------
nse_symbols = load_tickers()

st.sidebar.markdown("## ⚙️ CMD: CONFIG ENGINE")

horizon_options = {
    "T+1 (Day)": 1,
    "T+5 (Swing)": 5,
    "T+21 (Monthly)": 21,
    "T+63 (Quarterly)": 63,
    "T+126 (6 Months)": 126,
    "T+252 (1 Year)": 252,
    "T+504 (2 Years)": 504,
}

mode = st.sidebar.radio("> FORECAST HORIZON", list(horizon_options.keys()))
horizon_days = horizon_options[mode]
interval = "1d"
default_period = "max" if horizon_days >= 252 else ("5y" if horizon_days >= 21 else "2y")

asset_class = st.sidebar.radio("> UNIVERSE SELECTOR", ["EQUITY", "MARKET INDEX", "COMMODITIES"])

if asset_class == "EQUITY":
    default_idx = nse_symbols.index("RELIANCE.NS") if "RELIANCE.NS" in nse_symbols else 0
    selected_stock = st.sidebar.selectbox("> ASSET TICKER", nse_symbols, index=default_idx)
elif asset_class == "MARKET INDEX":
    nse_indices = {
        "NIFTY 50": "^NSEI",
        "NIFTY BANK": "^NSEBANK",
        "NIFTY IT": "^CNXIT",
        "NIFTY AUTO": "^CNXAUTO",
        "NIFTY PHARMA": "^CNXPHARMA",
        "BSE SENSEX": "^BSESN",
    }
    selected_stock = nse_indices[st.sidebar.selectbox("> INDEX TICKER", list(nse_indices.keys()))]
else:
    commodities_dict = {"Gold Futures (GC=F)": "GC=F", "Silver Futures (SI=F)": "SI=F", "WTI Crude (CL=F)": "CL=F"}
    selected_stock = commodities_dict[st.sidebar.selectbox("> COMMODITY TICKER", list(commodities_dict.keys()))]

cur_sym = get_currency_symbol(selected_stock, asset_class)

period = st.sidebar.select_slider(
    "> HISTORICAL LOOKBACK", options=["1y", "2y", "5y", "10y", "max"], value=default_period
)

(
    tab_terminal,
    tab_aidesk,
    tab_advisory,
    tab_explain,
    tab_monte,
    tab_screener,
    tab_nlp,
    tab_f8,
    tab_quant_risk,
    tab_port_opt,
) = st.tabs(
    [
        "[1] TERM",
        "[2] AI",
        "[3] ADV",
        "[4] XAI",
        "[5] MC",
        "[6] BLK",
        "[7] NLP",
        "[8] SCR",
        "[9] RSK",
        "[10] POR",
    ]
)

# ------------------------------------------------------------------------------
# [1] TERMINAL TAB — ZERO-LATENCY LIVE RUNNING INSTITUTIONAL PRO DESK
# ------------------------------------------------------------------------------
def _fetch_instant_tick(ticker: str, asset_class_val: str, fallback_px: float):
    """Direct uncached live NSE India poll (LTP, % Chg, O/H/L, VWAP, Circuits, Best Bid/Ask, Buy/Sell Pressure)."""
    t0 = time.perf_counter()
    meta_out = {"open": None, "high": None, "low": None, "vwap": None, "lower_cp": None, "upper_cp": None, "bid": None, "ask": None, "buy_pct": None}
    try:
        if asset_class_val == "EQUITY" and ticker.endswith(".NS"):
            pure_s = ticker.replace(".NS", "").strip().upper()
            ref = f"https://www.nseindia.com/get-quotes/equity?symbol={pure_s}"
            raw_q = nse_client._get_json("/api/quote-equity", params={"symbol": pure_s}, referer=ref)
            if isinstance(raw_q, dict) and "priceInfo" in raw_q:
                pi = raw_q.get("priceInfo", {}) or {}
                ih = pi.get("intraDayHighLow", {}) or {}
                ltp_v = float(pi.get("lastPrice") or 0.0)
                if ltp_v > 0:
                    pchg_v = float(pi.get("pChange") or 0.0)
                    meta_out["open"] = float(pi.get("open") or 0.0) or None
                    meta_out["high"] = float(ih.get("max") or 0.0) or None
                    meta_out["low"] = float(ih.get("min") or 0.0) or None
                    meta_out["vwap"] = float(pi.get("vwap") or 0.0) or None
                    meta_out["lower_cp"] = pi.get("lowerCP")
                    meta_out["upper_cp"] = pi.get("upperCP")
                    raw_t = nse_client._get_json("/api/quote-equity", params={"symbol": pure_s, "section": "trade_info"}, referer=ref)
                    if isinstance(raw_t, dict) and "marketDeptOrderBook" in raw_t:
                        bk = raw_t.get("marketDeptOrderBook", {}) or {}
                        bids, asks = bk.get("bid") or [], bk.get("ask") or []
                        if bids and float(bids[0].get("price") or 0) > 0:
                            meta_out["bid"] = f"{float(bids[0]['price']):,.2f} ({int(bids[0].get('quantity', 0)):,})"
                        if asks and float(asks[0].get("price") or 0) > 0:
                            meta_out["ask"] = f"{float(asks[0]['price']):,.2f} ({int(asks[0].get('quantity', 0)):,})"
                        tbq, tsq = int(bk.get("totalBuyQuantity") or 0), int(bk.get("totalSellQuantity") or 0)
                        if (tbq + tsq) > 0:
                            meta_out["buy_pct"] = round(tbq / (tbq + tsq) * 100.0, 1)
                    return ltp_v, pchg_v, "NSE INDIA LIVE", (time.perf_counter() - t0) * 1000.0, meta_out
        elif asset_class_val == "MARKET INDEX" and ticker in NSEDirectClient.INDEX_NAME_MAP:
            q = nse_client.get_index_quote(ticker)
            if q and q.get("ltp", 0) > 0:
                meta_out["open"] = q.get("open")
                meta_out["high"] = q.get("high")
                meta_out["low"] = q.get("low")
                return float(q["ltp"]), float(q.get("pct_change", 0.0)), "NSE INDIA LIVE", (time.perf_counter() - t0) * 1000.0, meta_out
        tk = yf.Ticker(ticker)
        fi = tk.fast_info
        ltp = fi.get("last_price")
        prev = fi.get("previous_close")
        if ltp is not None and not np.isnan(ltp) and float(ltp) > 0:
            pchg = ((float(ltp) - float(prev)) / float(prev) * 100.0) if (prev and float(prev) > 0) else 0.0
            return float(ltp), pchg, "LIVE FEED", (time.perf_counter() - t0) * 1000.0, meta_out
    except Exception:
        pass
    return float(fallback_px), 0.0, "CACHED SPOT", (time.perf_counter() - t0) * 1000.0, meta_out


with tab_terminal:
    # Top Control Strip: Live Stream Toggle + Refresh Cadence + Zero-Latency Force Refresh
    tc1, tc2, tc3, tc4 = st.columns([0.28, 0.22, 0.25, 0.25])
    with tc1:
        live_stream_on = st.toggle("🔴 LIVE RUNNING TICKER", value=True, key="term_live_toggle")
    with tc2:
        tick_sec = st.selectbox("POLL CADENCE", [3, 5, 10, 15], index=0, format_func=lambda x: f"Every {x}s", key="term_poll_sec")
    with tc3:
        auto_run_on = st.toggle("⚡ ZERO-LATENCY AUTO-RUN", value=True, key="term_autorun_toggle")
    with tc4:
        force_refresh = st.button("↻ FORCE RECOMPUTE", type="primary")

    req_period = "10y" if (horizon_days >= 252 and period in ["1y", "2y"]) else period
    if force_refresh:
        run_terminal_pipeline_cached.clear()
        fetch_historical_data.clear()
        load_macro_live.clear()

    cache_key_match = (
        "advisory_data" in st.session_state
        and st.session_state["advisory_data"].get("ticker") == selected_stock
        and st.session_state["advisory_data"].get("mode") == mode
        and st.session_state["advisory_data"].get("req_period") == req_period
    )

    if force_refresh or (auto_run_on and not cache_key_match):
        t_start = time.perf_counter()
        pipe_res = run_terminal_pipeline_cached(selected_stock, asset_class, req_period, interval, horizon_days)
        if pipe_res is None:
            st.error(f"ERR: Insufficient historical blocks retrieved for ticker `{selected_stock}`.")
        else:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            pipe_res = dict(pipe_res)
            pipe_res["currency"] = cur_sym
            pipe_res["mode"] = mode
            pipe_res["req_period"] = req_period
            pipe_res["total_latency_ms"] = elapsed_ms
            st.session_state["advisory_data"] = pipe_res

    if "advisory_data" in st.session_state and st.session_state["advisory_data"].get("ticker") == selected_stock:
        data = st.session_state["advisory_data"]
        df_ind, current_price, pred = data["df_ind"], data["current_price"], data["pred"]
        dir_acc, mc_mean, mode_saved = data["metrics"]["dir_acc"], data["mc_data"]["mean"], data.get("mode", mode)
        c_sym = data.get("currency", cur_sym)
        ltp_src = data.get("ltp_source", "NSE DIRECT")
        win_prob = dir_acc if dir_acc <= 1.0 else (dir_acc / 100.0)
        lat_ms = data.get("total_latency_ms", 0.0)

        # Isolated Live-Running Tick Fragment (updates every N seconds with ZERO chart/ML rerun!)
        def _render_live_tick_strip():
            prev_key = f"prev_tick_{selected_stock}"
            if live_stream_on:
                live_px, live_pchg, live_src, poll_ms, live_meta = _fetch_instant_tick(selected_stock, asset_class, current_price)
            else:
                live_px, live_pchg, live_src, poll_ms, live_meta = float(current_price), 0.0, "PAUSED", 0.0, {}

            prev_px = st.session_state.get(prev_key, live_px)
            tick_diff = live_px - prev_px
            st.session_state[prev_key] = live_px

            tp_dist_pct = ((pred["take_profit"] - live_px) / (live_px + 1e-8)) * 100.0
            sl_dist_pct = ((live_px - pred["stop_loss"]) / (live_px + 1e-8)) * 100.0
            ts_now = datetime.now().strftime("%H:%M:%S")
            tick_color = "#00FF66" if live_pchg >= 0 else "#FF3366"
            tick_arrow = "▲" if tick_diff > 0 else ("▼" if tick_diff < 0 else "•")
            pulse_dot = '<span class="pulse-cyan"></span>' if live_stream_on else "⏸ "

            nse_sub_parts = []
            if live_meta.get("open"):
                nse_sub_parts.append(f'<span><span style="color:#94A3B8 !important;">O/H/L:</span> <b style="color:#FFFFFF !important;">{c_sym}{live_meta["open"]:,.2f} / {c_sym}{(live_meta.get("high") or live_px):,.2f} / {c_sym}{(live_meta.get("low") or live_px):,.2f}</b></span>')
            if live_meta.get("vwap"):
                nse_sub_parts.append(f'<span><span style="color:#94A3B8 !important;">VWAP:</span> <b style="color:#38BDF8 !important;">{c_sym}{live_meta["vwap"]:,.2f}</b></span>')
            if live_meta.get("lower_cp") and live_meta.get("upper_cp"):
                nse_sub_parts.append(f'<span><span style="color:#94A3B8 !important;">CIRCUITS:</span> <b style="color:#FACC15 !important;">{live_meta["lower_cp"]}–{live_meta["upper_cp"]}</b></span>')
            if live_meta.get("bid") and live_meta.get("ask"):
                nse_sub_parts.append(f'<span><span style="color:#94A3B8 !important;">BID/ASK:</span> <b style="color:#00FF88 !important;">{live_meta["bid"]}</b> | <b style="color:#FF5C8A !important;">{live_meta["ask"]}</b></span>')
            if live_meta.get("buy_pct") is not None:
                bp = live_meta["buy_pct"]
                bp_col = "#00FF88" if bp >= 50 else "#FF5C8A"
                nse_sub_parts.append(f'<span><span style="color:#94A3B8 !important;">BUY FLOW:</span> <b style="color:{bp_col} !important;">{bp:.1f}%</b></span>')

            sub_row_html = (
                f'<div style="width:100%; border-top:1px solid #1E293B; padding-top:6px; margin-top:4px; font-size:0.74rem; display:flex; flex-wrap:wrap; gap:14px;">{"".join(nse_sub_parts)}</div>'
                if nse_sub_parts else ""
            )

            tape_html = (
                '<div style="background: linear-gradient(90deg, #060914 0%, #020308 100%); border: 1px solid #00F0FF; padding: 10px 16px; margin: 6px 0 12px 0; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;">'
                '<div style="display:flex; align-items:center; gap:10px;">'
                f'{pulse_dot}'
                f'<span style="font-size:0.74rem; color:#94A3B8 !important; font-weight:700;">LIVE TAPE [{ts_now}]</span>'
                f'<span style="font-size:1.25rem; font-weight:800; color:{tick_color} !important;">{c_sym}{live_px:,.2f}</span>'
                f'<span style="font-size:0.82rem; font-weight:700; color:{tick_color} !important;">{tick_arrow} {tick_diff:+.2f} ({live_pchg:+.2f}%)</span>'
                '</div>'
                '<div style="font-size:0.76rem; display:flex; flex-wrap:wrap; gap:14px;">'
                f'<span><span style="color:#94A3B8 !important;">TO TP:</span> <b style="color:#00FF66 !important;">{tp_dist_pct:+.2f}%</b></span>'
                f'<span><span style="color:#94A3B8 !important;">SL CUSHION:</span> <b style="color:#FF3366 !important;">{sl_dist_pct:+.2f}%</b></span>'
                f'<span><span style="color:#94A3B8 !important;">FEED:</span> <b style="color:#00F0FF !important;">{live_src}</b></span>'
                f'<span><span style="color:#94A3B8 !important;">POLL:</span> <b style="color:#00FF66 !important;">{poll_ms:.0f} ms</b></span>'
                f'<span><span style="color:#94A3B8 !important;">PIPELINE:</span> <b style="color:#00FF66 !important;">{lat_ms:.0f} ms</b></span>'
                '</div>'
                f'{sub_row_html}'
                '</div>'
            )
            st.markdown(tape_html, unsafe_allow_html=True)

        if hasattr(st, "fragment"):
            _live_frag = st.fragment(run_every=tick_sec if live_stream_on else None)(_render_live_tick_strip)
            _live_frag()
        else:
            _render_live_tick_strip()

        open_ser = extract_series(df_ind, "Open")
        high_ser = extract_series(df_ind, "High")
        low_ser = extract_series(df_ind, "Low")
        close_ser = extract_series(df_ind, "Close")
        vol_ser = extract_series(df_ind, "Volume")

        # Pull precomputed chart series from cache (0 ms!)
        cc = data.get("chart_cache", {})
        ema20_full = cc.get("ema20", close_ser.ewm(span=20, adjust=False).mean())
        ema50_full = cc.get("ema50", close_ser.ewm(span=50, adjust=False).mean())
        ema200_full = cc.get("ema200", close_ser.ewm(span=200, adjust=False).mean())
        e20, e50, e200 = float(ema20_full.iloc[-1]), float(ema50_full.iloc[-1]), float(ema200_full.iloc[-1])

        if current_price > e20 > e50 > e200:
            regime_badge = "STRONG BULL TREND 🟢"
            regime_color = "#00FF66"
        elif current_price < e20 < e50 < e200:
            regime_badge = "STRONG BEAR TREND 🔴"
            regime_color = "#FF3366"
        elif current_price > e50:
            regime_badge = "BULLISH BIAS 🟢"
            regime_color = "#00F0FF"
        else:
            regime_badge = "CHOPPY / MEAN-REVERTING 🟡"
            regime_color = "#FFB000"

        # Top Regime & Telemetry Ribbon
        st.markdown(
            f"""
            <div style="background: linear-gradient(90deg, rgba(0,240,255,0.08) 0%, rgba(5,5,10,0.95) 100%);
                        border: 1px solid #1a1a2e; border-left: 3px solid {regime_color};
                        padding: 10px 16px; margin: 4px 0 12px 0;
                        display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;">
                <div>
                    <span style="font-size: 0.72rem; color: #7A7A90;">MARKET REGIME:</span>
                    <span style="font-size: 0.88rem; font-weight: 800; color: {regime_color}; margin-left: 6px;">{regime_badge}</span>
                </div>
                <div style="font-size: 0.78rem;">
                    <span style="color:#7A7A90;">MC ENGINE:</span> <b style="color:#00FF66;">{data.get('mc_engine', 'C++17')}</b> &nbsp;|&nbsp;
                    <span style="color:#7A7A90;">ATR(14):</span> <b style="color:#00FF66;">{c_sym}{data.get('atr_14', 0):,.2f}</b> &nbsp;|&nbsp;
                    <span style="color:#7A7A90;">20D VOL:</span> <b style="color:#00F0FF;">{data.get('realized_vol_20d', 0):.1f}%</b> &nbsp;|&nbsp;
                    <span style="color:#7A7A90;">Z-SCORE(20):</span> <b style="color:#FFB000;">{data.get('z_score_20', 0):+.2f}σ</b> &nbsp;|&nbsp;
                    <span style="color:#7A7A90;">SHARPE:</span> <b style="color:#00FF66;">{data.get('sharpe', 0):.2f}</b> &nbsp;|&nbsp;
                    <span style="color:#7A7A90;">SORTINO:</span> <b style="color:#00FF66;">{data.get('sortino', 0):.2f}</b> &nbsp;|&nbsp;
                    <span style="color:#7A7A90;">MAX DD:</span> <b style="color:#FF3366;">{data.get('max_dd', 0):.1f}%</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Core Signal KPI Row
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("LTP SPOT", f"{c_sym}{current_price:,.2f}", ltp_src)
        col2.metric("SIGNAL", pred["signal"])
        col3.metric(
            f"TARGET ({mode_saved})",
            f"{c_sym}{pred['predicted_close']:,.2f}",
            f"{pred['expected_move_pct']:+.2f}%",
        )
        col4.metric("AI CONFIDENCE", f"{pred['ai_confidence']:.1f}%")
        col5.metric("WIN RATE (OOS)", f"{win_prob * 100:.1f}%")

        # Risk / Reward & Kelly Position Sizing Desk (Instant 0-ms Recalc)
        risk_per_share = abs(current_price - pred["stop_loss"])
        reward_per_share = abs(pred["take_profit"] - current_price)
        rr = (reward_per_share / risk_per_share) if risk_per_share > 0 else 0.0
        kelly_full = (win_prob - ((1.0 - win_prob) / rr)) if rr > 0 else 0.0
        half_kelly_pct = max(0.0, min(25.0, (kelly_full * 0.5) * 100.0))
        expectancy_r = (win_prob * rr) - (1.0 - win_prob)

        t1, t2, t3, t4 = st.columns(4)
        t1.success(f">> TAKE PROFIT: {c_sym}{pred['take_profit']:,.2f}")
        t2.error(f">> STOP LOSS: {c_sym}{pred['stop_loss']:,.2f}")
        t3.info(f">> RISK / REWARD: 1 : {rr:.2f} | EXP: {expectancy_r:+.2f}R")
        t4.info(f">> HALF-KELLY CAP: {half_kelly_pct:.1f}% OF EQUITY")

        with st.expander("⚡ INSTITUTIONAL EXECUTION & POSITION SIZING CALCULATOR", expanded=False):
            ps1, ps2, ps3, ps4, ps5 = st.columns([1.2, 1.0, 1.0, 1.0, 1.0])
            with ps1:
                account_cap = st.number_input(
                    f"Desk Capital ({c_sym or 'Pts'})",
                    min_value=1000.0,
                    value=100000.0,
                    step=10000.0,
                    key="term_desk_cap",
                )
            with ps2:
                risk_pct = st.slider("Risk / Trade (%)", 0.25, 5.0, 1.0, 0.25, key="term_risk_pct")
            max_risk_amt = account_cap * (risk_pct / 100.0)
            qty = int(max_risk_amt // risk_per_share) if risk_per_share > 0 else 0
            deployed = qty * current_price
            est_profit = qty * reward_per_share
            ps3.metric("POSITION SIZE", f"{qty:,} sh")
            ps4.metric("CAPITAL DEPLOYED", f"{c_sym}{deployed:,.0f}", f"{(deployed / account_cap) * 100:.1f}% eq")
            ps5.metric("EST. TP P&L", f"+{c_sym}{est_profit:,.0f}", f"Risk: -{c_sym}{max_risk_amt:,.0f}")

        # Interactive Zero-Latency Chart Controls (Precomputed Arrays + WebGL Scattergl)
        st.markdown("---")
        ctrl1, ctrl2 = st.columns([0.38, 0.62])
        with ctrl1:
            zoom_choice = st.radio(
                "CHART RANGE",
                ["1M", "3M", "6M", "1Y", "ALL"],
                index=2,
                horizontal=True,
                key="term_zoom_range",
            )
        with ctrl2:
            overlays = st.multiselect(
                "INSTITUTIONAL OVERLAYS",
                ["EMA Ribbon (20/50/200)", "Bollinger Bands (20,2σ)", "Rolling VWAP", "AI Forecast Cone", "Auto S/R Pivots"],
                default=["EMA Ribbon (20/50/200)", "Bollinger Bands (20,2σ)", "AI Forecast Cone"],
                key="term_overlays",
            )

        zoom_bars = {"1M": 22, "3M": 65, "6M": 130, "1Y": 252, "ALL": len(df_ind)}
        n_bars = min(len(df_ind), zoom_bars[zoom_choice])
        sl = slice(-n_bars, None)

        x_idx = df_ind.index[sl]
        o_v, h_v, l_v, c_v, v_v = open_ser.iloc[sl], high_ser.iloc[sl], low_ser.iloc[sl], close_ser.iloc[sl], vol_ser.iloc[sl]

        fig = make_subplots(
            rows=4,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.02,
            row_heights=[0.56, 0.14, 0.15, 0.15],
        )
        C_UP, C_DOWN, C_CYAN = "#00FF66", "#FF3366", "#00F0FF"

        fig.add_trace(
            go.Candlestick(
                x=x_idx,
                open=o_v,
                high=h_v,
                low=l_v,
                close=c_v,
                name="Price",
                increasing_line_color=C_UP,
                decreasing_line_color=C_DOWN,
                increasing_fillcolor="rgba(0, 255, 102, 0.75)",
                decreasing_fillcolor="rgba(255, 51, 102, 0.75)",
            ),
            row=1,
            col=1,
        )

        if "EMA Ribbon (20/50/200)" in overlays:
            fig.add_trace(go.Scattergl(x=x_idx, y=ema20_full.iloc[sl], line=dict(color="#00F0FF", width=1.2), name="EMA 20"), row=1, col=1)
            fig.add_trace(go.Scattergl(x=x_idx, y=ema50_full.iloc[sl], line=dict(color="#FFB000", width=1.3), name="EMA 50"), row=1, col=1)
            fig.add_trace(go.Scattergl(x=x_idx, y=ema200_full.iloc[sl], line=dict(color="#A855F7", width=1.5), name="EMA 200"), row=1, col=1)

        if "Bollinger Bands (20,2σ)" in overlays:
            bb_up = cc.get("bb_up", close_ser.rolling(20).mean() + 2.0 * close_ser.rolling(20).std()).iloc[sl]
            bb_dn = cc.get("bb_dn", close_ser.rolling(20).mean() - 2.0 * close_ser.rolling(20).std()).iloc[sl]
            fig.add_trace(go.Scatter(x=x_idx, y=bb_up, line=dict(color="rgba(0,240,255,0.35)", width=1, dash="dot"), name="BB Upper"), row=1, col=1)
            fig.add_trace(
                go.Scatter(
                    x=x_idx, y=bb_dn, fill="tonexty", fillcolor="rgba(0,240,255,0.06)",
                    line=dict(color="rgba(0,240,255,0.35)", width=1, dash="dot"), name="BB Lower",
                ),
                row=1, col=1,
            )

        if "Rolling VWAP" in overlays:
            vwap_20 = cc.get("vwap20", close_ser).iloc[sl]
            fig.add_trace(go.Scattergl(x=x_idx, y=vwap_20, line=dict(color="#FACC15", width=1.4, dash="dashdot"), name="VWAP 20D"), row=1, col=1)

        if "Auto S/R Pivots" in overlays and len(h_v) >= 20:
            fig.add_hline(y=float(h_v.tail(60).max()), line_dash="dot", line_color="rgba(255,176,0,0.6)", annotation_text="RES", row=1, col=1)
            fig.add_hline(y=float(l_v.tail(60).min()), line_dash="dot", line_color="rgba(0,240,255,0.6)", annotation_text="SUP", row=1, col=1)

        if "AI Forecast Cone" in overlays and data.get("mc_percentiles"):
            pcts = data["mc_percentiles"]
            med_path = list(pcts.get("median", pcts.get("p50", list(pcts.values())[0])))
            p95_path = list(pcts.get("p95", med_path))
            p5_path = list(pcts.get("p5", med_path))
            if len(med_path) > 1:
                last_dt = pd.to_datetime(x_idx[-1])
                future_dates = pd.bdate_range(start=last_dt, periods=len(med_path))
                fig.add_trace(
                    go.Scatter(
                        x=list(future_dates) + list(future_dates)[::-1],
                        y=p95_path + p5_path[::-1],
                        fill="toself",
                        fillcolor="rgba(0, 240, 255, 0.14)",
                        line=dict(color="rgba(0, 240, 255, 0)"),
                        name="AI 95% Cone",
                    ),
                    row=1, col=1,
                )
                fig.add_trace(go.Scatter(x=future_dates, y=med_path, line=dict(color=C_CYAN, width=2, dash="dash"), name="AI Median Path"), row=1, col=1)

        fig.add_hline(y=pred["take_profit"], line_dash="dash", line_color=C_UP, annotation_text="TP", row=1, col=1)
        fig.add_hline(y=pred["stop_loss"], line_dash="dash", line_color=C_DOWN, annotation_text="SL", row=1, col=1)
        fig.add_hline(y=mc_mean, line_dash="dot", line_color=C_CYAN, annotation_text="MC MEAN", row=1, col=1)

        # Pane 2: Volume + Precomputed 20D Volume MA
        vol_colors = np.where(c_v < o_v, "rgba(255,51,102,0.55)", "rgba(0,255,102,0.55)")
        vol_ma20 = cc.get("vol_ma20", vol_ser.rolling(20).mean()).iloc[sl]
        fig.add_trace(go.Bar(x=x_idx, y=v_v, marker_color=vol_colors.tolist(), name="Volume"), row=2, col=1)
        fig.add_trace(go.Scattergl(x=x_idx, y=vol_ma20, line=dict(color="#FFB000", width=1.2), name="Vol MA20"), row=2, col=1)

        # Pane 3: Precomputed RSI 14
        rsi = cc.get("rsi", close_ser * 0 + 50.0).iloc[sl]
        fig.add_trace(go.Scattergl(x=x_idx, y=rsi, line=dict(color=C_CYAN, width=1.5), name="RSI 14"), row=3, col=1)
        fig.add_hrect(y0=70, y1=100, fillcolor="rgba(255,51,102,0.08)", line_width=0, row=3, col=1)
        fig.add_hrect(y0=0, y1=30, fillcolor="rgba(0,255,102,0.08)", line_width=0, row=3, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color=C_DOWN, row=3, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color=C_UP, row=3, col=1)

        # Pane 4: Precomputed MACD + Signal + 4-Color Histogram
        macd = cc.get("macd", close_ser * 0).iloc[sl]
        sig_line = cc.get("sig", close_ser * 0).iloc[sl]
        macd_hist = cc.get("hist", close_ser * 0).iloc[sl]
        hist_diff = macd_hist.diff().fillna(0)
        hist_colors = [
            "#00FF66" if (h >= 0 and d >= 0) else
            ("rgba(0,255,102,0.38)" if h >= 0 else
            ("#FF3366" if d <= 0 else "rgba(255,51,102,0.38)"))
            for h, d in zip(macd_hist, hist_diff)
        ]
        fig.add_trace(go.Bar(x=x_idx, y=macd_hist, marker_color=hist_colors, name="MACD Hist"), row=4, col=1)
        fig.add_trace(go.Scattergl(x=x_idx, y=macd, line=dict(color=C_CYAN, width=1.2), name="MACD"), row=4, col=1)
        fig.add_trace(go.Scattergl(x=x_idx, y=sig_line, line=dict(color="#FFB000", width=1.2), name="Signal"), row=4, col=1)

        fig.update_layout(
            template="plotly_dark",
            plot_bgcolor="#020204",
            paper_bgcolor="#020204",
            height=860,
            margin=dict(l=8, r=8, t=12, b=10),
            xaxis_rangeslider_visible=False,
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=10)),
            font=dict(family="JetBrains Mono", size=11, color=C_CYAN),
            hovermode="x unified",
            xaxis=dict(showgrid=True, gridcolor="#151520"),
            yaxis=dict(showgrid=True, gridcolor="#151520", side="right"),
            yaxis2=dict(showgrid=True, gridcolor="#151520", side="right"),
            yaxis3=dict(showgrid=True, gridcolor="#151520", side="right", range=[0, 100]),
            yaxis4=dict(showgrid=True, gridcolor="#151520", side="right"),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Enable ⚡ ZERO-LATENCY AUTO-RUN or click ↻ FORCE RECOMPUTE to load the terminal.")

# ------------------------------------------------------------------------------
# [2] AI DESK TAB — ULTRA-LOW-LATENCY 1-CALL NSE LIVE SNAPSHOT + 3-MODE TOP-10 ENGINE
#     (INTRADAY TOP 10 BUY + TOP 10 SELL | SWING TOP 10 BUY | LONG-TERM TOP 10 BUY)
# ------------------------------------------------------------------------------
@st.cache_data(ttl=120, show_spinner=False)
def _fetch_nse_live_universe_snapshot(index_name: str) -> tuple[pd.DataFrame, str]:
    """
    SINGLE-HTTP-CALL live NSE market snapshot (~150–300 ms for 500–750 stocks!).
    Uses nse_client._get_json('/api/equity-stockIndices', params={'index': index_name})
    so BASE_URL is never duplicated.
    """
    rows = []
    feed_source = f"LIVE NSE INDIA ({index_name})"
    try:
        payload = nse_client._get_json(
            "/api/equity-stockIndices",
            params={"index": index_name},
            referer="https://www.nseindia.com/market-data/live-equity-market",
        )
        data_list = payload.get("data", []) if isinstance(payload, dict) else []
        for item in data_list:
            sym = str(item.get("symbol", "")).strip()
            if not sym or sym.upper() == index_name.upper() or " " in sym:
                continue
            ltp = float(item.get("lastPrice", 0) or 0)
            if ltp < 25.0:
                continue
            p_chg = float(item.get("pChange", 0) or 0)
            d30 = float(item.get("perChange30d", 0) or 0)
            d365 = float(item.get("perChange365d", 0) or 0)
            vol = float(item.get("totalTradedVolume", 0) or 0)
            val_cr = float(item.get("totalTradedValue", 0) or 0) / 1e7
            if val_cr <= 0:
                val_cr = (ltp * vol) / 1e7
            yr_hi = float(item.get("yearHigh", ltp) or ltp)
            yr_lo = float(item.get("yearLow", ltp) or ltp)
            day_hi = float(item.get("dayHigh", ltp) or ltp)
            day_lo = float(item.get("dayLow", ltp) or ltp)
            open_px = float(item.get("open", ltp) or ltp)
            prev_c = float(item.get("previousClose", ltp) or ltp)
            rows.append(
                {
                    "Ticker": f"{sym}.NS",
                    "LTP": round(ltp, 2),
                    "Open": round(open_px, 2),
                    "Prev_Close": round(prev_c, 2),
                    "Day_High": round(day_hi, 2),
                    "Day_Low": round(day_lo, 2),
                    "1D_Chg_%": round(p_chg, 2),
                    "30D_Chg_%": round(d30, 2),
                    "1Y_Chg_%": round(d365, 2),
                    "Turnover_Cr": round(val_cr, 2),
                    "Dist_52W_High_%": round(((ltp / (yr_hi + 1e-8)) - 1.0) * 100.0, 2),
                    "Dist_52W_Low_%": round(((ltp / (yr_lo + 1e-8)) - 1.0) * 100.0, 2),
                }
            )
    except Exception:
        pass

    if rows:
        return pd.DataFrame(rows).drop_duplicates(subset=["Ticker"]).reset_index(drop=True), feed_source

    # Fallback ONLY if NSE Akamai blocks the host IP: liquid NIFTY 50 + Next 50 basket
    feed_source = "FALLBACK FEED (YAHOO 40-STOCK BASKET)"
    fb_syms = [
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "BHARTIARTL.NS",
        "SBIN.NS", "ITC.NS", "LT.NS", "BAJFINANCE.NS", "AXISBANK.NS", "KOTAKBANK.NS",
        "SUNPHARMA.NS", "MARUTI.NS", "M&M.NS", "TITAN.NS", "HCLTECH.NS", "WIPRO.NS",
        "NTPC.NS", "TRENT.NS", "BEL.NS", "TATAMOTORS.NS", "JSWSTEEL.NS", "TATASTEEL.NS",
        "ADANIENT.NS", "ADANIPORTS.NS", "ASIANPAINT.NS", "BAJAJ-AUTO.NS", "CIPLA.NS", "COALINDIA.NS",
        "DRREDDY.NS", "EICHERMOT.NS", "GRASIM.NS", "HINDALCO.NS", "HINDUNILVR.NS", "INDUSINDBK.NS",
        "NESTLEIND.NS", "ONGC.NS", "POWERGRID.NS", "ULTRACEMCO.NS",
    ]
    try:
        df_b = yf.download(fb_syms, period="1y", interval="1d", group_by="ticker", threads=True, progress=False, auto_adjust=False)
        for tk in fb_syms:
            try:
                sub = df_b[tk].dropna(subset=["Close"])
                if len(sub) < 25:
                    continue
                c = sub["Close"].astype(float)
                v = sub["Volume"].astype(float)
                ltp = float(c.iloc[-1])
                prev_c = float(c.iloc[-2])
                r1 = (ltp / prev_c - 1.0) * 100.0
                r30 = (ltp / float(c.iloc[-22]) - 1.0) * 100.0
                r365 = (ltp / float(c.iloc[0]) - 1.0) * 100.0
                rows.append(
                    {
                        "Ticker": tk,
                        "LTP": round(ltp, 2),
                        "Open": round(float(sub["Open"].iloc[-1]), 2),
                        "Prev_Close": round(prev_c, 2),
                        "Day_High": round(float(sub["High"].iloc[-1]), 2),
                        "Day_Low": round(float(sub["Low"].iloc[-1]), 2),
                        "1D_Chg_%": round(r1, 2),
                        "30D_Chg_%": round(r30, 2),
                        "1Y_Chg_%": round(r365, 2),
                        "Turnover_Cr": round((ltp * float(v.iloc[-1])) / 1e7, 2),
                        "Dist_52W_High_%": round(((ltp / float(c.max())) - 1.0) * 100.0, 2),
                        "Dist_52W_Low_%": round(((ltp / float(c.min())) - 1.0) * 100.0, 2),
                    }
                )
            except Exception:
                continue
    except Exception:
        pass
    return pd.DataFrame(rows), feed_source


@st.cache_data(ttl=180, show_spinner=False)
def _run_fast_ai_3mode_cached(index_name: str, scan_mode: str, top_n: int, deep_ml_on: bool):
    """
    Distinct 3-Mode Institutional NSE Alpha Engine — delivers the Top 10 highest-conviction
    setups tailored specifically to each timeframe (never recycling the same list across modes):
      1. INTRADAY (BUY & SELL): Opening-drive thrust, intraday range position (top/bottom 25%),
         gap-and-go alignment, and high intraday turnover -> Top 10 BUY + Top 10 SELL.
      2. SWING (BUY ONLY — 5–20D): 30D leadership (+4% to +35%), VCP/52W-high breakout zone
         (within 12% of 52W High), non-exhausted daily candle -> Top 10 SWING BUYS.
      3. LONG-TERM (BUY ONLY — 6M–3Y): Structural 1Y compounders (>20% 1Y), deep institutional
         liquidity (>=50 Cr), steady 30D trend, low drawdown from highs -> Top 10 COMPOUNDERS.
    """
    t0 = time.perf_counter()
    snap, feed_source = _fetch_nse_live_universe_snapshot(index_name)
    if snap is None or snap.empty:
        return None

    df = snap[snap["Turnover_Cr"] >= 10.0].copy()
    if len(df) < 20:
        df = snap.copy()

    day_range = np.maximum(df["Day_High"] - df["Day_Low"], df["LTP"] * 0.005)
    # Intraday Close Position within today's High-Low range (1.0 = at day high, 0.0 = at day low)
    range_pos = np.clip((df["LTP"] - df["Day_Low"]) / (day_range + 1e-8), 0.0, 1.0)
    intraday_body_pct = ((df["LTP"] - df["Open"]) / (df["Open"] + 1e-8)) * 100.0
    day_range_pct = (day_range / (df["LTP"] + 1e-8)) * 100.0
    atr_est = np.maximum(day_range, df["LTP"] * 0.014)

    if scan_mode == "INTRADAY (BUY & SELL)":
        df["Range_Pos_%"] = (range_pos * 100.0).round(1)
        df["Body_Move_%"] = intraday_body_pct.round(2)
        df["Direction"] = np.where(df["1D_Chg_%"] >= 0, "BUY 🟢", "SELL 🔴")
        is_long = df["1D_Chg_%"] >= 0

        # Longs rewarded for closing near day high (range_pos -> 1.0) + green body;
        # Shorts rewarded for trading near day low (range_pos -> 0.0) + red body.
        close_strength = np.where(is_long, range_pos, 1.0 - range_pos)
        body_aligned = np.where(is_long, np.maximum(0.0, intraday_body_pct), np.maximum(0.0, -intraday_body_pct))
        move_mag = np.abs(df["1D_Chg_%"])

        df["AI_Score"] = np.clip(
            18.0
            + np.minimum(26.0, move_mag * 5.2)
            + close_strength * 24.0
            + np.minimum(16.0, body_aligned * 4.5)
            + np.minimum(10.0, np.log1p(df["Turnover_Cr"]) * 1.6)
            + np.minimum(6.0, day_range_pct * 1.5),
            10.0, 99.0,
        ).round(1)

        df["Signal"] = np.where(
            is_long & (df["AI_Score"] >= 75), "STRONG INTRADAY BUY 🟢",
            np.where(is_long, "INTRADAY BUY 🟢",
                     np.where((~is_long) & (df["AI_Score"] >= 75), "STRONG INTRADAY SELL 🔴", "INTRADAY SELL 🔴"))
        )
        df["Setup_Trigger"] = np.where(
            is_long,
            np.where(range_pos >= 0.80, "Day-High Breakout Drive", "Bullish Intraday Momentum"),
            np.where(range_pos <= 0.20, "Day-Low Breakdown Supply", "Bearish Intraday Distribution"),
        )
        df["Expected_Move_%"] = np.where(
            is_long,
            np.clip(day_range_pct * 0.75 + move_mag * 0.25, 1.2, 6.5),
            -np.clip(day_range_pct * 0.75 + move_mag * 0.25, 1.2, 6.5),
        ).round(2)
        df["Take_Profit"] = np.where(is_long, df["LTP"] + atr_est * 1.45, np.maximum(0.05, df["LTP"] - atr_est * 1.45)).round(2)
        df["Stop_Loss"] = np.where(is_long, np.maximum(0.05, df["LTP"] - atr_est * 0.80), df["LTP"] + atr_est * 0.80).round(2)

        # 5-Factor Intraday Confluence
        c1 = (move_mag >= 1.2).astype(int)
        c2 = (close_strength >= 0.72).astype(int)
        c3 = (body_aligned >= 0.5).astype(int)
        c4 = (df["Turnover_Cr"] >= 30.0).astype(int)
        c5 = (df["AI_Score"] >= 72.0).astype(int)
        df["Confluence_%"] = ((c1 + c2 + c3 + c4 + c5) * 20).astype(int)

    elif scan_mode == "SWING (BUY ONLY)":
        # STRICT SWING FILTER: 30D leaders near 52W high, NOT already up >7% today (avoid chasing spikes)
        df_sw = df[(df["30D_Chg_%"] >= 4.0) & (df["30D_Chg_%"] <= 45.0) & (df["Dist_52W_High_%"] >= -14.0) & (df["1D_Chg_%"] >= -1.5) & (df["1D_Chg_%"] <= 7.0)].copy()
        if len(df_sw) < top_n:
            df_sw = df[(df["30D_Chg_%"] > 0) & (df["Dist_52W_High_%"] >= -20.0)].copy()
        if df_sw.empty:
            df_sw = df[df["30D_Chg_%"] > 0].copy()
        df = df_sw

        df["Direction"] = "BUY 🟢"
        # Sweet-spot 30D momentum (peaks around 12–25%) + proximity to 52W High + constructive daily action
        mom30_pts = np.clip(28.0 - np.abs(df["30D_Chg_%"] - 16.0) * 0.9, 6.0, 28.0)
        vcp_hi_pts = np.clip(28.0 + df["Dist_52W_High_%"] * 2.0, 0.0, 28.0)
        trend_1y_pts = np.clip(df["1Y_Chg_%"] * 0.25, 0.0, 14.0)
        calm_entry_pts = np.where((df["1D_Chg_%"] >= 0.2) & (df["1D_Chg_%"] <= 4.0), 14.0, 6.0)
        liq_pts = np.minimum(12.0, np.log1p(df["Turnover_Cr"]) * 1.9)

        df["AI_Score"] = np.clip(mom30_pts + vcp_hi_pts + trend_1y_pts + calm_entry_pts + liq_pts, 15.0, 99.0).round(1)
        df["Signal"] = np.where(df["AI_Score"] >= 78, "STRONG SWING BUY 🟢", "SWING ACCUMULATE 🟢")
        df["Setup_Trigger"] = np.where(
            df["Dist_52W_High_%"] >= -4.0, "52W High Breakout / VCP",
            np.where(df["1D_Chg_%"] <= 0.5, "30D Leader Pullback Entry", "Bullish Swing Continuation"),
        )
        df["Expected_Move_%"] = np.clip(df["30D_Chg_%"] * 0.42 + 2.5, 4.0, 18.0).round(2)
        df["Take_Profit"] = (df["LTP"] * (1.0 + df["Expected_Move_%"] / 100.0)).round(2)
        df["Stop_Loss"] = np.maximum(0.05, df["LTP"] * (1.0 - (df["Expected_Move_%"] / 100.0) * 0.48)).round(2)

        # 5-Factor Swing Confluence
        c1 = ((df["30D_Chg_%"] >= 6.0) & (df["30D_Chg_%"] <= 35.0)).astype(int)
        c2 = (df["Dist_52W_High_%"] >= -8.0).astype(int)
        c3 = (df["1Y_Chg_%"] >= 10.0).astype(int)
        c4 = ((df["1D_Chg_%"] >= 0.0) & (df["1D_Chg_%"] <= 5.0)).astype(int)
        c5 = (df["Turnover_Cr"] >= 25.0).astype(int)
        df["Confluence_%"] = ((c1 + c2 + c3 + c4 + c5) * 20).astype(int)

    else:
        # LONG-TERM (BUY ONLY — 6M to 3Y COMPOUNDERS): High 1Y structural growth + institutional depth + steady trend
        df_lt = df[(df["1Y_Chg_%"] >= 18.0) & (df["30D_Chg_%"] >= -2.0) & (df["Turnover_Cr"] >= 40.0) & (df["Dist_52W_High_%"] >= -18.0)].copy()
        if len(df_lt) < top_n:
            df_lt = df[(df["1Y_Chg_%"] >= 10.0) & (df["Turnover_Cr"] >= 15.0)].copy()
        if df_lt.empty:
            df_lt = df[df["1Y_Chg_%"] > 0].copy()
        df = df_lt

        df["Direction"] = "BUY 🟢"
        # Rewards sustained 1Y compounding + institutional size (Turnover) + healthy distance off 52W Low + low drawdown
        cagr_pts = np.minimum(34.0, df["1Y_Chg_%"] * 0.42)
        inst_depth_pts = np.minimum(24.0, np.log1p(df["Turnover_Cr"]) * 3.4)
        resilience_pts = np.clip(22.0 + df["Dist_52W_High_%"] * 1.1, 0.0, 22.0)
        steady_30d_pts = np.where((df["30D_Chg_%"] >= 1.0) & (df["30D_Chg_%"] <= 20.0), 14.0, 7.0)
        low_noise_pts = np.where(np.abs(df["1D_Chg_%"]) <= 3.0, 6.0, 2.0)

        df["AI_Score"] = np.clip(cagr_pts + inst_depth_pts + resilience_pts + steady_30d_pts + low_noise_pts, 15.0, 99.0).round(1)
        df["Signal"] = np.where(df["AI_Score"] >= 80, "CORE COMPOUNDER BUY 🟢", "LONG-TERM ACCUMULATE 🟢")
        df["Setup_Trigger"] = np.where(
            df["1Y_Chg_%"] >= 45.0, "High-Alpha Multi-Quarter Leader",
            np.where(df["Turnover_Cr"] >= 200.0, "Institutional Blue-Chip Compounder", "Steady Structural Uptrend"),
        )
        df["Expected_Move_%"] = np.clip(df["1Y_Chg_%"] * 0.40, 12.0, 48.0).round(2)
        df["Take_Profit"] = (df["LTP"] * (1.0 + df["Expected_Move_%"] / 100.0)).round(2)
        df["Stop_Loss"] = np.maximum(0.05, df["LTP"] * (1.0 - (df["Expected_Move_%"] / 100.0) * 0.42)).round(2)

        # 5-Factor Long-Term Confluence
        c1 = (df["1Y_Chg_%"] >= 25.0).astype(int)
        c2 = (df["Turnover_Cr"] >= 75.0).astype(int)
        c3 = (df["Dist_52W_High_%"] >= -12.0).astype(int)
        c4 = (df["30D_Chg_%"] >= 0.0).astype(int)
        c5 = (df["Dist_52W_Low_%"] >= 25.0).astype(int)
        df["Confluence_%"] = ((c1 + c2 + c3 + c4 + c5) * 20).astype(int)

    risk_v = np.abs(df["LTP"] - df["Stop_Loss"]) + 1e-8
    rew_v = np.abs(df["Take_Profit"] - df["LTP"])
    df["Risk_Reward"] = (rew_v / risk_v).round(2)
    df["Engine"] = "LIVE NSE 1-CALL"

    # Sort & isolate Top N finalists for optional Deep ML refinement
    df_buy_all = df[df["Direction"] == "BUY 🟢"].sort_values(["AI_Score", "Confluence_%", "Turnover_Cr"], ascending=[False, False, False]).reset_index(drop=True)
    df_sell_all = df[df["Direction"] == "SELL 🔴"].sort_values(["AI_Score", "Confluence_%", "Turnover_Cr"], ascending=[False, False, False]).reset_index(drop=True) if scan_mode.startswith("INTRADAY") else pd.DataFrame()

    if deep_ml_on and not df.empty:
        if scan_mode == "INTRADAY (BUY & SELL)":
            ml_pool = list(dict.fromkeys(df_buy_all.head(top_n)["Ticker"].tolist() + df_sell_all.head(top_n)["Ticker"].tolist()))
            m_hor, m_per = 1, "6mo"
        elif scan_mode == "SWING (BUY ONLY)":
            ml_pool = df_buy_all.head(top_n)["Ticker"].tolist()
            m_hor, m_per = 10, "1y"
        else:
            ml_pool = df_buy_all.head(top_n)["Ticker"].tolist()
            m_hor, m_per = 63, "2y"

        if ml_pool:
            try:
                batch_hist = yf.download(ml_pool, period=m_per, interval="1d", group_by="ticker", threads=True, progress=False, auto_adjust=False)
                is_m = isinstance(batch_hist.columns, pd.MultiIndex)

                def _fast_ml_one(tk_sym: str):
                    try:
                        sub_h = batch_hist[tk_sym].dropna(subset=["Close"]) if is_m else batch_hist.dropna(subset=["Close"])
                        if len(sub_h) < (m_hor + 30):
                            return None
                        df_i = add_technical_indicators(sub_h)
                        qm = QuantModel(n_jobs=1)
                        _, _, d_acc, _ = qm.train_and_evaluate(df_i, horizon=m_hor)
                        spot_now = float(df.loc[df["Ticker"] == tk_sym, "LTP"].iloc[0])
                        pr = qm.predict_next_period(df_i.iloc[-1], spot_now, horizon=m_hor)
                        return tk_sym, pr, round(d_acc * 100.0 if d_acc <= 1.0 else d_acc, 1)
                    except Exception:
                        return None

                with ThreadPoolExecutor(max_workers=min(8, len(ml_pool))) as ex:
                    for item in ex.map(_fast_ml_one, ml_pool):
                        if item is None:
                            continue
                        tk_s, pr, win_p = item
                        if not scan_mode.startswith("INTRADAY") and pr["expected_move_pct"] <= 0:
                            continue
                        for target_df in (df_buy_all, df_sell_all):
                            if target_df is not None and not target_df.empty:
                                mask = target_df["Ticker"] == tk_s
                                if mask.any():
                                    target_df.loc[mask, "Expected_Move_%"] = round(float(pr["expected_move_pct"]), 2)
                                    target_df.loc[mask, "Take_Profit"] = round(float(pr["take_profit"]), 2)
                                    target_df.loc[mask, "Stop_Loss"] = round(float(pr["stop_loss"]), 2)
                                    target_df.loc[mask, "OOS_Win_%"] = win_p
                                    target_df.loc[mask, "Engine"] = "NSE + 3-MODEL ML"
            except Exception:
                pass

    for target_df in (df_buy_all, df_sell_all):
        if target_df is not None and not target_df.empty and "OOS_Win_%" not in target_df.columns:
            target_df["OOS_Win_%"] = np.nan

    top10_buy = df_buy_all.head(top_n).copy().reset_index(drop=True)
    top10_buy.insert(0, "Rank", range(1, len(top10_buy) + 1))

    top10_sell = pd.DataFrame()
    if not df_sell_all.empty:
        top10_sell = df_sell_all.head(top_n).copy().reset_index(drop=True)
        top10_sell.insert(0, "Rank", range(1, len(top10_sell) + 1))

    df_all = pd.concat([df_buy_all, df_sell_all], ignore_index=True) if not df_sell_all.empty else df_buy_all

    return {
        "top10_buy": top10_buy,
        "top10_sell": top10_sell,
        "df_buy": df_buy_all,
        "df_sell": df_sell_all,
        "df_all": df_all,
        "total_scanned": len(snap),
        "feed_source": feed_source,
        "scan_mode": scan_mode,
        "index_name": index_name,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


with tab_aidesk:
    t_ai0 = time.perf_counter()
    st.markdown("### 🤖 LIVE NSE 3-MODE AI ALPHA ENGINE — TOP 10 HIGHEST-CONVICTION PICKS")
    st.caption(
        "Direct 1-call live NSE India snapshot (500–750 stocks in ~200 ms, < 5 ms cached) with distinct quantitative scoring per timeframe: "
        "Intraday (Opening-Drive & Range-Breakout), Swing (30D VCP near 52W High), and Long-Term (1Y Structural Compounders)."
    )

    nse_index_scopes = {
        "NIFTY 500 (500 Liquid NSE Stocks — ~0.2s)": "NIFTY 500",
        "NIFTY TOTAL MARKET (750 NSE Stocks — ~0.3s)": "NIFTY TOTAL MARKET",
        "F&O SECURITIES (~185 High-Beta Stocks — ~0.15s)": "SECURITIES IN F&O",
        "NIFTY 50 LEADERS (50 Blue-Chips — ~0.1s)": "NIFTY 50",
    }

    m1, m2, m3 = st.columns([0.44, 0.34, 0.22])
    with m1:
        scan_mode = st.radio(
            "> STRATEGY MODE",
            ["INTRADAY (BUY & SELL)", "SWING (BUY ONLY)", "LONG-TERM (BUY ONLY)"],
            horizontal=True,
            key="ai_3mode_v4",
        )
    with m2:
        scope_lbl = st.selectbox("> LIVE NSE UNIVERSE", list(nse_index_scopes.keys()), index=0, key="ai_scope_v4")
    with m3:
        deep_ml_on = st.toggle("🧠 + DEEP ML TOP 10", value=False, help="OFF = ~200 ms live NSE Top 10; ON = adds 3-model ML validation on Top 10 (~2s)", key="ai_deep_ml_v4")

    c_btn1, c_btn2 = st.columns([0.75, 0.25])
    with c_btn1:
        auto_ai = st.toggle("⚡ ZERO-LATENCY AUTO-SCAN (AUTO-RUN ON MODE SWITCH)", value=True, key="ai_auto_v4")
    with c_btn2:
        force_ai = st.button("↻ FORCE LIVE REFRESH", type="primary", key="ai_force_v4")

    if force_ai:
        _fetch_nse_live_universe_snapshot.clear()
        _run_fast_ai_3mode_cached.clear()

    if auto_ai or force_ai:
        idx_api = nse_index_scopes[scope_lbl]
        res = _run_fast_ai_3mode_cached(idx_api, scan_mode, 10, deep_ml_on)
        ui_ms_ai = (time.perf_counter() - t_ai0) * 1000.0

        if res is None or res["df_all"].empty:
            st.error("Unable to fetch live NSE snapshot right now. Click ↻ FORCE LIVE REFRESH.")
        else:
            top10_buy = res["top10_buy"]
            top10_sell = res["top10_sell"]
            df_all = res["df_all"]

            st.caption(
                f"⚡ Completed in **{ui_ms_ai:.0f} ms** | Source: **{res['feed_source']}** | "
                f"Stocks Screened: **{res['total_scanned']:,}** | Mode: **{res['scan_mode']}**"
            )

            def _render_podium_v4(df_sub: pd.DataFrame, title_txt: str, is_short: bool = False):
                if df_sub is None or df_sub.empty:
                    st.info(f"No qualifying {'SELL / SHORT' if is_short else 'BUY / LONG'} stocks right now.")
                    return
                st.markdown(f"#### {title_txt}")
                top3 = df_sub.head(3)
                cols = st.columns(len(top3))
                styles = (
                    [("🔻 #1 TOP SHORT", "#FF3366"), ("🔻 #2 SHORT SETUP", "#FF6B6B"), ("🔻 #3 SHORT SETUP", "#FFB000")]
                    if is_short
                    else [("🥇 #1 BEST BUY", "#00FF66"), ("🥈 #2 RUNNER-UP BUY", "#00F0FF"), ("🥉 #3 STRONG BUY", "#FFB000")]
                )
                for idx_p, (_, row_p) in enumerate(top3.iterrows()):
                    lbl, acc = styles[idx_p]
                    trig = row_p.get("Setup_Trigger", "")
                    card_html = (
                        f'<div style="background:linear-gradient(135deg,#0d0f1a 0%,#04050a 100%); border:1px solid #1a1a2e; border-top:3px solid {acc}; padding:13px 15px; border-radius:4px;">'
                        f'<div style="display:flex; justify-content:space-between; font-size:0.70rem; color:{acc} !important; font-weight:800;"><span>{lbl}</span><span>CONFLUENCE: {int(row_p["Confluence_%"])}%</span></div>'
                        f'<div style="font-size:1.30rem; font-weight:800; color:#FFFFFF !important; margin:4px 0;">{row_p["Ticker"]}</div>'
                        f'<div style="font-size:0.74rem; color:#93C5FD !important; font-weight:700; margin-bottom:4px;">{trig}</div>'
                        f'<div style="font-size:0.82rem; color:#00F0FF !important; margin-bottom:7px;">₹{row_p["LTP"]:,.2f} ({row_p["1D_Chg_%"]:+.2f}% 1D | {row_p["30D_Chg_%"]:+.1f}% 30D | {row_p["1Y_Chg_%"]:+.1f}% 1Y)</div>'
                        f'<div style="font-size:0.76rem; color:#E2E8F0 !important; line-height:1.55; border-top:1px solid #1E293B; padding-top:7px;">'
                        f'<div>SCORE: <b style="color:{acc} !important;">{row_p["AI_Score"]:.1f}/100</b> &nbsp;|&nbsp; EST MOVE: <b style="color:{acc} !important;">{row_p["Expected_Move_%"]:+.2f}%</b></div>'
                        f'<div>TP: <b style="color:#00FF66 !important;">₹{row_p["Take_Profit"]:,.2f}</b> &nbsp;|&nbsp; SL: <b style="color:#FF3366 !important;">₹{row_p["Stop_Loss"]:,.2f}</b></div>'
                        f'<div>R:R: <b style="color:#FFFFFF !important;">1:{row_p["Risk_Reward"]:.2f}</b> &nbsp;|&nbsp; TURNOVER: <b style="color:#FFFFFF !important;">₹{row_p["Turnover_Cr"]:,.0f} Cr</b></div>'
                        '</div></div>'
                    )
                    with cols[idx_p]:
                        st.markdown(card_html, unsafe_allow_html=True)

            cols_top10 = [
                "Rank", "Ticker", "Setup_Trigger", "LTP", "1D_Chg_%", "30D_Chg_%", "1Y_Chg_%",
                "Expected_Move_%", "Take_Profit", "Stop_Loss", "Risk_Reward",
                "Turnover_Cr", "Confluence_%", "AI_Score", "Engine",
            ]
            col_cfg = {
                "Confluence_%": st.column_config.ProgressColumn("Confluence", min_value=0, max_value=100, format="%d%%"),
                "AI_Score": st.column_config.ProgressColumn("AI Score", min_value=0, max_value=100, format="%.1f"),
            }

            if scan_mode == "INTRADAY (BUY & SELL)":
                _render_podium_v4(top10_buy, "🟢 TOP 10 INTRADAY BUY (LONG) PICKS", is_short=False)
                st.dataframe(top10_buy[[c for c in cols_top10 if c in top10_buy.columns]], column_config=col_cfg, use_container_width=True, hide_index=True)

                st.markdown("<br>", unsafe_allow_html=True)
                _render_podium_v4(top10_sell, "🔴 TOP 10 INTRADAY SELL (SHORT) PICKS", is_short=True)
                if not top10_sell.empty:
                    st.dataframe(top10_sell[[c for c in cols_top10 if c in top10_sell.columns]], column_config=col_cfg, use_container_width=True, hide_index=True)
            elif scan_mode == "SWING (BUY ONLY)":
                _render_podium_v4(top10_buy, "📈 TOP 10 SWING BUY-ONLY PICKS (5–20 DAYS)", is_short=False)
                st.dataframe(top10_buy[[c for c in cols_top10 if c in top10_buy.columns]], column_config=col_cfg, use_container_width=True, hide_index=True)
            else:
                _render_podium_v4(top10_buy, "🏛️ TOP 10 LONG-TERM COMPOUNDER PICKS (6M–3Y)", is_short=False)
                st.dataframe(top10_buy[[c for c in cols_top10 if c in top10_buy.columns]], column_config=col_cfg, use_container_width=True, hide_index=True)

            with st.expander(f"📋 FULL RANKED NSE UNIVERSE EXPLORER ({len(df_all)} Qualifying Stocks) & CSV EXPORT", expanded=False):
                f1, f2, f3 = st.columns([0.36, 0.36, 0.28])
                with f1:
                    min_conf = st.slider("FILTER: MIN CONFLUENCE (%)", 0, 100, 60, 20, key="ai_v4_min_conf")
                with f2:
                    min_turn = st.slider("FILTER: MIN TURNOVER (₹ Cr)", 0, 500, 10, 10, key="ai_v4_min_turn")
                with f3:
                    st.download_button(
                        "📥 EXPORT TOP PICKS (.CSV)",
                        df_all.to_csv(index=False).encode("utf-8"),
                        file_name=f"Quantrix_NSE_Top10_{scan_mode.split(' ')[0]}.csv",
                        mime="text/csv",
                        key="ai_v4_csv_dl",
                    )
                df_view = df_all[(df_all["Confluence_%"] >= min_conf) & (df_all["Turnover_Cr"] >= min_turn)].copy()
                cols_full = [
                    "Ticker", "Direction", "Setup_Trigger", "LTP", "1D_Chg_%", "30D_Chg_%", "1Y_Chg_%",
                    "Expected_Move_%", "Take_Profit", "Stop_Loss", "Risk_Reward",
                    "Turnover_Cr", "Confluence_%", "AI_Score", "Engine",
                ]
                st.dataframe(df_view[[c for c in cols_full if c in df_view.columns]], column_config=col_cfg, use_container_width=True, hide_index=True)


# ------------------------------------------------------------------------------
# [3] ADVISORY RESEARCH MEMO TAB — ZERO-LATENCY INSTITUTIONAL IC TEAR-SHEET
#     (AUTO-HYDRATED | CACHED MD / PRINT-HTML / JSON EXPORTS)
# ------------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def _build_advisory_artifacts_cached(
    ticker: str,
    horizon: int,
    c_sym: str,
    spot: float,
    pred: dict,
    metrics: dict,
    mc_data: dict,
    mc_pcts_serial: dict,
    risk_pack: dict,
    top_drivers: list[tuple],
    mc_engine: str,
    memo_text: str,
):
    """Build print-ready institutional HTML tear-sheet and JSON telemetry once per 5m cache window (~0 ms warm)."""
    rr = risk_pack["rr"]
    half_kelly = risk_pack["half_kelly"]
    ens = pred.get("ensemble_breakdown", {})

    drivers_rows_html = "".join(
        f"<tr><td>{feat}</td><td style='text-align:right;color:#00FF66;font-weight:700;'>{imp*100:.2f}%</td></tr>"
        for feat, imp in top_drivers[:6]
    )

    p5_end = mc_pcts_serial.get("p5_end", spot)
    p25_end = mc_pcts_serial.get("p25_end", spot)
    p50_end = mc_pcts_serial.get("p50_end", spot)
    p75_end = mc_pcts_serial.get("p75_end", spot)
    p95_end = mc_pcts_serial.get("p95_end", spot)

    html_report = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Quantrix Pro Institutional Memo — {ticker}</title>
<style>
  body {{ font-family: 'Segoe UI', -apple-system, Arial, sans-serif; background:#090b10; color:#e6e8f0; max-width:960px; margin:28px auto; padding:32px; border:1px solid #1f2437; }}
  h1 {{ color:#00F0FF; font-size:22px; letter-spacing:1px; border-bottom:2px solid #00F0FF; padding-bottom:8px; margin-top:0; }}
  h2 {{ color:#00FF66; font-size:15px; text-transform:uppercase; letter-spacing:1px; margin-top:24px; border-bottom:1px solid #1f2437; padding-bottom:4px; }}
  .grid {{ display:grid; grid-template-columns:repeat(4, 1fr); gap:10px; margin:16px 0; }}
  .kpi {{ background:#111422; border:1px solid #1f2437; border-left:3px solid #00F0FF; padding:10px 14px; border-radius:3px; }}
  .kpi .lbl {{ font-size:11px; color:#8892b0; text-transform:uppercase; }}
  .kpi .val {{ font-size:17px; font-weight:700; color:#ffffff; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; margin-top:10px; font-size:13px; }}
  th, td {{ border:1px solid #1f2437; padding:8px 10px; text-align:left; }}
  th {{ background:#111422; color:#00F0FF; text-transform:uppercase; font-size:11px; }}
  pre {{ white-space:pre-wrap; background:#0d101b; padding:16px; border:1px solid #1f2437; line-height:1.6; font-family:Consolas, monospace; font-size:12.5px; }}
  .footer {{ margin-top:24px; font-size:11px; color:#7a829e; border-top:1px solid #1f2437; padding-top:10px; }}
  @media print {{
    body {{ background:#ffffff; color:#111111; border:none; margin:0; padding:16px; }}
    .kpi, th, pre {{ background:#f6f8fa; color:#111111; border-color:#cccccc; }}
    h1, h2 {{ color:#0b3d91; border-color:#0b3d91; }}
  }}
</style>
</head>
<body>
  <h1>QUANTRIX PRO // INVESTMENT COMMITTEE RESEARCH MEMO — {ticker}</h1>
  <div style="font-size:12px;color:#8892b0;">Horizon: T+{horizon} Sessions &nbsp;|&nbsp; Engine: {mc_engine} &nbsp;|&nbsp; Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>

  <div class="grid">
    <div class="kpi"><div class="lbl">Spot Price</div><div class="val">{c_sym}{spot:,.2f}</div></div>
    <div class="kpi"><div class="lbl">Signal</div><div class="val">{pred['signal']}</div></div>
    <div class="kpi"><div class="lbl">Target (T+{horizon})</div><div class="val">{c_sym}{pred['predicted_close']:,.2f} ({pred['expected_move_pct']:+.2f}%)</div></div>
    <div class="kpi"><div class="lbl">AI Confidence</div><div class="val">{pred['ai_confidence']:.1f}%</div></div>
    <div class="kpi"><div class="lbl">Take Profit</div><div class="val" style="color:#00FF66;">{c_sym}{pred['take_profit']:,.2f}</div></div>
    <div class="kpi"><div class="lbl">Stop Loss</div><div class="val" style="color:#FF3366;">{c_sym}{pred['stop_loss']:,.2f}</div></div>
    <div class="kpi"><div class="lbl">Risk / Reward</div><div class="val">1 : {rr:.2f}</div></div>
    <div class="kpi"><div class="lbl">Half-Kelly Cap</div><div class="val">{half_kelly:.1f}% Equity</div></div>
  </div>

  <h2>1. Three-Model Purged Ensemble & Stochastic Distribution</h2>
  <table>
    <tr><th>XGBoost</th><th>ExtraTrees</th><th>Ridge</th><th>Agreement</th><th>OOS Win Rate</th><th>Sharpe / Max DD</th></tr>
    <tr>
      <td>{ens.get('xgb_pct', 0.0):+.2f}%</td>
      <td>{ens.get('extratrees_pct', 0.0):+.2f}%</td>
      <td>{ens.get('ridge_pct', 0.0):+.2f}%</td>
      <td>{ens.get('agreement_pct', 100.0):.0f}%</td>
      <td>{risk_pack['win_pct']:.1f}%</td>
      <td>{risk_pack['sharpe']:.2f} / {risk_pack['max_dd']:.1f}%</td>
    </tr>
  </table>

  <table>
    <tr><th>MC P5 (Tail Risk)</th><th>MC P25</th><th>MC Median (P50)</th><th>MC Mean</th><th>MC P75</th><th>MC P95 (Upside)</th></tr>
    <tr>
      <td>{c_sym}{p5_end:,.2f}</td>
      <td>{c_sym}{p25_end:,.2f}</td>
      <td>{c_sym}{p50_end:,.2f}</td>
      <td>{c_sym}{mc_data['mean']:,.2f}</td>
      <td>{c_sym}{p75_end:,.2f}</td>
      <td>{c_sym}{p95_end:,.2f}</td>
    </tr>
  </table>

  <h2>2. Top Quantitative Alpha Drivers</h2>
  <table>
    <tr><th>Feature</th><th style="text-align:right;">Attribution Weight</th></tr>
    {drivers_rows_html}
  </table>

  <h2>3. Full Institutional Research Narrative</h2>
  <pre>{memo_text}</pre>

  <div class="footer">QUANTRIX PRO v6.0 Institutional Quantitative Research Desk — Generated strictly from live market feeds and purged ML models. For research and risk analysis only.</div>
</body>
</html>"""

    json_payload = json.dumps(
        {
            "ticker": ticker,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "horizon_sessions": horizon,
            "spot_price": round(float(spot), 2),
            "signal": pred["signal"],
            "predicted_close": round(float(pred["predicted_close"]), 2),
            "expected_move_pct": round(float(pred["expected_move_pct"]), 2),
            "ai_confidence": pred["ai_confidence"],
            "take_profit": round(float(pred["take_profit"]), 2),
            "stop_loss": round(float(pred["stop_loss"]), 2),
            "risk_reward": round(rr, 2),
            "half_kelly_pct": round(half_kelly, 2),
            "ensemble_breakdown": ens,
            "metrics": metrics,
            "risk_telemetry": risk_pack,
            "mc_distribution": {
                "mean": round(float(mc_data["mean"]), 2),
                "std": round(float(mc_data["std"]), 2),
                "p5": round(float(p5_end), 2),
                "p25": round(float(p25_end), 2),
                "p50": round(float(p50_end), 2),
                "p75": round(float(p75_end), 2),
                "p95": round(float(p95_end), 2),
            },
            "top_drivers": [{"feature": f, "weight_pct": round(w * 100.0, 2)} for f, w in top_drivers[:8]],
            "mc_engine": mc_engine,
        },
        indent=2,
    )
    return html_report, json_payload


with tab_advisory:
    t_adv0 = time.perf_counter()
    st.markdown("### 🏛️ INSTITUTIONAL ADVISORY RESEARCH MEMO // ZERO-LATENCY IC TEAR-SHEET")

    # Zero-Latency Auto-Hydration: pull from session_state or cached pipeline automatically (no Tab 1 blocker!)
    if "advisory_data" not in st.session_state or st.session_state["advisory_data"].get("ticker") != selected_stock:
        req_p_adv = "10y" if (horizon_days >= 252 and period in ["1y", "2y"]) else period
        auto_pipe = run_terminal_pipeline_cached(selected_stock, asset_class, req_p_adv, interval, horizon_days)
        if auto_pipe is not None:
            auto_pipe = dict(auto_pipe)
            auto_pipe["currency"] = cur_sym
            auto_pipe["mode"] = mode
            auto_pipe["req_period"] = req_p_adv
            st.session_state["advisory_data"] = auto_pipe

    if "advisory_data" in st.session_state and st.session_state["advisory_data"].get("ticker") == selected_stock:
        data = st.session_state["advisory_data"]
        pred_a = data["pred"]
        c_sym_a = data.get("currency", cur_sym)
        spot_a = float(data["current_price"])
        dir_acc_a = float(data["metrics"]["dir_acc"])
        win_prob_a = dir_acc_a if dir_acc_a <= 1.0 else (dir_acc_a / 100.0)
        risk_sh = abs(spot_a - float(pred_a["stop_loss"]))
        rew_sh = abs(float(pred_a["take_profit"]) - spot_a)
        rr_a = (rew_sh / risk_sh) if risk_sh > 0 else 0.0
        kelly_a = (win_prob_a - ((1.0 - win_prob_a) / rr_a)) if rr_a > 0 else 0.0
        half_kelly_a = max(0.0, min(25.0, kelly_a * 50.0))

        risk_pack = {
            "rr": round(rr_a, 2),
            "half_kelly": round(half_kelly_a, 1),
            "win_pct": round(win_prob_a * 100.0, 1),
            "sharpe": round(float(data.get("sharpe", 0.0)), 2),
            "sortino": round(float(data.get("sortino", 0.0)), 2),
            "max_dd": round(float(data.get("max_dd", 0.0)), 2),
            "ann_vol": round(float(data.get("ann_vol", 0.0)), 2),
        }

        pcts_a = data.get("mc_percentiles", {})
        mc_pcts_serial = {
            "p5_end": float(pcts_a["p5"][-1]) if "p5" in pcts_a else spot_a,
            "p25_end": float(pcts_a["p25"][-1]) if "p25" in pcts_a else spot_a,
            "p50_end": float(pcts_a["p50"][-1]) if "p50" in pcts_a else spot_a,
            "p75_end": float(pcts_a["p75"][-1]) if "p75" in pcts_a else spot_a,
            "p95_end": float(pcts_a["p95"][-1]) if "p95" in pcts_a else spot_a,
        }

        df_imp_a = data.get("df_importance", pd.DataFrame())
        top_drivers = (
            [(str(r["Feature"]), float(r["Importance"])) for _, r in df_imp_a.head(8).iterrows()]
            if not df_imp_a.empty
            else []
        )

        advisor = AdvisoryEngine()
        memo = advisor.generate_memo(data["ticker"], data["horizon"], data)

        html_report, json_payload = _build_advisory_artifacts_cached(
            ticker=data["ticker"],
            horizon=int(data["horizon"]),
            c_sym=c_sym_a,
            spot=spot_a,
            pred=pred_a,
            metrics=data["metrics"],
            mc_data=data["mc_data"],
            mc_pcts_serial=mc_pcts_serial,
            risk_pack=risk_pack,
            top_drivers=top_drivers,
            mc_engine=data.get("mc_engine", "C++17 OpenMP"),
            memo_text=memo,
        )

        # Executive IC Tear-Sheet KPI Strip
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("RECOMMENDATION", pred_a["signal"])
        k2.metric(f"TARGET (T+{data['horizon']})", f"{c_sym_a}{pred_a['predicted_close']:,.2f}", f"{pred_a['expected_move_pct']:+.2f}%")
        k3.metric("RISK / REWARD", f"1 : {rr_a:.2f}", f"Half-Kelly {half_kelly_a:.1f}%")
        k4.metric("AI CONFIDENCE", f"{pred_a['ai_confidence']:.1f}%", f"OOS Win {win_prob_a*100:.1f}%")
        k5.metric("SHARPE / MAX DD", f"{risk_pack['sharpe']:.2f}", f"DD {risk_pack['max_dd']:.1f}%")

        # Instant 0-ms View Switcher
        view_lens = st.radio(
            "> MEMO VIEW LENS",
            ["FULL QUANTITATIVE MEMO", "EXECUTIVE IC SUMMARY", "EXECUTION & RISK TICKET"],
            horizontal=True,
            key="adv_view_lens",
        )

        if view_lens == "FULL QUANTITATIVE MEMO":
            st.markdown(memo)
        elif view_lens == "EXECUTIVE IC SUMMARY":
            ens_b = pred_a.get("ensemble_breakdown", {})
            st.markdown(
                f"""
                <div style="background:#080a12; border:1px solid #1a1a2e; border-left:4px solid #00FF66; padding:18px 20px; line-height:1.7;">
                    <h4 style="margin-top:0; border-bottom:none;">📌 EXECUTIVE INVESTMENT COMMITTEE BRIEF — {data['ticker']}</h4>
                    <p><b>Thesis:</b> The 3-model purged ensemble (<b>{ens_b.get('agreement_pct', 100):.0f}% model agreement</b>: XGBoost <b>{ens_b.get('xgb_pct', 0):+.2f}%</b>, ExtraTrees <b>{ens_b.get('extratrees_pct', 0):+.2f}%</b>, Ridge <b>{ens_b.get('ridge_pct', 0):+.2f}%</b>) issues a <b>{pred_a['signal']}</b> rating over <b>T+{data['horizon']} sessions</b> with a target of <b>{c_sym_a}{pred_a['predicted_close']:,.2f} ({pred_a['expected_move_pct']:+.2f}%)</b>.</p>
                    <p><b>Stochastic Range ({data.get('mc_engine', 'C++17 OpenMP')}):</b> 5th-percentile tail risk sits at <b>{c_sym_a}{mc_pcts_serial['p5_end']:,.2f}</b>, median path at <b>{c_sym_a}{mc_pcts_serial['p50_end']:,.2f}</b>, and 95th-percentile upside at <b>{c_sym_a}{mc_pcts_serial['p95_end']:,.2f}</b>.</p>
                    <p><b>Primary Alpha Drivers:</b> {', '.join(f"{f} ({w*100:.1f}%)" for f, w in top_drivers[:4]) or 'Multi-factor technical blend'}.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            ticket_df = pd.DataFrame(
                {
                    "Execution Parameter": [
                        "Ticker / Horizon",
                        "Spot Reference",
                        "Signal Direction",
                        "Take Profit (TP)",
                        "Stop Loss (SL)",
                        "Risk / Reward Ratio",
                        "Half-Kelly Max Position Cap",
                        "MC 95% Tail Floor (P5)",
                        "Annualized Volatility / Max DD",
                    ],
                    "Institutional Value": [
                        f"{data['ticker']} (T+{data['horizon']} Sessions)",
                        f"{c_sym_a}{spot_a:,.2f} ({data.get('ltp_source', 'NSE DIRECT')})",
                        pred_a["signal"],
                        f"{c_sym_a}{pred_a['take_profit']:,.2f}",
                        f"{c_sym_a}{pred_a['stop_loss']:,.2f}",
                        f"1 : {rr_a:.2f}",
                        f"{half_kelly_a:.1f}% of Desk Equity",
                        f"{c_sym_a}{mc_pcts_serial['p5_end']:,.2f}",
                        f"{risk_pack['ann_vol']:.1f}% / {risk_pack['max_dd']:.1f}%",
                    ],
                }
            )
            st.dataframe(ticket_df, use_container_width=True, hide_index=True)

        st.caption(f"⚡ Rendered & packaged in **{(time.perf_counter() - t_adv0) * 1000:.1f} ms** (Zero-Latency Cache)")

        dl1, dl2, dl3 = st.columns(3)
        dl1.download_button("📄 DOWNLOAD MEMO (.MD)", memo, f"Research_{data['ticker']}.md", "text/markdown", key="adv_dl_md")
        dl2.download_button("🖨️ PRINT-READY TEAR-SHEET (.HTML)", html_report, f"Research_{data['ticker']}.html", "text/html", key="adv_dl_html")
        dl3.download_button("🧾 EXPORT TELEMETRY (.JSON)", json_payload, f"Telemetry_{data['ticker']}.json", "application/json", key="adv_dl_json")
    else:
        st.error(f"Insufficient market data available to generate a research memo for `{selected_stock}`.")

# ------------------------------------------------------------------------------
# [4] EXPLAINABLE AI (XAI) — ZERO-LATENCY FACTOR ATTRIBUTION & LIVE Z-SCORE TELEMETRY
# ------------------------------------------------------------------------------
def _classify_xai_factor(fname: str) -> str:
    fn = str(fname).upper()
    if any(k in fn for k in ("SMA", "EMA", "ADX", "MOMENTUM")):
        return "TREND"
    if any(k in fn for k in ("RSI", "STOCH", "MACD", "RETURN_LAG", "GAP", "CANDLE")):
        return "MOMENTUM"
    if any(k in fn for k in ("VOLATILITY", "ATR", "PARKINSON", "BB_WIDTH")):
        return "VOLATILITY"
    if any(k in fn for k in ("VOL_RATIO", "VWAP", "MFI", "OBV")):
        return "VOLUME / FLOW"
    return "MEAN-REVERSION"


@st.cache_data(ttl=300, show_spinner=False)
def _compute_xai_telemetry_cached(ticker: str, df_imp_records: tuple, df_ind_tail_json: str):
    """Vectorized 60D Z-score, percentile rank, and factor-family rollup (~0 ms warm)."""
    df_imp = pd.DataFrame(list(df_imp_records), columns=["Feature", "Importance"])
    df_imp["Importance_%"] = df_imp["Importance"] * 100.0
    df_imp["Cumulative_%"] = df_imp["Importance_%"].cumsum()
    df_imp["Factor_Group"] = df_imp["Feature"].apply(_classify_xai_factor)

    df_tail = pd.read_json(io.StringIO(df_ind_tail_json), orient="split")
    latest = df_tail.iloc[-1] if not df_tail.empty else pd.Series(dtype=float)

    rows = []
    for _, r in df_imp.iterrows():
        fname = str(r["Feature"])
        val = float(latest[fname]) if (fname in latest.index and pd.notna(latest[fname])) else np.nan
        z60, pct60, state = np.nan, np.nan, "N/A"
        if fname in df_tail.columns and pd.notna(val):
            ser = pd.to_numeric(df_tail[fname], errors="coerce").dropna()
            if len(ser) >= 10:
                mu, sd = float(ser.mean()), float(ser.std())
                z60 = (val - mu) / (sd + 1e-8)
                pct60 = float((ser <= val).mean() * 100.0)
                if z60 >= 1.8:
                    state = "EXTREME HIGH 🔥"
                elif z60 >= 0.75:
                    state = "ELEVATED 🟢"
                elif z60 <= -1.8:
                    state = "EXTREME LOW ❄️"
                elif z60 <= -0.75:
                    state = "DEPRESSED 🔴"
                else:
                    state = "NEUTRAL ⚪"
        rows.append(
            {
                "Feature": fname,
                "Factor": r["Factor_Group"],
                "Weight_%": round(float(r["Importance_%"]), 2),
                "Cumulative_%": round(float(r["Cumulative_%"]), 2),
                "Latest": round(val, 4) if pd.notna(val) else np.nan,
                "60D_ZScore": round(z60, 2) if pd.notna(z60) else np.nan,
                "60D_Pctile": round(pct60, 1) if pd.notna(pct60) else np.nan,
                "Regime_State": state,
            }
        )

    df_tele = pd.DataFrame(rows)
    df_grp = df_imp.groupby("Factor_Group", as_index=False)["Importance_%"].sum().sort_values("Importance_%", ascending=False)
    return df_tele, df_grp


with tab_explain:
    t_xai0 = time.perf_counter()
    st.markdown("### 🔥 EXPLAINABLE AI — ZERO-LATENCY PARETO & LIVE FACTOR TELEMETRY")

    # Zero-Latency Auto-Hydration (no Tab 1 blocker)
    if "advisory_data" not in st.session_state or st.session_state["advisory_data"].get("ticker") != selected_stock:
        req_p_xai = "10y" if (horizon_days >= 252 and period in ["1y", "2y"]) else period
        auto_xai = run_terminal_pipeline_cached(selected_stock, asset_class, req_p_xai, interval, horizon_days)
        if auto_xai is not None:
            auto_xai = dict(auto_xai)
            auto_xai["currency"] = cur_sym
            auto_xai["mode"] = mode
            auto_xai["req_period"] = req_p_xai
            st.session_state["advisory_data"] = auto_xai

    if "advisory_data" in st.session_state and st.session_state["advisory_data"].get("ticker") == selected_stock:
        data = st.session_state["advisory_data"]
        df_imp_raw = data["df_importance"].copy()
        ens_w = data.get("ensemble_weights", [0.50, 0.30, 0.20])
        ens_brk = data["pred"].get("ensemble_breakdown", {})
        dir_acc_x = float(data["metrics"]["dir_acc"])
        win_pct_x = dir_acc_x * 100.0 if dir_acc_x <= 1.0 else dir_acc_x

        # Cached vectorized 60D Z-score + factor family attribution
        imp_tuples = tuple((str(r["Feature"]), float(r["Importance"])) for _, r in df_imp_raw.iterrows())
        tail_json = data["df_ind"].tail(60).to_json(orient="split")
        df_tele, df_grp = _compute_xai_telemetry_cached(selected_stock, imp_tuples, tail_json)

        # Ensemble Weight & Model Attribution KPI Strip
        ew1, ew2, ew3, ew4, ew5 = st.columns(5)
        ew1.metric("XGBOOST WEIGHT", f"{ens_w[0] * 100:.1f}%", f"Pred {ens_brk.get('xgb_pct', 0.0):+.2f}%")
        ew2.metric("EXTRATREES WEIGHT", f"{ens_w[1] * 100:.1f}%", f"Pred {ens_brk.get('extratrees_pct', 0.0):+.2f}%")
        ew3.metric("RIDGE WEIGHT", f"{ens_w[2] * 100:.1f}%", f"Pred {ens_brk.get('ridge_pct', 0.0):+.2f}%")
        ew4.metric("MODEL AGREEMENT", f"{ens_brk.get('agreement_pct', 100.0):.0f}%", f"OOS Win {win_pct_x:.1f}%")
        ew5.metric("OOS MAE / R²", f"{data['metrics']['mae'] * 100:.2f}%", f"R² {data['metrics']['r2']:+.3f}")

        # Instant 0-ms Interactive Filters
        xf1, xf2, xf3 = st.columns([0.42, 0.34, 0.24])
        with xf1:
            factor_filter = st.selectbox(
                "> FILTER FACTOR FAMILY",
                ["ALL FACTORS"] + df_grp["Factor_Group"].tolist(),
                key="xai_factor_filter",
            )
        with xf2:
            top_k = st.slider("> TOP FEATURES DISPLAYED", 5, min(25, len(df_tele)), min(15, len(df_tele)), 1, key="xai_top_k")
        with xf3:
            st.markdown("<br>", unsafe_allow_html=True)
            st.download_button(
                "📥 EXPORT XAI (.CSV)",
                df_tele.to_csv(index=False).encode("utf-8"),
                f"XAI_Telemetry_{selected_stock}.csv",
                "text/csv",
                key="xai_dl_csv",
            )

        df_plot = df_tele if factor_filter == "ALL FACTORS" else df_tele[df_tele["Factor"] == factor_filter]
        df_plot = df_plot.head(top_k).copy()

        # Dual Visual: Pareto Attribution Curve + Factor-Family Share Donut
        ch1, ch2 = st.columns([0.68, 0.32])
        with ch1:
            fig_imp = make_subplots(specs=[[{"secondary_y": True}]])
            fig_imp.add_trace(
                go.Bar(
                    x=df_plot["Feature"],
                    y=df_plot["Weight_%"],
                    name="Feature Share (%)",
                    marker_color="#00F0FF",
                ),
                secondary_y=False,
            )
            fig_imp.add_trace(
                go.Scatter(
                    x=df_plot["Feature"],
                    y=df_plot["Cumulative_%"],
                    name="Cumulative Pareto (%)",
                    mode="lines+markers",
                    line=dict(color="#00FF66", width=2.5),
                ),
                secondary_y=True,
            )
            fig_imp.update_layout(
                template="plotly_dark",
                plot_bgcolor="#020204",
                paper_bgcolor="#020204",
                height=400,
                title=f"Top {len(df_plot)} Alpha Drivers — Pareto Cumulative Attribution",
                xaxis_tickangle=-35,
                legend=dict(orientation="h", y=1.08),
                margin=dict(l=10, r=10, t=42, b=10),
            )
            fig_imp.update_yaxes(title_text="Importance (%)", secondary_y=False)
            fig_imp.update_yaxes(title_text="Cumulative (%)", range=[0, 105], secondary_y=True)
            st.plotly_chart(fig_imp, use_container_width=True)

        with ch2:
            fig_pie = go.Figure(
                go.Pie(
                    labels=df_grp["Factor_Group"],
                    values=df_grp["Importance_%"],
                    hole=0.52,
                    marker=dict(colors=["#00F0FF", "#00FF66", "#FFB000", "#A855F7", "#FF3366"]),
                    textinfo="label+percent",
                    textfont=dict(size=10),
                )
            )
            fig_pie.update_layout(
                template="plotly_dark",
                plot_bgcolor="#020204",
                paper_bgcolor="#020204",
                height=400,
                title="Factor Family Weighting",
                showlegend=False,
                margin=dict(l=10, r=10, t=42, b=10),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        st.caption(f"⚡ XAI Telemetry rendered in **{(time.perf_counter() - t_xai0) * 1000:.1f} ms** (Zero-Latency Cache)")
        st.markdown("#### 📡 LIVE FEATURE READINGS & 60-DAY REGIME Z-SCORES")
        st.dataframe(
            df_plot,
            column_config={
                "Weight_%": st.column_config.ProgressColumn("Weight (%)", min_value=0, max_value=float(max(10.0, df_tele["Weight_%"].max())), format="%.2f%%"),
                "60D_Pctile": st.column_config.ProgressColumn("60D %ile", min_value=0, max_value=100, format="%.0f%%"),
            },
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.error(f"Insufficient market data available to compute XAI telemetry for `{selected_stock}`.")

# ------------------------------------------------------------------------------
# [5] MONTE CARLO TAB — ZERO-LATENCY C++17 OPENMP STOCHASTIC ENGINE
#     WITH FULL INSTITUTIONAL EXPLANATIONS & INTERACTIVE TP/SL BARRIER RACE
# ------------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def _run_mc_cached_engine(
    ticker: str,
    spot: float,
    drift: float,
    daily_vol: float,
    tp_val: float,
    sl_val: float,
    horizon: int,
    n_sims: int,
    seed: int,
):
    """Cached C++17 OpenMP Student-t(df=6) GBM + Fused First-Passage Barrier Race (~0 ms warm)."""
    t0 = time.perf_counter()
    if run_mc_fast is not None:
        sim_mat, summ, eng_lbl, _ = run_mc_fast(
            spot=float(spot),
            drift=float(drift),
            daily_vol=float(daily_vol),
            tp=float(tp_val),
            sl=float(sl_val),
            horizon=int(horizon),
            n_sims=int(n_sims),
            seed=int(seed),
        )
    else:
        rng = np.random.default_rng(int(seed))
        shocks = rng.standard_t(6.0, size=(int(horizon), int(n_sims))) * np.sqrt(4.0 / 6.0)
        cum = np.vstack([np.zeros((1, int(n_sims))), np.cumsum(drift + daily_vol * shocks, axis=0)])
        sim_mat = np.maximum(spot * np.exp(cum), 0.01)
        eng_lbl = f"NumPy Fallback ({(time.perf_counter() - t0) * 1000:.1f} ms)"
        summ = {}

    term_px = sim_mat[-1]
    is_long = tp_val >= spot

    # Percentile paths across time
    pct_paths = {
        "p5": np.percentile(sim_mat, 5, axis=1),
        "p25": np.percentile(sim_mat, 25, axis=1),
        "p50": np.percentile(sim_mat, 50, axis=1),
        "p75": np.percentile(sim_mat, 75, axis=1),
        "p95": np.percentile(sim_mat, 95, axis=1),
    }

    # Exact barrier race & path-stress metrics
    if "tp_first_pct" in summ:
        prob_profit = float(summ["prob_profit"])
        prob_touch_tp = float(summ.get("prob_touch_tp", summ["tp_first_pct"]))
        prob_touch_sl = float(summ.get("prob_touch_sl", summ["sl_first_pct"]))
        tp_first_pct = float(summ["tp_first_pct"])
        sl_first_pct = float(summ["sl_first_pct"])
        med_intra_dd = float(summ["med_intra_dd"])
    else:
        prob_profit = float((term_px > spot).mean() * 100.0) if is_long else float((term_px < spot).mean() * 100.0)
        path_body = sim_mat[1:]
        tp_hit = (path_body >= tp_val) if is_long else (path_body <= tp_val)
        sl_hit = (path_body <= sl_val) if is_long else (path_body >= sl_val)
        prob_touch_tp = float(tp_hit.any(axis=0).mean() * 100.0)
        prob_touch_sl = float(sl_hit.any(axis=0).mean() * 100.0)
        tp_day = np.where(tp_hit.any(axis=0), np.argmax(tp_hit, axis=0), horizon + 5)
        sl_day = np.where(sl_hit.any(axis=0), np.argmax(sl_hit, axis=0), horizon + 5)
        tp_first_pct = float(((tp_day < sl_day) & (tp_day <= horizon)).mean() * 100.0)
        sl_first_pct = float(((sl_day < tp_day) & (sl_day <= horizon)).mean() * 100.0)
        run_max = np.maximum.accumulate(sim_mat, axis=0)
        med_intra_dd = float(np.median(((sim_mat - run_max) / run_max).min(axis=0)) * 100.0)

    neither_pct = max(0.0, 100.0 - tp_first_pct - sl_first_pct)
    term_rets = ((term_px / spot) - 1.0) * 100.0
    mc_var95_pct = float(np.percentile(term_rets, 5))
    mc_cvar95_pct = float(term_rets[term_rets <= mc_var95_pct].mean()) if np.any(term_rets <= mc_var95_pct) else mc_var95_pct

    # Save only 25 sample trajectories + terminal array so cache footprint stays tiny & instant
    sample_idx = np.linspace(0, sim_mat.shape[1] - 1, min(25, sim_mat.shape[1]), dtype=int)
    sample_paths = sim_mat[:, sample_idx]

    stats = {
        "mc_mean": float(np.mean(term_px)),
        "mc_std": float(np.std(term_px)),
        "mc_median": float(np.median(term_px)),
        "prob_profit": prob_profit,
        "prob_touch_tp": prob_touch_tp,
        "prob_touch_sl": prob_touch_sl,
        "tp_first_pct": tp_first_pct,
        "sl_first_pct": sl_first_pct,
        "neither_pct": neither_pct,
        "med_intra_dd": med_intra_dd,
        "mc_var95_pct": mc_var95_pct,
        "mc_cvar95_pct": mc_cvar95_pct,
        "n_sims": int(sim_mat.shape[1]),
        "eng_lbl": eng_lbl,
    }
    return term_px, pct_paths, sample_paths, stats


with tab_monte:
    t_mc0 = time.perf_counter()
    st.markdown("### 📊 C++17 OPENMP STOCHASTIC MONTE CARLO & BARRIER RACE ENGINE")

    # Zero-Latency Auto-Hydration (no Tab 1 blocker)
    if "advisory_data" not in st.session_state or st.session_state["advisory_data"].get("ticker") != selected_stock:
        req_p_mc = "10y" if (horizon_days >= 252 and period in ["1y", "2y"]) else period
        auto_mc = run_terminal_pipeline_cached(selected_stock, asset_class, req_p_mc, interval, horizon_days)
        if auto_mc is not None:
            auto_mc = dict(auto_mc)
            auto_mc["currency"] = cur_sym
            auto_mc["mode"] = mode
            auto_mc["req_period"] = req_p_mc
            st.session_state["advisory_data"] = auto_mc

    if "advisory_data" in st.session_state and st.session_state["advisory_data"].get("ticker") == selected_stock:
        data = st.session_state["advisory_data"]
        c_sym_m = data.get("currency", cur_sym)
        spot_m = float(data["current_price"])
        pred_m = data["pred"]
        hor_m = int(data["horizon"])
        df_ind_m = data["df_ind"]

        # Regime-blended volatility (60% recent 60D + 40% structural full-sample)
        c_ser_m = extract_series(df_ind_m, "Close").dropna()
        log_rets_m = np.log(c_ser_m / c_ser_m.shift(1)).dropna()
        full_v = float(log_rets_m.std()) if len(log_rets_m) > 5 else 0.015
        rec_v = float(log_rets_m.tail(60).std()) if len(log_rets_m) >= 20 else full_v
        d_vol = max(0.003, 0.60 * rec_v + 0.40 * full_v)
        mu_m = float(log_rets_m.mean()) if len(log_rets_m) > 5 else 0.0003
        drift_m = mu_m - 0.5 * (d_vol ** 2)

        # Interactive C++ Simulation Controls (including custom What-If TP / SL barriers)
        mc1, mc2, mc3, mc4 = st.columns([0.32, 0.24, 0.24, 0.20])
        with mc1:
            n_paths_ui = st.select_slider(
                "> PATHS (STUDENT-t df=6)",
                options=[5000, 10000, 20000, 50000],
                value=20000 if CPP_ENABLED else 5000,
                key="mc_paths_v2",
            )
        with mc2:
            tp_custom = st.number_input(
                f"> TAKE PROFIT BARRIER ({c_sym_m})",
                value=round(float(pred_m["take_profit"]), 2),
                step=max(0.5, round(spot_m * 0.005, 2)),
                key=f"mc_tp_{selected_stock}",
            )
        with mc3:
            sl_custom = st.number_input(
                f"> STOP LOSS BARRIER ({c_sym_m})",
                value=round(float(pred_m["stop_loss"]), 2),
                step=max(0.5, round(spot_m * 0.005, 2)),
                key=f"mc_sl_{selected_stock}",
            )
        with mc4:
            mc_seed = st.number_input("> RNG SEED", min_value=1, max_value=99999, value=42, step=1, key="mc_seed_v2")

        term_px, pct_paths, sample_paths, st_mc = _run_mc_cached_engine(
            ticker=selected_stock,
            spot=spot_m,
            drift=drift_m,
            daily_vol=d_vol,
            tp_val=float(tp_custom),
            sl_val=float(sl_custom),
            horizon=hor_m,
            n_sims=int(n_paths_ui),
            seed=int(mc_seed),
        )

        # Barrier-race Expected Value (EV) per share
        is_long_m = tp_custom >= spot_m
        tp_gain = abs(tp_custom - spot_m)
        sl_loss = abs(spot_m - sl_custom)
        race_ev = (st_mc["tp_first_pct"] / 100.0) * tp_gain - (st_mc["sl_first_pct"] / 100.0) * sl_loss
        edge_ratio = st_mc["tp_first_pct"] / (st_mc["sl_first_pct"] + 1e-6)

        if race_ev > 0 and st_mc["tp_first_pct"] > st_mc["sl_first_pct"]:
            verdict_lbl, verdict_col = "POSITIVE STATISTICAL EDGE 🟢", "#00FF66"
            verdict_desc = (
                f"Across <b>{st_mc['n_sims']:,}</b> fat-tailed Student-t paths over <b>T+{hor_m} sessions</b>, "
                f"<b>{selected_stock}</b> hits your Take Profit (<b>{c_sym_m}{tp_custom:,.2f}</b>) before Stop Loss "
                f"(<b>{c_sym_m}{sl_custom:,.2f}</b>) <b>{st_mc['tp_first_pct']:.1f}%</b> of the time vs. "
                f"<b>{st_mc['sl_first_pct']:.1f}%</b> SL-first ({st_mc['neither_pct']:.1f}% expire between barriers). "
                f"Expected barrier payoff is <b>+{c_sym_m}{race_ev:,.2f}/share</b>."
            )
        elif race_ev > 0:
            verdict_lbl, verdict_col = "ASYMMETRIC PAYOFF EDGE (HIGHER SL HIT RATE) 🟡", "#FFB000"
            verdict_desc = (
                f"Stop Loss triggers first more often (<b>{st_mc['sl_first_pct']:.1f}%</b> vs. <b>{st_mc['tp_first_pct']:.1f}%</b> TP-first), "
                f"but because your reward distance (<b>{c_sym_m}{tp_gain:,.2f}</b>) exceeds your risk distance "
                f"(<b>{c_sym_m}{sl_loss:,.2f}</b>), expected payoff remains positive at <b>+{c_sym_m}{race_ev:,.2f}/share</b>. "
                f"Size conservatively and expect stop-outs."
            )
        else:
            verdict_lbl, verdict_col = "NEGATIVE / UNFAVORABLE BARRIER EDGE 🔴", "#FF3366"
            verdict_desc = (
                f"Under current regime volatility (<b>{d_vol * np.sqrt(252) * 100:.1f}% ann.</b>), "
                f"Stop Loss is hit first <b>{st_mc['sl_first_pct']:.1f}%</b> of the time vs. <b>{st_mc['tp_first_pct']:.1f}%</b> TP-first, "
                f"yielding a negative expected barrier payoff of <b>{c_sym_m}{race_ev:,.2f}/share</b>. "
                f"Consider widening Stop Loss outside normal noise (median intra-drawdown is <b>{st_mc['med_intra_dd']:.2f}%</b>) or waiting for a pullback."
            )

        st.markdown(
            f"""
            <div style="background: linear-gradient(90deg, rgba(0,240,255,0.06) 0%, #05060c 100%);
                        border:1px solid #1a1a2e; border-left:4px solid {verdict_col};
                        padding:14px 18px; margin:8px 0 14px 0;">
                <div style="font-size:0.78rem; font-weight:800; color:{verdict_col}; letter-spacing:1px; margin-bottom:6px;">
                    🧠 STOCHASTIC DESK VERDICT: {verdict_lbl}
                </div>
                <div style="font-size:0.84rem; color:#D8DCE8; line-height:1.6;">{verdict_desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(
            f"⚡ Compute Kernel: **{st_mc['eng_lbl']}** | UI Latency: **{(time.perf_counter() - t_mc0) * 1000:.1f} ms** | "
            f"Blended Daily σ: **{d_vol * 100:.2f}%** ({d_vol * np.sqrt(252) * 100:.1f}% Ann.) | Daily Drift μ: **{mu_m * 100:+.3f}%**"
        )

        # Core KPI Strip (6 Metrics)
        mk1, mk2, mk3, mk4, mk5, mk6 = st.columns(6)
        mk1.metric("MC MEAN TARGET", f"{c_sym_m}{st_mc['mc_mean']:,.2f}", f"{((st_mc['mc_mean'] / spot_m) - 1) * 100:+.2f}%")
        mk2.metric("PROFIT PROB", f"{st_mc['prob_profit']:.1f}%", "Terminal > Spot" if is_long_m else "Terminal < Spot")
        mk3.metric("TP-FIRST WIN", f"{st_mc['tp_first_pct']:.1f}%", f"Touch: {st_mc['prob_touch_tp']:.1f}%")
        mk4.metric("SL-FIRST HIT", f"{st_mc['sl_first_pct']:.1f}%", f"Touch: {st_mc['prob_touch_sl']:.1f}%")
        mk5.metric("MEDIAN INTRA-DD", f"{st_mc['med_intra_dd']:.2f}%", "Mid-Trade Heat")
        mk6.metric("MC 95% TAIL VaR", f"{st_mc['mc_var95_pct']:.2f}%", f"CVaR {st_mc['mc_cvar95_pct']:.2f}%")

        # Dual Visual: Probability Cone (+ 25 Sample Paths) & Terminal Return Histogram
        col_fan, col_hist = st.columns([0.60, 0.40])
        with col_fan:
            days_axis = list(range(len(pct_paths["p50"])))
            fig_mc = go.Figure()
            fig_mc.add_trace(
                go.Scatter(
                    x=days_axis + days_axis[::-1],
                    y=list(pct_paths["p95"]) + list(pct_paths["p5"])[::-1],
                    fill="toself",
                    fillcolor="rgba(0,240,255,0.10)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="5th–95th Band (90% CI)",
                )
            )
            fig_mc.add_trace(
                go.Scatter(
                    x=days_axis + days_axis[::-1],
                    y=list(pct_paths["p75"]) + list(pct_paths["p25"])[::-1],
                    fill="toself",
                    fillcolor="rgba(0,255,102,0.16)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="25th–75th IQR (50% Core)",
                )
            )
            for j in range(sample_paths.shape[1]):
                fig_mc.add_trace(
                    go.Scattergl(
                        x=days_axis,
                        y=sample_paths[:, j],
                        mode="lines",
                        line=dict(color="rgba(160, 190, 255, 0.14)", width=1),
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
            fig_mc.add_trace(go.Scatter(x=days_axis, y=pct_paths["p50"], line=dict(color="#00FF66", width=2.6), name="Median Path (P50)"))
            fig_mc.add_hline(y=tp_custom, line_dash="dash", line_color="#00FF66", annotation_text=f"TP {c_sym_m}{tp_custom:,.2f}")
            fig_mc.add_hline(y=sl_custom, line_dash="dash", line_color="#FF3366", annotation_text=f"SL {c_sym_m}{sl_custom:,.2f}")
            fig_mc.update_layout(
                template="plotly_dark",
                plot_bgcolor="#020204",
                paper_bgcolor="#020204",
                height=440,
                title=f"Fat-Tailed Student-t Cone ({st_mc['n_sims']:,} Paths + 25 Sample Trajectories)",
                xaxis_title="Trading Sessions Ahead",
                yaxis_title=f"Price ({c_sym_m})",
            )
            st.plotly_chart(fig_mc, use_container_width=True)

        with col_hist:
            term_rets = ((term_px / spot_m) - 1.0) * 100.0
            fig_h = go.Figure(go.Histogram(x=term_rets, nbinsx=55, marker_color="#00F0FF", opacity=0.85, name="Terminal Return %"))
            fig_h.add_vline(x=0.0, line_dash="dash", line_color="#FFFFFF", annotation_text="Breakeven")
            fig_h.add_vline(x=st_mc["mc_var95_pct"], line_dash="dot", line_color="#FF3366", annotation_text="P5 VaR")
            fig_h.add_vline(x=float(np.percentile(term_rets, 95)), line_dash="dot", line_color="#00FF66", annotation_text="P95")
            fig_h.update_layout(
                template="plotly_dark",
                plot_bgcolor="#020204",
                paper_bgcolor="#020204",
                height=440,
                title=f"Terminal Return Distribution (T+{hor_m})",
                xaxis_title="Terminal Return (%)",
                yaxis_title="Simulated Paths",
            )
            st.plotly_chart(fig_h, use_container_width=True)

        # Complete Percentile Scenario Matrix with Plain-English Meaning
        st.markdown("#### 📋 SCENARIO PERCENTILE MATRIX & RISK INTERPRETATION")
        scen_specs = [
            (1, "Extreme Tail Crash (P1)", "1-in-100 severe gap-down / black-swan stress scenario"),
            (5, "Downside Floor / 95% VaR (P5)", "95% of simulated outcomes finish above this price"),
            (25, "Conservative Lower Quartile (P25)", "Bearish-to-soft regime; lower edge of the core 50% band"),
            (50, "Base Case Median (P50)", "Exact midpoint outcome — half of paths finish higher, half lower"),
            (75, "Bullish Upper Quartile (P75)", "Favorable momentum regime; upper edge of the core 50% band"),
            (95, "High-Conviction Breakout (P95)", "Top 5% upside tail — strong trend acceleration scenario"),
            (99, "Extreme Upside Tail (P99)", "1-in-100 parabolic breakout / squeeze scenario"),
        ]
        scen_rows = []
        for q, lbl, desc in scen_specs:
            px_q = float(np.percentile(term_px, q))
            ret_q = ((px_q / spot_m) - 1.0) * 100.0
            scen_rows.append(
                {
                    "Scenario": lbl,
                    f"Projected Price ({c_sym_m})": round(px_q, 2),
                    "Return vs Spot (%)": f"{ret_q:+.2f}%",
                    "Plain-English Interpretation": desc,
                }
            )
        df_scen = pd.DataFrame(scen_rows)
        st.dataframe(df_scen, use_container_width=True, hide_index=True)

        # Collapsible Institutional Methodology & Metric Glossary
        with st.expander("📖 HOW TO READ THIS MONTE CARLO ENGINE (METHODOLOGY & METRICS EXPLAINED)", expanded=False):
            st.markdown(
                f"""
- **Why Student-t (df = 6) Fat-Tailed GBM instead of Normal (Gaussian) Monte Carlo?**
  Real Indian & global equities experience earnings gaps, RBI/Fed shocks, and circuit moves far more often than a standard bell curve predicts. Using a variance-normalized **Student-t distribution with 6 degrees of freedom** keeps prices strictly positive while modeling realistic crash and breakout tails.
- **Regime-Blended Volatility (60% Recent / 40% Structural):**
  Daily volatility blends the last 60 trading sessions (`60%`) with full historical volatility (`40%`) so the cone widens immediately during high-VIX regimes instead of lagging behind.
- **TP-First vs. SL-First Barrier Race (Path-Dependent Risk):**
  A stock can drop `-8%` on Day 3 (stopping you out) and still rally `+12%` by Day 21. Unlike simple terminal probability, our C++17 OpenMP kernel checks **every single day along every path** to measure whether **Take Profit** or **Stop Loss** is touched **first**.
- **Median Intra-Horizon Drawdown (Mid-Trade Heat):**
  Even winning trades dip before reaching target. This shows the typical peak-to-trough drawdown you must tolerate during the `{hor_m}`-session window—if your Stop Loss is tighter than this number, normal noise will frequently stop you out early.
- **MC 95% VaR & CVaR (Expected Shortfall):**
  **VaR 95%** (`{st_mc['mc_var95_pct']:.2f}%`) is the 5th-percentile loss boundary; **CVaR 95%** (`{st_mc['mc_cvar95_pct']:.2f}%`) is the average loss *when* things go worse than that 5% tail.
- **Interactive What-If Barriers:**
  Edit the **Take Profit** or **Stop Loss** boxes above to immediately re-run the C++17 barrier race and see how widening or tightening your levels changes win probability and expected payoff.
                """
            )
    else:
        st.error(f"Insufficient market data available to run Monte Carlo simulation for `{selected_stock}`.")

# ------------------------------------------------------------------------------
# [6] BATCH SCREENER // ZERO-LATENCY INSTITUTIONAL BLOCK-FLOW & DELIVERY SCANNER
# ------------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def _run_institutional_screener_cached(
    tickers_tuple: tuple,
    period_val: str,
    interval_val: str,
    horizon_val: int,
    max_scan_val: int,
    enrich_delivery: bool = True,
):
    """Parallel 8-thread setup scanner + parallel live NSE Delivery % & VWAP enrichment (5m cache)."""
    t0 = time.perf_counter()
    df_raw = run_batch_screener(
        list(tickers_tuple),
        period=period_val,
        interval=interval_val,
        horizon=horizon_val,
        max_scan=max_scan_val,
    )
    if df_raw is None or df_raw.empty:
        return pd.DataFrame(), 0.0

    df = df_raw.copy()
    deliv_map = {}
    vwap_map = {}

    if enrich_delivery and "Ticker" in df.columns:
        top_tks = [str(t) for t in df["Ticker"].head(15).tolist() if str(t).endswith(".NS")]

        def _fetch_flow(sym: str):
            d_pct, vw = np.nan, np.nan
            try:
                dp = nse_client.get_market_depth(sym)
                if dp and dp.get("delivery_pct") is not None:
                    d_pct = round(float(dp["delivery_pct"]), 1)
            except Exception:
                pass
            try:
                q = nse_client.get_equity_quote(sym)
                if q and q.get("vwap") and float(q["vwap"]) > 0:
                    vw = round(float(q["vwap"]), 2)
            except Exception:
                pass
            return sym, d_pct, vw

        with ThreadPoolExecutor(max_workers=8) as ex:
            for sym, d_pct, vw in ex.map(_fetch_flow, top_tks):
                deliv_map[sym] = d_pct
                vwap_map[sym] = vw

    df["NSE_Delivery_%"] = df["Ticker"].map(deliv_map)
    df["NSE_VWAP"] = df["Ticker"].map(vwap_map)
    df["Vs_VWAP_%"] = np.where(
        pd.notna(df["NSE_VWAP"]) & (df["NSE_VWAP"] > 0),
        ((df["LTP"] - df["NSE_VWAP"]) / df["NSE_VWAP"] * 100.0).round(2),
        np.nan,
    )

    # Institutional Flow Classification combining Signal + NSE Delivery % + Volume Ratio
    def _flow_tag(r):
        sig = str(r.get("Signal", "")).upper()
        dlv = r.get("NSE_Delivery_%")
        vr = float(r.get("Vol_Ratio", 1.0) or 1.0)
        is_buy = "BUY" in sig
        is_sell = "SELL" in sig
        high_deliv = pd.notna(dlv) and float(dlv) >= 45.0
        if is_buy and high_deliv:
            return "INST. ACCUMULATION 🟢"
        if is_buy and vr >= 1.5:
            return "BLOCK BREAKOUT ⚡"
        if is_buy:
            return "BULLISH SETUP 🟢"
        if is_sell and high_deliv:
            return "INST. DISTRIBUTION 🔴"
        if is_sell:
            return "SHORT PRESSURE 🔻"
        return "NEUTRAL / RANGE ⚪"

    df["Institutional_Flow"] = df.apply(_flow_tag, axis=1)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return df, elapsed_ms


with tab_screener:
    st.markdown("### 🖧 INSTITUTIONAL BATCH SCREENER // LIVE NSE DELIVERY & BLOCK-FLOW ENGINE")
    st.caption(
        "Parallel 8-thread asymmetric setup scanner with concurrent live NSE Delivery %, VWAP spread, volume-spike detection, and instant zero-latency filtering."
    )

    scr_universes = {
        "NIFTY 50 Institutional Leaders": [
            "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "BHARTIARTL.NS",
            "SBIN.NS", "ITC.NS", "LT.NS", "BAJFINANCE.NS", "AXISBANK.NS", "KOTAKBANK.NS",
            "SUNPHARMA.NS", "MARUTI.NS", "M&M.NS", "TITAN.NS", "HCLTECH.NS", "WIPRO.NS",
            "NTPC.NS", "TRENT.NS", "BEL.NS", "TATAMOTORS.NS", "JSWSTEEL.NS", "TATASTEEL.NS",
            "POWERGRID.NS", "ULTRACEMCO.NS", "ASIANPAINT.NS", "ADANIENT.NS", "BAJAJFINSV.NS", "COALINDIA.NS",
        ],
        "NIFTY Bank & NBFCs": [
            "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "AXISBANK.NS", "KOTAKBANK.NS",
            "INDUSINDBK.NS", "BANKBARODA.NS", "PNB.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS",
            "JIOFIN.NS", "SHRIRAMFIN.NS", "CHOLAFIN.NS", "PFC.NS", "RECLTD.NS",
        ],
        "NIFTY IT & Digital": [
            "TCS.NS", "INFY.NS", "HCLTECH.NS", "WIPRO.NS", "TECHM.NS",
            "LTIM.NS", "PERSISTENT.NS", "COFORGE.NS", "MPHASIS.NS", "TATAELXSI.NS",
        ],
        "NIFTY Auto & Metals": [
            "MARUTI.NS", "M&M.NS", "TATAMOTORS.NS", "BAJAJ-AUTO.NS", "EICHERMOT.NS",
            "HEROMOTOCO.NS", "TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS", "VEDL.NS",
        ],
        "NIFTY Pharma & Healthcare": [
            "SUNPHARMA.NS", "CIPLA.NS", "DRREDDY.NS", "DIVISLAB.NS", "APOLLOHOSP.NS",
            "LUPIN.NS", "AUROPHARMA.NS", "TORNTPHARM.NS", "ALKEM.NS", "BIOCON.NS",
        ],
        "Full NSE Universe (Top N)": nse_symbols,
    }

    sc1, sc2, sc3, sc4 = st.columns([0.36, 0.24, 0.20, 0.20])
    with sc1:
        scr_preset = st.selectbox("> SECTOR / UNIVERSE BASKET", list(scr_universes.keys()), key="scr_preset_v2")
    with sc2:
        pool_now = scr_universes[scr_preset]
        max_avail = max(5, min(40, len(pool_now)))
        scan_depth = st.slider("> SCAN DEPTH", min_value=5, max_value=max_avail, value=min(15, max_avail), step=1, key="scr_depth_v2")
    with sc3:
        enrich_dlv = st.checkbox("Live NSE Delivery + VWAP", value=True, key="scr_enrich_dlv")
    with sc4:
        st.markdown("<br>", unsafe_allow_html=True)
        run_scr_btn = st.button("> RUN BATCH SCAN", type="primary", key="scr_run_btn_v2")

    if run_scr_btn:
        t_scr0 = time.perf_counter()
        with st.spinner(f"Scanning {scan_depth} equities from {scr_preset} across 8 threads..."):
            df_scr, eng_ms = _run_institutional_screener_cached(
                tuple(pool_now), period, interval, horizon_days, scan_depth, enrich_dlv
            )
            if df_scr is None or df_scr.empty:
                st.warning("No qualifying setups returned for the selected basket and depth.")
            else:
                st.session_state["screener_v2_res"] = {
                    "df": df_scr,
                    "basket": scr_preset,
                    "ui_ms": (time.perf_counter() - t_scr0) * 1000.0,
                    "eng_ms": eng_ms,
                }

    if "screener_v2_res" in st.session_state:
        sres = st.session_state["screener_v2_res"]
        df_base = sres["df"].copy()

        st.caption(
            f"⚡ Completed in **{sres['ui_ms']:.0f} ms** | Basket: **{sres['basket']}** | "
            f"Scanned: **{len(df_base)}** setups | Horizon: **T+{horizon_days} Sessions**"
        )

        # Instant Zero-Latency Post-Scan Filters (No Re-Scan!)
        fl1, fl2, fl3, fl4 = st.columns([0.26, 0.24, 0.25, 0.25])
        with fl1:
            sig_filter = st.selectbox("> SIGNAL FILTER", ["ALL SETUPS", "BULLISH ONLY (BUY)", "BEARISH ONLY (SELL)"], key="scr_sig_v2")
        with fl2:
            min_setup = st.slider("> MIN SETUP SCORE", 0, 100, 40, 5, key="scr_min_score_v2")
        with fl3:
            min_rr_scr = st.slider("> MIN RISK / REWARD", 0.0, 3.5, 1.0, 0.2, key="scr_min_rr_v2")
        with fl4:
            vol_only = st.checkbox("Block / Elevated Volume Only", value=False, key="scr_vol_only")

        df_f = df_base.copy()
        if sig_filter == "BULLISH ONLY (BUY)":
            df_f = df_f[df_f["Signal"].astype(str).str.contains("BUY", case=False, na=False)]
        elif sig_filter == "BEARISH ONLY (SELL)":
            df_f = df_f[df_f["Signal"].astype(str).str.contains("SELL", case=False, na=False)]
        df_f = df_f[(df_f["Setup_Score"] >= min_setup) & (df_f["Risk_Reward"] >= min_rr_scr)]
        if vol_only:
            df_f = df_f[df_f["Vol_Ratio"] >= 1.5]

        # Top 3 Institutional Highlight Cards
        if not df_f.empty:
            top3_s = df_f.head(3)
            c_cards = st.columns(len(top3_s))
            for idx_c, (_, r_c) in enumerate(top3_s.iterrows()):
                is_b = "BUY" in str(r_c["Signal"]).upper()
                acc = "#00FF66" if is_b else ("#FF3366" if "SELL" in str(r_c["Signal"]).upper() else "#FFB000")
                dlv_str = f"{r_c['NSE_Delivery_%']:.1f}%" if pd.notna(r_c.get("NSE_Delivery_%")) else "N/A"
                vw_str = f"{r_c['Vs_VWAP_%']:+.2f}%" if pd.notna(r_c.get("Vs_VWAP_%")) else "N/A"
                with c_cards[idx_c]:
                    st.markdown(
                        f"""
                        <div style="background:linear-gradient(135deg,#0d0f1a 0%,#04050a 100%);
                                    border:1px solid #1a1a2e; border-top:3px solid {acc}; padding:12px 15px;">
                            <div style="display:flex; justify-content:space-between; font-size:0.68rem; color:{acc}; font-weight:800;">
                                <span>#{idx_c+1} {r_c['Institutional_Flow']}</span>
                                <span>SCORE: {r_c['Setup_Score']:.1f}</span>
                            </div>
                            <div style="font-size:1.28rem; font-weight:800; color:#FFF; margin:4px 0;">{r_c['Ticker']} <span style="font-size:0.85rem;color:#00F0FF;">₹{r_c['LTP']:,.2f}</span></div>
                            <div style="font-size:0.74rem; color:#D0D0D5; line-height:1.5; border-top:1px solid #1a1a2e; padding-top:6px;">
                                <div>MOVE: <b style="color:{acc};">{r_c['Expected_Move_%']:+.2f}%</b> &nbsp;|&nbsp; R:R: <b>1:{r_c['Risk_Reward']:.2f}</b> &nbsp;|&nbsp; VOL: <b>{r_c['Vol_Ratio']:.2f}x</b></div>
                                <div>DELIVERY: <b style="color:#00FF66;">{dlv_str}</b> &nbsp;|&nbsp; VS VWAP: <b style="color:#00F0FF;">{vw_str}</b></div>
                                <div>TP: <b style="color:#00FF66;">₹{r_c['Take_Profit']:,.2f}</b> &nbsp;|&nbsp; SL: <b style="color:#FF3366;">₹{r_c['Stop_Loss']:,.2f}</b></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            # Quadrant Bubble Chart: Risk/Reward vs Setup Score (Bubble Size = Volume Ratio)
            q_colors = [
                "#00FF66" if "BUY" in str(s).upper() else ("#FF3366" if "SELL" in str(s).upper() else "#FFB000")
                for s in df_f["Signal"]
            ]
            fig_q = go.Figure(
                go.Scatter(
                    x=df_f["Risk_Reward"],
                    y=df_f["Setup_Score"],
                    mode="markers+text",
                    text=df_f["Ticker"].str.replace(".NS", "", regex=False),
                    textposition="top center",
                    marker=dict(
                        size=np.clip(df_f["Vol_Ratio"].fillna(1.0) * 14.0, 10.0, 34.0),
                        color=q_colors,
                        opacity=0.85,
                        line=dict(width=1, color="#FFFFFF"),
                    ),
                    customdata=np.stack([df_f["Expected_Move_%"], df_f["OOS_Win_%"], df_f["NSE_Delivery_%"].fillna(-1)], axis=-1),
                    hovertemplate=(
                        "<b>%{text}</b><br>Setup Score: %{y:.1f}<br>R:R: 1:%{x:.2f}<br>"
                        "Move: %{customdata[0]:+.2f}%<br>OOS Win: %{customdata[1]:.1f}%<extra></extra>"
                    ),
                )
            )
            fig_q.update_layout(
                template="plotly_dark",
                plot_bgcolor="#020204",
                paper_bgcolor="#020204",
                height=380,
                title="Asymmetric Opportunity Map — Setup Score vs. Risk/Reward (Bubble = Volume Surge)",
                xaxis_title="Risk / Reward Ratio (1 : X)",
                yaxis_title="Composite Setup Score (0–100)",
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_q, use_container_width=True)

            st.markdown(f"#### 📋 INSTITUTIONAL SCREENER MATRIX ({len(df_f)} Matching Setups)")
            st.dataframe(
                df_f,
                column_config={
                    "Setup_Score": st.column_config.ProgressColumn("Setup Score", min_value=0, max_value=100, format="%.1f"),
                    "NSE_Delivery_%": st.column_config.ProgressColumn("NSE Delivery %", min_value=0, max_value=100, format="%.1f%%"),
                },
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "📥 EXPORT FILTERED SCREENER (.CSV)",
                df_f.to_csv(index=False).encode("utf-8"),
                f"Quantrix_Screener_{scr_preset.split(' ')[0]}_T{horizon_days}.csv",
                "text/csv",
                key="scr_dl_csv_v2",
            )
        else:
            st.info("No setups match your current post-scan filter sliders. Lower Min Setup Score or Min R:R.")

# ------------------------------------------------------------------------------
# [7] NLP & ALTDATA TAB — ZERO-LATENCY PARALLEL FILINGS + NEWS CATALYST ENGINE
#     WITH FULL INSTITUTIONAL VERDICT & PLAIN-ENGLISH EXPLANATIONS
# ------------------------------------------------------------------------------
@st.cache_data(ttl=180, show_spinner=False)
def _run_nlp_catalyst_engine_cached(ticker: str):
    """Concurrently ingest NSE Filings, Yahoo RSS, Google News RSS, and 6M volatility (3m cache)."""
    t0 = time.perf_counter()
    clean_sym = ticker.replace(".NS", "").replace(".BO", "").replace("^", "")
    is_indian = ticker.endswith(".NS") or ticker.endswith(".BO")

    def _fetch_nse_ann():
        out = []
        if ticker.endswith(".NS"):
            try:
                df_ann = nse_client.get_corporate_announcements(ticker, limit=15)
                for _, r in df_ann.iterrows():
                    out.append(
                        {
                            "title": f"{r['Subject']}: {r['Details']}".strip(": "),
                            "publisher": "NSE Corporate Filings",
                            "weight": 1.5,
                            "link": r["Filing PDF"],
                            "time_str": str(r["Date"])[:22],
                        }
                    )
            except Exception:
                pass
        return out

    def _fetch_yf_rss():
        out = []
        region = "IN" if is_indian else "US"
        lang = "en-IN" if is_indian else "en-US"
        url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region={region}&lang={lang}"
        try:
            res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6)
            if res.status_code == 200:
                root = ET.fromstring(res.text)
                for item in root.findall(".//item")[:12]:
                    out.append(
                        {
                            "title": item.find("title").text if item.find("title") is not None else "Headline",
                            "publisher": "Yahoo Finance RSS",
                            "weight": 1.0,
                            "link": item.find("link").text if item.find("link") is not None else "#",
                            "time_str": (item.find("pubDate").text or "Recent")[:22]
                            if item.find("pubDate") is not None
                            else "Recent",
                        }
                    )
        except Exception:
            pass
        return out

    def _fetch_gnews_rss():
        out = []
        q = f"{clean_sym}+NSE+stock" if is_indian else f"{clean_sym}+stock"
        url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
        try:
            res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6)
            if res.status_code == 200:
                root = ET.fromstring(res.text)
                for item in root.findall(".//item")[:10]:
                    out.append(
                        {
                            "title": item.find("title").text if item.find("title") is not None else "Headline",
                            "publisher": "Google News Wire",
                            "weight": 1.0,
                            "link": item.find("link").text if item.find("link") is not None else "#",
                            "time_str": (item.find("pubDate").text or "Recent")[:22]
                            if item.find("pubDate") is not None
                            else "Recent",
                        }
                    )
        except Exception:
            pass
        return out

    def _fetch_vol():
        try:
            raw_v = fetch_historical_data(ticker, period="6mo")
            if raw_v is not None and not raw_v.empty:
                c_s = extract_series(raw_v, "Close").dropna()
                d_sig = float(c_s.pct_change().dropna().std() * 100.0)
                return max(0.3, d_sig), float(c_s.iloc[-1])
        except Exception:
            pass
        return 1.5, 0.0

    with ThreadPoolExecutor(max_workers=4) as ex:
        f_nse = ex.submit(_fetch_nse_ann)
        f_yf = ex.submit(_fetch_yf_rss)
        f_gn = ex.submit(_fetch_gnews_rss)
        f_vol = ex.submit(_fetch_vol)

        items = _safe_future(f_nse, [], 10) + _safe_future(f_yf, [], 10) + _safe_future(f_gn, [], 10)
        d_sigma, last_px = _safe_future(f_vol, (0.015, 0.0), 10)

    # Deduplicate by normalized headline prefix
    seen = set()
    dedup_items = []
    for it in items:
        key = str(it.get("title", "")).strip().lower()[:70]
        if key and key not in seen:
            seen.add(key)
            dedup_items.append(it)

    if not dedup_items:
        return pd.DataFrame(), {"elapsed_ms": (time.perf_counter() - t0) * 1000.0, "d_sigma": d_sigma, "last_px": last_px}

    fin_bullish = {
        "surge", "jump", "gain", "growth", "profit", "beat", "bull", "rally", "record", "outperform",
        "upgrade", "buy", "positive", "expansion", "dividend", "revenue", "strong", "soar", "all-time",
        "acquisition", "partnership", "momentum", "approval", "breakthrough", "upside", "robust", "order",
        "award", "contract", "buyback", "bonus", "launch", "milestone", "raises", "higher", "outperforms",
    }
    fin_bearish = {
        "fall", "drop", "loss", "miss", "bear", "crash", "decline", "slump", "weak", "cut",
        "investigation", "downgrade", "sell", "risk", "lawsuit", "penalty", "plunge", "default",
        "bankruptcy", "debt", "layoff", "inflation", "recession", "headwind", "probe", "sanction",
        "fraud", "resign", "fine", "warning", "slips", "lower", "litigation", "notice", "show-cause",
    }
    negators = {"no", "not", "without", "never", "denies", "dismisses", "avoids"}

    def _tag_catalyst(text_l: str) -> str:
        if any(k in text_l for k in ("result", "quarter", "q1", "q2", "q3", "q4", "earnings", "profit", "revenue", "ebitda")):
            return "EARNINGS / RESULTS 📊"
        if any(k in text_l for k in ("dividend", "buyback", "bonus", "split", "payout")):
            return "DIVIDEND / BUYBACK 💰"
        if any(k in text_l for k in ("order", "contract", "award", "acquisition", "merger", "joint venture", "deal", "launch")):
            return "ORDER / M&A CATALYST 🚀"
        if any(k in text_l for k in ("penalty", "fine", "sebi", "probe", "lawsuit", "litigation", "tax", "notice", "investigation")):
            return "REGULATORY / LEGAL ⚠️"
        if any(k in text_l for k in ("target", "upgrade", "downgrade", "brokerage", "buy", "sell", "outperform", "rating")):
            return "ANALYST RATING 🎯"
        return "CORPORATE UPDATE 📰"

    rows = []
    tot_bull, tot_bear = 0, 0
    for it in dedup_items:
        title = str(it.get("title", "Corporate Update"))
        raw_words = [w.strip('.,!?:;"()[]{}').lower() for w in title.split()]
        b_hits, r_hits = [], []
        for idx_w, w in enumerate(raw_words):
            prev_neg = idx_w > 0 and raw_words[idx_w - 1] in negators
            if w in fin_bullish:
                (r_hits if prev_neg else b_hits).append(w)
            elif w in fin_bearish:
                (b_hits if prev_neg else r_hits).append(w)

        tot_bull += len(b_hits)
        tot_bear += len(r_hits)
        net = len(b_hits) - len(r_hits)
        if net > 0:
            s_lbl = "BULLISH 🟢"
            pol = min(1.0, 0.25 + net * 0.28)
        elif net < 0:
            s_lbl = "BEARISH 🔴"
            pol = max(-1.0, -0.25 + net * 0.28)
        else:
            s_lbl = "NEUTRAL ⚪"
            pol = 0.0

        matched_str = ", ".join([f"+{w}" for w in b_hits] + [f"-{w}" for w in r_hits]) or "—"
        rows.append(
            {
                "Time": it.get("time_str", "Recent"),
                "Source": it.get("publisher", "Wire"),
                "Weight": float(it.get("weight", 1.0)),
                "Catalyst": _tag_catalyst(title.lower()),
                "Headline": title,
                "Sentiment": s_lbl,
                "Polarity": round(pol, 2),
                "Matched_Tokens": matched_str,
                "Link": it.get("link", "#"),
            }
        )

    df_nlp = pd.DataFrame(rows)
    # Source-weighted composite sentiment (-100 to +100)
    w_sum = float(df_nlp["Weight"].sum()) + 1e-8
    weighted_pol = float((df_nlp["Polarity"] * df_nlp["Weight"]).sum() / w_sum)
    composite_score = round(weighted_pol * 100.0, 1)
    est_impact_pct = (composite_score / 100.0) * d_sigma * 0.65

    meta = {
        "composite_score": composite_score,
        "est_impact_pct": est_impact_pct,
        "d_sigma": d_sigma,
        "last_px": last_px,
        "tot_bull": tot_bull,
        "tot_bear": tot_bear,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }
    return df_nlp, meta


with tab_nlp:
    st.markdown("### 🧠 ADVANCED FINANCIAL NLP // NSE FILINGS & CATALYST IMPACT ENGINE")
    st.caption(
        f"Parallel multi-source ingestion (Official NSE Corporate Filings 1.5× weight + Yahoo Finance RSS + Google News Wire) "
        f"with negation-aware scoring and volatility-scaled 1D impact for `{selected_stock}`."
    )

    nc1, nc2 = st.columns([0.70, 0.30])
    with nc1:
        run_nlp_btn = st.button("> RUN ZERO-LATENCY NLP & CATALYST SCAN", type="primary", key="nlp_run_v2")
    with nc2:
        force_nlp = st.button("↻ FORCE LIVE REFRESH", key="nlp_force_v2")

    if force_nlp:
        _run_nlp_catalyst_engine_cached.clear()

    if run_nlp_btn or force_nlp or st.session_state.get("nlp_v2_tk") == selected_stock:
        if run_nlp_btn or force_nlp or "nlp_v2_res" not in st.session_state or st.session_state.get("nlp_v2_tk") != selected_stock:
            t_u0 = time.perf_counter()
            with st.spinner(f"Ingesting NSE filings & multi-source news wire for {selected_stock}..."):
                df_nlp, meta = _run_nlp_catalyst_engine_cached(selected_stock)
                st.session_state["nlp_v2_res"] = (df_nlp, meta, (time.perf_counter() - t_u0) * 1000.0)
                st.session_state["nlp_v2_tk"] = selected_stock

        df_nlp, meta, ui_ms = st.session_state["nlp_v2_res"]

        if df_nlp is None or df_nlp.empty:
            st.warning(f"No recent NSE filings or news items found for `{selected_stock}`.")
        else:
            comp = meta["composite_score"]
            imp_pct = meta["est_impact_pct"]
            d_sig = meta["d_sigma"]
            last_px = meta["last_px"]
            px_shock = (imp_pct / 100.0) * last_px if last_px > 0 else 0.0

            if comp > 15:
                consensus, v_col = "STRONG BULLISH ALPHA 🟢", "#00FF66"
                v_note = "Filings and news wire show a clear positive tilt with institutional catalyst tailwinds."
            elif comp > 0:
                consensus, v_col = "MODERATE BULLISH 🟢", "#00F0FF"
                v_note = "Net positive headline tone, though without extreme catalyst acceleration."
            elif comp < -15:
                consensus, v_col = "STRONG BEARISH RISK 🔴", "#FF3366"
                v_note = "Material negative keywords detected across filings/news—watch for gap-down or stop-hunting risk."
            elif comp < 0:
                consensus, v_col = "MODERATE BEARISH 🔴", "#FFB000"
                v_note = "Mild negative headline skew; avoid chasing breakouts until tone stabilizes."
            else:
                consensus, v_col = "NEUTRAL / BALANCED ⚪", "#9CA3AF"
                v_note = "Routine corporate disclosures with balanced or neutral sentiment; technicals and flows dominate."

            top_cat = df_nlp["Catalyst"].value_counts().index[0]
            nse_sub = df_nlp[df_nlp["Source"] == "NSE Corporate Filings"]
            nse_pol_str = f"{nse_sub['Polarity'].mean() * 100:+.1f}" if not nse_sub.empty else "N/A"

            # Dynamic Plain-English Event-Desk Verdict Banner
            st.markdown(
                f"""
                <div style="background:linear-gradient(90deg, rgba(0,240,255,0.06) 0%, #05060c 100%);
                            border:1px solid #1a1a2e; border-left:4px solid {v_col}; padding:14px 18px; margin:8px 0 14px 0;">
                    <div style="font-size:0.78rem; font-weight:800; color:{v_col}; letter-spacing:1px; margin-bottom:5px;">
                        🧠 EVENT-DESK VERDICT: {consensus}
                    </div>
                    <div style="font-size:0.84rem; color:#D8DCE8; line-height:1.6;">
                        {v_note} Dominant theme: <b>{top_cat}</b>.
                        Weighted Sentiment Index sits at <b>{comp:+.1f}/100</b> (Official NSE Filings score: <b>{nse_pol_str}</b>),
                        implying a volatility-scaled 1D sentiment impulse of <b>{imp_pct:+.2f}%</b>
                        ({f'<b>{cur_sym}{px_shock:+.2f}/sh</b>' if last_px > 0 else 'N/A'} based on 1D σ = <b>{d_sig:.2f}%</b>).
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.caption(f"⚡ NLP Pipeline Latency: **{ui_ms:.0f} ms** | Items Analyzed: **{len(df_nlp)}** (Deduplicated across NSE + RSS)")

            # Dual Visual: Composite Gauge + Catalyst Category Sentiment Bar
            col_g, col_cat = st.columns([0.42, 0.58])
            with col_g:
                fig_gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number+delta",
                        value=comp,
                        title={
                            "text": "WEIGHTED SENTIMENT INDEX (-100 to +100)",
                            "font": {"color": "#00F0FF", "family": "JetBrains Mono", "size": 11},
                        },
                        delta={"reference": 0, "increasing": {"color": "#00FF66"}, "decreasing": {"color": "#FF3366"}},
                        gauge={
                            "axis": {"range": [-100, 100]},
                            "bar": {"color": "#00FF66" if comp >= 0 else "#FF3366"},
                            "bgcolor": "#050508",
                        },
                    )
                )
                fig_gauge.update_layout(
                    template="plotly_dark", plot_bgcolor="#020204", paper_bgcolor="#020204",
                    height=270, margin=dict(l=20, r=20, t=35, b=15),
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

            with col_cat:
                cat_grp = df_nlp.groupby(["Catalyst", "Sentiment"]).size().unstack(fill_value=0)
                fig_cat = go.Figure()
                for s_name, s_col in [("BULLISH 🟢", "#00FF66"), ("NEUTRAL ⚪", "#64748B"), ("BEARISH 🔴", "#FF3366")]:
                    if s_name in cat_grp.columns:
                        fig_cat.add_trace(go.Bar(name=s_name, x=cat_grp.index, y=cat_grp[s_name], marker_color=s_col))
                fig_cat.update_layout(
                    template="plotly_dark", plot_bgcolor="#020204", paper_bgcolor="#020204",
                    barmode="stack", height=270, title="Catalyst Breakdown by Sentiment",
                    margin=dict(l=10, r=10, t=35, b=15), legend=dict(orientation="h", y=1.12),
                )
                st.plotly_chart(fig_cat, use_container_width=True)

            # KPI Strip
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("ITEMS PARSED", len(df_nlp))
            m2.metric("NSE FILINGS", int((df_nlp["Source"] == "NSE Corporate Filings").sum()))
            m3.metric("BULL TOKENS", meta["tot_bull"])
            m4.metric("BEAR TOKENS", meta["tot_bear"])
            m5.metric("EST. 1D SHOCK", f"{imp_pct:+.2f}%", f"1D σ = {d_sig:.2f}%")

            # Instant Zero-Latency Filters
            nf1, nf2, nf3, nf4 = st.columns([0.26, 0.24, 0.28, 0.22])
            with nf1:
                src_f = st.selectbox("> SOURCE", ["ALL"] + sorted(df_nlp["Source"].unique().tolist()), key="nlp_src_f")
            with nf2:
                sent_f = st.selectbox("> SENTIMENT", ["ALL", "BULLISH 🟢", "BEARISH 🔴", "NEUTRAL ⚪"], key="nlp_sent_f")
            with nf3:
                cat_f = st.selectbox("> CATALYST", ["ALL"] + sorted(df_nlp["Catalyst"].unique().tolist()), key="nlp_cat_f")
            with nf4:
                st.markdown("<br>", unsafe_allow_html=True)
                st.download_button(
                    "📥 EXPORT NLP (.CSV)",
                    df_nlp.to_csv(index=False).encode("utf-8"),
                    f"NLP_Catalysts_{selected_stock}.csv",
                    "text/csv",
                    key="nlp_dl_csv",
                )

            df_show = df_nlp.copy()
            if src_f != "ALL":
                df_show = df_show[df_show["Source"] == src_f]
            if sent_f != "ALL":
                df_show = df_show[df_show["Sentiment"] == sent_f]
            if cat_f != "ALL":
                df_show = df_show[df_show["Catalyst"] == cat_f]

            st.dataframe(
                df_show[["Time", "Source", "Catalyst", "Headline", "Sentiment", "Polarity", "Matched_Tokens", "Link"]],
                column_config={
                    "Link": st.column_config.LinkColumn("Filing / Article", display_text="Open ↗"),
                    "Polarity": st.column_config.NumberColumn("Polarity", format="%.2f"),
                },
                use_container_width=True,
                hide_index=True,
            )

            with st.expander("📖 HOW TO READ THIS NLP & EVENT-IMPACT ENGINE (METHODOLOGY EXPLAINED)", expanded=False):
                st.markdown(
                    """
- **Why Source Weighting (`NSE Filings = 1.5×` vs. `News Wire = 1.0×`)?**
  Official exchange disclosures (earnings, buybacks, dividends, orders, SEBI notices) are verified primary catalysts and receive 50% higher weight in the Composite Sentiment Index than secondary media headlines.
- **Composite Sentiment Index (`-100` to `+100`):**
  The source-weighted average polarity across all deduplicated items. Scores above **`+15`** indicate a strong bullish catalyst cluster; scores below **`-15`** warn of elevated headline/event risk.
- **Negation-Aware Keyword Attribution (`Matched_Tokens`):**
  Every headline lists the exact `+bullish` and `-bearish` terms detected—and flips polarity automatically when preceded by negators (`no`, `not`, `without`, `denies`, `avoids`) so phrases like *"no loss"* aren't misread as bearish.
- **Volatility-Scaled 1D Impact (`EST. 1D SHOCK`):**
  A `+40` sentiment score moves a high-beta stock (`1D σ = 3.0%`) far more than a low-beta utility (`1D σ = 0.8%`). We scale expected 1-day news impulse by the stock's own 6-month daily standard deviation (`(Score / 100) × 1D σ × 0.65`) to translate sentiment into a realistic percentage and rupee move.
                    """
                )

# ------------------------------------------------------------------------------
# [8] FUNDAMENTALS & LIVE NSE QUOTE MATRIX TAB — INSTITUTIONAL ALL-STOCK ENGINE
#     (DIRECT LIVE NSE INDIA JSON + SCREENER.IN + YAHOO FINANCE + STATEMENT MATH)
# ------------------------------------------------------------------------------
import re

try:
    from bs4 import BeautifulSoup as _BS4
except Exception:
    _BS4 = None


def _clean_fin_df(df_obj):
    if df_obj is None or df_obj.empty:
        return pd.DataFrame()
    df_c = df_obj.copy()
    if isinstance(df_c.columns, pd.MultiIndex):
        df_c.columns = [str(col[0]) for col in df_c.columns]
    df_c.columns = [str(c).split(" ")[0] for c in df_c.columns]
    return df_c


def _to_float_safe(val):
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return None if (isinstance(val, float) and (np.isnan(val) or np.isinf(val))) else float(val)
    s = str(val).strip().replace(",", "").replace("₹", "").replace("%", "").replace("Cr.", "").replace("Cr", "").strip()
    if not s or s in ("-", "--", "N/A", "NA", "None", "nan"):
        return None
    try:
        v = float(s)
        return None if (np.isnan(v) or np.isinf(v)) else v
    except Exception:
        return None


def _parse_screener_table(soup, section_id: str) -> pd.DataFrame:
    """Parse a Screener.in financial section table (#quarters, #profit-loss, #balance-sheet, #cash-flow, #shareholding)."""
    sec = soup.find("section", id=section_id)
    if not sec:
        return pd.DataFrame()
    tbl = sec.find("table", class_="data-table") or sec.find("table")
    if not tbl:
        return pd.DataFrame()

    headers = [th.get_text(" ", strip=True) for th in tbl.select("thead th")]
    if len(headers) < 2:
        return pd.DataFrame()
    col_names = headers[1:]

    rows_data = {}
    for tr in tbl.select("tbody tr"):
        tds = tr.find_all("td")
        if len(tds) < 2:
            continue
        raw_lbl = tds[0].get_text(" ", strip=True)
        lbl = re.sub(r"\s*\+\s*$", "", raw_lbl).strip()
        if not lbl:
            continue
        vals = [_to_float_safe(td.get_text(" ", strip=True)) for td in tds[1 : 1 + len(col_names)]]
        while len(vals) < len(col_names):
            vals.append(None)
        rows_data[lbl] = vals

    if not rows_data:
        return pd.DataFrame()

    df_out = pd.DataFrame.from_dict(rows_data, orient="index", columns=col_names)
    df_out = df_out.loc[:, ~df_out.columns.duplicated()]
    return df_out.iloc[:, ::-1]


def _fetch_screener_in(symbol: str) -> dict:
    """
    Fetch audited Indian company fundamentals, shareholding & all 4 statements from Screener.in.
    Tries /consolidated/ first and automatically falls back to /standalone/ if P&L is empty.
    """
    out = {
        "ok": False,
        "ratios": {},
        "company_name": None,
        "about": None,
        "website": None,
        "sector": None,
        "industry": None,
        "pros": [],
        "cons": [],
        "shareholding": {},
        "inc_df": pd.DataFrame(),
        "q_inc_df": pd.DataFrame(),
        "bs_df": pd.DataFrame(),
        "cf_df": pd.DataFrame(),
    }
    if _BS4 is None or not symbol:
        return out

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    soup = None
    for path in (f"https://www.screener.in/company/{symbol}/consolidated/", f"https://www.screener.in/company/{symbol}/"):
        try:
            resp = requests.get(path, headers=headers, timeout=8)
            if resp.status_code != 200 or "Page Not Found" in resp.text[:2000]:
                continue
            cand = _BS4(resp.text, "html.parser")
            pl_test = _parse_screener_table(cand, "profit-loss")
            if not pl_test.empty:
                soup = cand
                break
            if soup is None:
                soup = cand
        except Exception:
            continue

    if soup is None:
        return out

    out["ok"] = True
    h1 = soup.find("h1")
    if h1:
        out["company_name"] = h1.get_text(" ", strip=True)

    about_div = soup.select_one(".company-profile .about p") or soup.select_one("#top .about p")
    if about_div:
        out["about"] = about_div.get_text(" ", strip=True)

    for a_tag in soup.select(".company-links a[href]"):
        href = a_tag.get("href", "")
        if href.startswith("http") and "bseindia.com" not in href and "nseindia.com" not in href:
            out["website"] = href
            break

    peer_links = [a.get_text(" ", strip=True) for a in soup.select("#peers p.sub a") if a.get_text(strip=True)]
    if len(peer_links) >= 2:
        out["sector"] = peer_links[0]
        out["industry"] = peer_links[-1]
    elif len(peer_links) == 1:
        out["sector"] = peer_links[0]

    for li in soup.select("#top-ratios li"):
        name_el = li.select_one(".name")
        if not name_el:
            continue
        k = name_el.get_text(" ", strip=True).lower()
        nums = [_to_float_safe(n.get_text(" ", strip=True)) for n in li.select(".number")]
        nums = [x for x in nums if x is not None]
        if not nums:
            continue
        if "high / low" in k and len(nums) >= 2:
            out["ratios"]["week_high"] = nums[0]
            out["ratios"]["week_low"] = nums[1]
        elif "market cap" in k:
            out["ratios"]["market_cap_cr"] = nums[0]
        elif "current price" in k:
            out["ratios"]["ltp"] = nums[0]
        elif "stock p/e" in k:
            out["ratios"]["pe"] = nums[0]
        elif "book value" in k:
            out["ratios"]["book_value"] = nums[0]
        elif "dividend yield" in k:
            out["ratios"]["div_yield_pct"] = nums[0]
        elif "roce" in k:
            out["ratios"]["roce_pct"] = nums[0]
        elif "roe" in k:
            out["ratios"]["roe_pct"] = nums[0]
        elif "face value" in k:
            out["ratios"]["face_value"] = nums[0]

    out["pros"] = [li.get_text(" ", strip=True) for li in soup.select("#analysis .pros li") if li.get_text(strip=True)]
    out["cons"] = [li.get_text(" ", strip=True) for li in soup.select("#analysis .cons li") if li.get_text(strip=True)]

    out["inc_df"] = _parse_screener_table(soup, "profit-loss")
    out["q_inc_df"] = _parse_screener_table(soup, "quarters")
    out["bs_df"] = _parse_screener_table(soup, "balance-sheet")
    out["cf_df"] = _parse_screener_table(soup, "cash-flow")

    sh_df = _parse_screener_table(soup, "shareholding")
    if not sh_df.empty:
        latest_col = sh_df.columns[0]
        for idx_lbl in sh_df.index:
            low_lbl = idx_lbl.lower()
            v = _to_float_safe(sh_df.loc[idx_lbl, latest_col])
            if v is None:
                continue
            if "promoter" in low_lbl:
                out["shareholding"]["promoters"] = v
            elif "fii" in low_lbl:
                out["shareholding"]["fii"] = v
            elif "dii" in low_lbl:
                out["shareholding"]["dii"] = v
            elif "gov" in low_lbl:
                out["shareholding"]["gov"] = v
            elif "public" in low_lbl:
                out["shareholding"]["public"] = v

    return out


def _pick_row(df_obj: pd.DataFrame, candidates: list[str]):
    if df_obj is None or df_obj.empty:
        return None
    for name in candidates:
        if name in df_obj.index:
            return df_obj.loc[name]
    lower_map = {str(idx).strip().lower(): idx for idx in df_obj.index}
    for name in candidates:
        if name.lower() in lower_map:
            return df_obj.loc[lower_map[name.lower()]]
    for name in candidates:
        nl = name.lower()
        for k_low, orig_idx in lower_map.items():
            if nl in k_low:
                return df_obj.loc[orig_idx]
    return None


def _latest_two_vals(row_ser):
    if row_ser is None:
        return None, None
    vals = []
    for col_name, v in row_ser.items():
        if str(col_name).strip().upper() == "TTM":
            continue
        fv = _to_float_safe(v)
        if fv is not None:
            vals.append(fv)
    if not vals:
        for v in row_ser.values:
            fv = _to_float_safe(v)
            if fv is not None:
                vals.append(fv)
    return (vals[0] if len(vals) >= 1 else None), (vals[1] if len(vals) >= 2 else None)


@st.cache_data(ttl=600, show_spinner=False)
def _fetch_az_fundamentals_cached(ticker: str):
    """
    Direct Live NSE India + Screener.in + Yahoo Finance + Statement Math 4-Layer Engine (10m cache).
    Pulls FULL live NSE JSON directly via nse_client._get_json (no edits needed to nse_feed.py):
      - Quote + Circuits + ISIN + Listing Date + Series + Face Value + ASM/GSM Surveillance
      - Trade Info + Free-Float MCap + Impact Cost + Daily/Annual Volatility + Delivery Qty
      - Top Corp Info + Official Shareholding + Corporate Actions (Dividends/Splits) + Board Meetings
    """
    t0 = time.perf_counter()
    is_indian = ticker.endswith(".NS") or ticker.endswith(".BO")
    pure_sym = ticker.replace(".NS", "").replace(".BO", "").strip().upper()
    nse_ref = f"https://www.nseindia.com/get-quotes/equity?symbol={pure_sym}"

    def _safe_call(fn, default):
        try:
            res = fn()
            return res if res is not None else default
        except Exception:
            return default

    def _get_nse_raw_quote():
        if not ticker.endswith(".NS"):
            return None
        return nse_client._get_json("/api/quote-equity", params={"symbol": pure_sym}, referer=nse_ref)

    def _get_nse_raw_trade():
        if not ticker.endswith(".NS"):
            return None
        return nse_client._get_json(
            "/api/quote-equity", params={"symbol": pure_sym, "section": "trade_info"}, referer=nse_ref
        )

    def _get_nse_corp():
        if not ticker.endswith(".NS"):
            return None
        return nse_client._get_json(
            "/api/top-corp-info", params={"symbol": pure_sym, "market": "equities"}, referer=nse_ref
        )

    def _get_screener():
        return _fetch_screener_in(pure_sym) if is_indian else {"ok": False}

    def _get_yahoo_bundle():
        tk = yf.Ticker(ticker)
        y_info = {}
        try:
            d = tk.info
            if isinstance(d, dict):
                y_info = dict(d)
        except Exception:
            pass
        try:
            fi = tk.fast_info
            if fi is not None:
                for src_k, dst_k in [
                    ("lastPrice", "currentPrice"),
                    ("marketCap", "marketCap"),
                    ("yearHigh", "fiftyTwoWeekHigh"),
                    ("yearLow", "fiftyTwoWeekLow"),
                    ("shares", "sharesOutstanding"),
                ]:
                    val = fi.get(src_k) if hasattr(fi, "get") else getattr(fi, src_k, None)
                    if val is not None and not y_info.get(dst_k):
                        y_info[dst_k] = val
        except Exception:
            pass

        def _s_df(attr):
            try:
                return _clean_fin_df(getattr(tk, attr))
            except Exception:
                return pd.DataFrame()

        return y_info, _s_df("financials"), _s_df("quarterly_financials"), _s_df("balance_sheet"), _s_df("cashflow")

    def _get_hist_1y():
        try:
            df_h = fetch_historical_data(ticker, period="1y")
            return df_h if df_h is not None else pd.DataFrame()
        except Exception:
            return pd.DataFrame()

    def _get_bench_1y():
        try:
            b_tk = "^NSEI" if is_indian else "^GSPC"
            df_b = fetch_historical_data(b_tk, period="1y")
            return df_b if df_b is not None else pd.DataFrame()
        except Exception:
            return pd.DataFrame()

    with ThreadPoolExecutor(max_workers=7) as ex:
        f_q = ex.submit(_safe_call, _get_nse_raw_quote, None)
        f_d = ex.submit(_safe_call, _get_nse_raw_trade, None)
        f_corp = ex.submit(_safe_call, _get_nse_corp, None)
        f_scr = ex.submit(_safe_call, _get_screener, {"ok": False})
        f_yf = ex.submit(_safe_call, _get_yahoo_bundle, ({}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()))
        f_h = ex.submit(_safe_call, _get_hist_1y, pd.DataFrame())
        f_b = ex.submit(_safe_call, _get_bench_1y, pd.DataFrame())

        raw_q = _safe_future(f_q, None, 10)
        raw_t = _safe_future(f_d, None, 10)
        nse_corp = _safe_future(f_corp, None, 10)
        scr = _safe_future(f_scr, {"ok": False}, 14)
        y_info, y_inc, y_qinc, y_bs, y_cf = _safe_future(f_yf, ({}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()), 15)
        hist_1y = _safe_future(f_h, pd.DataFrame(), 14)
        bench_1y = _safe_future(f_b, pd.DataFrame(), 14)

    # Parse FULL live NSE quote & microstructure directly from raw JSON
    nse_q = None
    nse_live_extra = {}
    if isinstance(raw_q, dict) and "priceInfo" in raw_q:
        pinfo = raw_q.get("priceInfo", {}) or {}
        meta = raw_q.get("metadata", {}) or {}
        sinfo = raw_q.get("securityInfo", {}) or {}
        iinfo = raw_q.get("info", {}) or {}
        ind_info = raw_q.get("industryInfo", {}) or {}
        hl_week = pinfo.get("weekHighLow", {}) or {}
        surv_obj = sinfo.get("surveillance", {}) or {}
        nse_q = {
            "company_name": iinfo.get("companyName", pure_sym),
            "ltp": _to_float_safe(pinfo.get("lastPrice")),
            "open": _to_float_safe(pinfo.get("open")),
            "prev_close": _to_float_safe(pinfo.get("previousClose")),
            "pct_change": _to_float_safe(pinfo.get("pChange")),
            "vwap": _to_float_safe(pinfo.get("vwap")),
            "week_high": _to_float_safe(hl_week.get("max")),
            "week_low": _to_float_safe(hl_week.get("min")),
            "pe": _to_float_safe(meta.get("pdSymbolPe")),
            "sector_pe": _to_float_safe(meta.get("pdSectorPe")),
            "sector": ind_info.get("sector") or meta.get("industry"),
            "industry": ind_info.get("basicIndustry") or ind_info.get("industry"),
        }
        nse_live_extra.update(
            {
                "isin": meta.get("isin") or iinfo.get("isin") or "N/A",
                "series": meta.get("series") or "EQ",
                "listing_date": meta.get("listingDate") or "N/A",
                "benchmark_index": meta.get("pdSectorInd") or "N/A",
                "face_value": _to_float_safe(sinfo.get("faceValue")),
                "issued_shares": _to_float_safe(sinfo.get("issuedSize")),
                "lower_cp": _to_float_safe(pinfo.get("lowerCP")),
                "upper_cp": _to_float_safe(pinfo.get("upperCP")),
                "is_fno": bool(iinfo.get("isFNOSec")),
                "surveillance": (surv_obj.get("surv") or "NORMAL").strip() if isinstance(surv_obj, dict) else "NORMAL",
                "last_update": meta.get("lastUpdateTime") or "",
            }
        )

    nse_depth = None
    if isinstance(raw_t, dict) and "marketDeptOrderBook" in raw_t:
        book = raw_t.get("marketDeptOrderBook", {}) or {}
        t_info = book.get("tradeInfo", {}) or {}
        dp = raw_t.get("securityWiseDP", {}) or {}
        nse_depth = {
            "market_cap_cr": _to_float_safe(t_info.get("totalMarketCap")),
            "delivery_pct": _to_float_safe(dp.get("deliveryToTradedQuantity")),
            "total_traded_volume": _to_float_safe(t_info.get("totalTradedVolume")),
            "total_traded_value_cr": _to_float_safe(t_info.get("totalTradedValue")),
        }
        nse_live_extra.update(
            {
                "ffmc_cr": _to_float_safe(t_info.get("ffmc")),
                "impact_cost": _to_float_safe(t_info.get("impactCost")),
                "daily_vol": _to_float_safe(t_info.get("cmDailyVolatility")),
                "annual_vol": _to_float_safe(t_info.get("cmAnnualVolatility")),
                "qty_traded": _to_float_safe(dp.get("quantityTraded")),
                "deliv_qty": _to_float_safe(dp.get("deliveryQuantity")),
            }
        )

    # Parse NSE Corporate Actions (Dividends/Splits/Bonus) & Board Meetings
    corp_actions_df = pd.DataFrame()
    board_meetings_df = pd.DataFrame()
    if isinstance(nse_corp, dict):
        ca_rows = nse_corp.get("corporate_actions", {}).get("data", [])
        if isinstance(ca_rows, list) and ca_rows:
            corp_actions_df = pd.DataFrame(
                [{"Ex-Date": r.get("exdate", ""), "Purpose / Action": r.get("purpose", "")} for r in ca_rows]
            )
        bm_rows = nse_corp.get("borad_meeting", {}).get("data", []) or nse_corp.get("board_meeting", {}).get("data", [])
        if isinstance(bm_rows, list) and bm_rows:
            board_meetings_df = pd.DataFrame(
                [{"Meeting Date": r.get("meetingdate", ""), "Purpose": r.get("purpose", "")} for r in bm_rows]
            )

    sources_used = []
    if nse_q or nse_depth:
        sources_used.append("NSE INDIA LIVE")
    if scr.get("ok"):
        sources_used.append("SCREENER.IN")
    if y_info and len(y_info) > 3:
        sources_used.append("YAHOO FINANCE")
    if not hist_1y.empty:
        sources_used.append("1Y OHLCV")

    def _pick_stmt(y_df, s_df):
        if is_indian and s_df is not None and not s_df.empty:
            if y_df is None or y_df.empty or s_df.shape[1] >= y_df.shape[1]:
                return s_df, 1e7
        if y_df is not None and not y_df.empty:
            return y_df, 1.0
        if s_df is not None and not s_df.empty:
            return s_df, 1e7
        return pd.DataFrame(), 1.0

    inc_df, inc_mult = _pick_stmt(y_inc, scr.get("inc_df"))
    q_inc_df, q_inc_mult = _pick_stmt(y_qinc, scr.get("q_inc_df"))
    bs_df, bs_mult = _pick_stmt(y_bs, scr.get("bs_df"))
    cf_df, cf_mult = _pick_stmt(y_cf, scr.get("cf_df"))

    info = dict(y_info or {})
    s_rat = scr.get("ratios", {}) if scr.get("ok") else {}

    def _fill(key, val):
        if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
            return
        if info.get(key) in (None, "", "N/A", "NONE"):
            info[key] = val

    if nse_q:
        _fill("longName", nse_q.get("company_name"))
        _fill("sector", nse_q.get("sector"))
        _fill("industry", nse_q.get("industry"))
        _fill("currentPrice", nse_q.get("ltp"))
        _fill("fiftyTwoWeekHigh", nse_q.get("week_high"))
        _fill("fiftyTwoWeekLow", nse_q.get("week_low"))
        _fill("trailingPE", nse_q.get("pe"))

    if nse_depth and nse_depth.get("market_cap_cr"):
        _fill("marketCap", nse_depth["market_cap_cr"] * 1e7)

    if scr.get("ok"):
        _fill("longName", scr.get("company_name"))
        _fill("longBusinessSummary", scr.get("about"))
        _fill("website", scr.get("website"))
        _fill("sector", scr.get("sector"))
        _fill("industry", scr.get("industry"))
        if s_rat.get("market_cap_cr"):
            _fill("marketCap", s_rat["market_cap_cr"] * 1e7)
        _fill("currentPrice", s_rat.get("ltp"))
        _fill("fiftyTwoWeekHigh", s_rat.get("week_high"))
        _fill("fiftyTwoWeekLow", s_rat.get("week_low"))
        _fill("trailingPE", s_rat.get("pe"))
        _fill("bookValue", s_rat.get("book_value"))
        if s_rat.get("div_yield_pct") is not None:
            _fill("dividendYield", s_rat["div_yield_pct"] / 100.0)
        if s_rat.get("roe_pct") is not None:
            _fill("returnOnEquity", s_rat["roe_pct"] / 100.0)
        if s_rat.get("roce_pct") is not None:
            info["rocePct"] = s_rat["roce_pct"]

    if not hist_1y.empty:
        c_ser = extract_series(hist_1y, "Close").dropna()
        h_ser = extract_series(hist_1y, "High").dropna()
        l_ser = extract_series(hist_1y, "Low").dropna()
        if not c_ser.empty:
            _fill("currentPrice", float(c_ser.iloc[-1]))
        if not h_ser.empty:
            _fill("fiftyTwoWeekHigh", float(h_ser.max()))
        if not l_ser.empty:
            _fill("fiftyTwoWeekLow", float(l_ser.min()))
        if info.get("beta") is None and not bench_1y.empty and len(c_ser) >= 40:
            b_ser = extract_series(bench_1y, "Close").dropna()
            al = pd.concat([c_ser.pct_change(), b_ser.pct_change()], axis=1, join="inner").dropna()
            if len(al) >= 30:
                var_b = float(al.iloc[:, 1].var())
                if var_b > 1e-12:
                    info["beta"] = round(float(al.iloc[:, 0].cov(al.iloc[:, 1])) / var_b, 2)

    sh_data = dict(scr.get("shareholding", {})) if scr.get("ok") else {}
    if not sh_data and isinstance(nse_corp, dict):
        sh_list = nse_corp.get("shareholdings_patterns", {}).get("data", {})
        if isinstance(sh_list, dict) and sh_list:
            latest_dt = sorted(sh_list.keys())[-1]
            for entry in sh_list.get(latest_dt, []):
                if isinstance(entry, dict):
                    for k_sh, v_sh in entry.items():
                        fv = _to_float_safe(v_sh)
                        if fv is None:
                            continue
                        kl = k_sh.lower()
                        if "promoter" in kl:
                            sh_data["promoters"] = fv
                        elif "public" in kl:
                            sh_data["public"] = fv
    if not sh_data:
        ins_y = _to_float_safe(info.get("heldPercentInsiders"))
        inst_y = _to_float_safe(info.get("heldPercentInstitutions"))
        if ins_y is not None or inst_y is not None:
            i_v = max(0.0, (ins_y or 0.0) * 100.0)
            f_v = max(0.0, (inst_y or 0.0) * 100.0)
            sh_data = {"promoters": round(i_v, 2), "fii": round(f_v, 2), "public": round(max(0.0, 100.0 - i_v - f_v), 2)}

    # LAYER 4: DETERMINISTIC STATEMENT-DERIVED ACCOUNTING MATH
    derived_used = False
    rev_cur, rev_prev = _latest_two_vals(_pick_row(inc_df, ["Total Revenue", "Operating Revenue", "Sales", "Revenue"]))
    op_cur, _ = _latest_two_vals(_pick_row(inc_df, ["Operating Income", "Operating Profit", "EBIT", "Financing Profit"]))
    ebitda_cur, _ = _latest_two_vals(_pick_row(inc_df, ["EBITDA", "Normalized EBITDA", "Operating Profit"]))
    ni_cur, ni_prev = _latest_two_vals(_pick_row(inc_df, ["Net Income", "Net Income Common Stockholders", "Net Profit"]))
    gp_cur, _ = _latest_two_vals(_pick_row(inc_df, ["Gross Profit"]))
    eps_cur, _ = _latest_two_vals(_pick_row(inc_df, ["Basic EPS", "Diluted EPS", "EPS in Rs"]))

    eq_cap, _ = _latest_two_vals(_pick_row(bs_df, ["Equity Capital", "Common Stock"]))
    reserves, _ = _latest_two_vals(_pick_row(bs_df, ["Reserves"]))
    eq_tot, _ = _latest_two_vals(_pick_row(bs_df, ["Stockholders Equity", "Total Stockholder Equity", "Common Stock Equity"]))
    if eq_tot is None and (eq_cap is not None or reserves is not None):
        eq_tot = (eq_cap or 0.0) + (reserves or 0.0)

    debt_cur, _ = _latest_two_vals(_pick_row(bs_df, ["Total Debt", "Borrowings", "Long Term Debt"]))
    cash_cur, _ = _latest_two_vals(_pick_row(bs_df, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments", "Cash"]))
    assets_cur, _ = _latest_two_vals(_pick_row(bs_df, ["Total Assets"]))
    cur_assets, _ = _latest_two_vals(_pick_row(bs_df, ["Current Assets"]))
    cur_liab, _ = _latest_two_vals(_pick_row(bs_df, ["Current Liabilities"]))

    ocf_cur, _ = _latest_two_vals(_pick_row(cf_df, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities", "Cash from Operating Activity"]))
    capex_cur, _ = _latest_two_vals(_pick_row(cf_df, ["Capital Expenditure"]))
    fcf_cur, _ = _latest_two_vals(_pick_row(cf_df, ["Free Cash Flow"]))

    rev_raw = rev_cur * inc_mult if rev_cur is not None else None
    op_raw = op_cur * inc_mult if op_cur is not None else None
    ebitda_raw = ebitda_cur * inc_mult if ebitda_cur is not None else None
    ni_raw = ni_cur * inc_mult if ni_cur is not None else None
    eq_raw = eq_tot * bs_mult if eq_tot is not None else None
    debt_raw = debt_cur * bs_mult if debt_cur is not None else None
    cash_raw = cash_cur * bs_mult if cash_cur is not None else None
    assets_raw = assets_cur * bs_mult if assets_cur is not None else None
    ocf_raw = ocf_cur * cf_mult if ocf_cur is not None else None
    fcf_raw = (fcf_cur * cf_mult) if fcf_cur is not None else (
        ((ocf_cur - abs(capex_cur)) * cf_mult) if (ocf_cur is not None and capex_cur is not None) else None
    )

    ltp_now = _to_float_safe(info.get("currentPrice"))
    mcap_now = _to_float_safe(info.get("marketCap"))
    bv_now = _to_float_safe(info.get("bookValue"))

    def _fill_d(key, val):
        nonlocal derived_used
        if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
            return
        if info.get(key) in (None, "", "N/A"):
            info[key] = val
            derived_used = True

    if debt_raw is not None:
        _fill_d("totalDebt", debt_raw)
    if cash_raw is not None:
        _fill_d("totalCash", cash_raw)
    if fcf_raw is not None:
        _fill_d("freeCashflow", fcf_raw)
    elif ocf_raw is not None:
        _fill_d("operatingCashflow", ocf_raw)
    if eps_cur is not None:
        _fill_d("trailingEps", eps_cur)
    if ltp_now and bv_now and bv_now > 0:
        _fill_d("priceToBook", ltp_now / bv_now)
    elif mcap_now and eq_raw and eq_raw > 0:
        _fill_d("priceToBook", mcap_now / eq_raw)
    if mcap_now and rev_raw and rev_raw > 0:
        _fill_d("priceToSalesTrailing12Months", mcap_now / rev_raw)
    if mcap_now and debt_raw is not None:
        _fill_d("enterpriseValue", mcap_now + debt_raw - (cash_raw or 0.0))
    ev_now = _to_float_safe(info.get("enterpriseValue"))
    if ev_now and ebitda_raw and ebitda_raw > 0:
        _fill_d("enterpriseToEbitda", ev_now / ebitda_raw)
    if rev_raw and rev_raw > 0:
        if gp_cur is not None:
            _fill_d("grossMargins", (gp_cur * inc_mult) / rev_raw)
        if op_raw is not None:
            _fill_d("operatingMargins", op_raw / rev_raw)
            _fill_d("ebitdaMargins", op_raw / rev_raw)
        if ni_raw is not None:
            _fill_d("profitMargins", ni_raw / rev_raw)
    if ni_raw is not None and eq_raw and eq_raw > 0:
        _fill_d("returnOnEquity", ni_raw / eq_raw)
    if ni_raw is not None and assets_raw and assets_raw > 0:
        _fill_d("returnOnAssets", ni_raw / assets_raw)
    if debt_raw is not None and eq_raw and eq_raw > 0:
        _fill_d("debtToEquity", (debt_raw / eq_raw) * 100.0)
    if cur_assets is not None and cur_liab is not None and cur_liab > 0:
        _fill_d("currentRatio", cur_assets / cur_liab)
    if rev_cur is not None and rev_prev is not None and abs(rev_prev) > 1e-6:
        _fill_d("revenueGrowth", (rev_cur - rev_prev) / abs(rev_prev))
    if ni_cur is not None and ni_prev is not None and abs(ni_prev) > 1e-6:
        _fill_d("earningsGrowth", (ni_cur - ni_prev) / abs(ni_prev))
    pe_now = _to_float_safe(info.get("trailingPE"))
    eg_now = _to_float_safe(info.get("earningsGrowth"))
    if pe_now and pe_now > 0 and eg_now and eg_now > 0.01:
        _fill_d("pegRatio", pe_now / (eg_now * 100.0))

    if derived_used:
        sources_used.append("AUDITED MATH")

    return {
        "nse_q": nse_q,
        "nse_depth": nse_depth,
        "nse_extra": nse_live_extra,
        "corp_actions": corp_actions_df,
        "board_meetings": board_meetings_df,
        "info": info,
        "inc_df": inc_df,
        "inc_mult": inc_mult,
        "q_inc_df": q_inc_df,
        "q_inc_mult": q_inc_mult,
        "bs_df": bs_df,
        "bs_mult": bs_mult,
        "cf_df": cf_df,
        "cf_mult": cf_mult,
        "shareholding": sh_data,
        "pros": scr.get("pros", []) if scr.get("ok") else [],
        "cons": scr.get("cons", []) if scr.get("ok") else [],
        "sources": sources_used,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


with tab_f8:
    st.markdown("### 📈 A–Z COMPANY DOSSIER, LIVE NSE INDIA EXCHANGE DATA & FUNDAMENTALS")

    t_f8_0 = time.perf_counter()
    f8_b1, f8_b2 = st.columns([0.68, 0.32])
    with f8_b1:
        auto_f8 = st.toggle("⚡ ZERO-LATENCY AUTO-LOAD (DIRECT NSE LIVE + 4-SOURCE CASCADE)", value=True, key="f8_auto_v4")
    with f8_b2:
        force_f8 = st.button("↻ FORCE LIVE REFRESH", type="primary", key="f8_force_v4")

    if force_f8:
        _fetch_az_fundamentals_cached.clear()

    if auto_f8 or force_f8 or st.session_state.get("f8_v4_tk") == selected_stock:
        bundle = _fetch_az_fundamentals_cached(selected_stock)
        ui_ms_f8 = (time.perf_counter() - t_f8_0) * 1000.0
        st.session_state["f8_v4_tk"] = selected_stock

        nse_q = bundle["nse_q"]
        nse_depth = bundle["nse_depth"]
        nse_ex = bundle["nse_extra"]
        corp_actions_df = bundle["corp_actions"]
        board_meetings_df = bundle["board_meetings"]
        info = bundle["info"]
        inc_df, inc_mult = bundle["inc_df"], bundle["inc_mult"]
        q_inc_df, q_inc_mult = bundle["q_inc_df"], bundle["q_inc_mult"]
        bs_df, bs_mult = bundle["bs_df"], bundle["bs_mult"]
        cf_df, cf_mult = bundle["cf_df"], bundle["cf_mult"]
        sh_data = bundle["shareholding"]
        pros_list = bundle["pros"]
        cons_list = bundle["cons"]
        sources_used = bundle["sources"]

        def _fmt(v, suffix="", mult=1.0, dec=2):
            fv = _to_float_safe(v)
            return f"{fv * mult:,.{dec}f}{suffix}" if fv is not None else "N/A"

        def _fmt_big(v):
            fv = _to_float_safe(v)
            if fv is None:
                return "N/A"
            if cur_sym == "₹":
                return f"₹{fv / 1e7:,.2f} Cr"
            if abs(fv) >= 1e9:
                return f"{cur_sym}{fv / 1e9:,.2f} B"
            return f"{cur_sym}{fv / 1e6:,.2f} M"

        ltp_num = _to_float_safe((nse_q["ltp"] if nse_q and nse_q.get("ltp") else None) or info.get("currentPrice", info.get("regularMarketPrice")))
        ltp_str = f"{cur_sym}{ltp_num:,.2f}" if ltp_num is not None else "N/A"
        mkt_cap_str = f"₹{nse_depth['market_cap_cr']:,.2f} Cr" if (nse_depth and nse_depth.get("market_cap_cr")) else _fmt_big(info.get("marketCap"))

        pe_val = _to_float_safe((nse_q.get("pe") if nse_q else None) or info.get("trailingPE", info.get("forwardPE")))
        fwd_pe = _to_float_safe(info.get("forwardPE"))
        sec_pe = _to_float_safe(nse_q.get("sector_pe") if nse_q else None)
        deliv = _to_float_safe(nse_depth.get("delivery_pct") if nse_depth else None)
        vwap_val = _to_float_safe(nse_q.get("vwap") if nse_q else None)
        hi_52 = _to_float_safe(info.get("fiftyTwoWeekHigh"))
        lo_52 = _to_float_safe(info.get("fiftyTwoWeekLow"))
        target_low = _to_float_safe(info.get("targetLowPrice"))
        target_mean = _to_float_safe(info.get("targetMeanPrice"))
        target_high = _to_float_safe(info.get("targetHighPrice"))
        num_analysts = _to_float_safe(info.get("numberOfAnalystOpinions"))
        rec_raw = str(info.get("recommendationKey", "")).strip().upper().replace("_", " ")
        rec_key = rec_raw if rec_raw and rec_raw not in ("NONE", "NAN") else "UNCOVERED"

        # 1. HIGH-CONTRAST FULL COMPANY DOSSIER + LIVE NSE EXCHANGE BADGES
        comp_name = info.get("longName") or info.get("shortName") or selected_stock
        sector_txt = info.get("sector") or "N/A"
        ind_txt = info.get("industry") or "N/A"
        hq_parts = [str(info.get(k)) for k in ("city", "state", "country") if info.get(k)]
        hq_txt = ", ".join(hq_parts) if hq_parts else ("India (NSE Listed)" if selected_stock.endswith(".NS") else "N/A")
        emp_txt = f"{int(info['fullTimeEmployees']):,}" if _to_float_safe(info.get("fullTimeEmployees")) else "N/A"
        web_txt = info.get("website") or "N/A"
        exch_txt = info.get("exchange") or ("NSE" if selected_stock.endswith(".NS") else "GLOBAL")

        ceo_txt = "N/A"
        officers = info.get("companyOfficers")
        if isinstance(officers, list) and officers and isinstance(officers[0], dict) and officers[0].get("name"):
            ceo_txt = f"{officers[0].get('name')} ({officers[0].get('title', 'Executive')})"

        upside_str = ""
        if target_mean is not None and ltp_num is not None and ltp_num > 0:
            upside_str = f" ({((target_mean / ltp_num) - 1.0) * 100.0:+.1f}% vs Spot)"

        target_disp = f"{cur_sym}{target_mean:,.2f}{upside_str}" if target_mean is not None else "N/A"
        analysts_disp = f" ({int(num_analysts)} Analysts)" if num_analysts is not None else ""
        src_badge = " • ".join(sources_used) if sources_used else "LIVE FEED"
        surv_txt = nse_ex.get("surveillance", "NORMAL") if nse_ex else "N/A"
        surv_col = "#00FF88" if surv_txt in ("NORMAL", "N/A", "NONE", "-") else "#FF5C8A"
        fno_txt = ("F&O ELIGIBLE" if nse_ex.get("is_fno") else "CASH SEGMENT") if nse_ex else "EQUITY"
        isin_line = (
            f"ISIN: {nse_ex.get('isin', 'N/A')} &nbsp;|&nbsp; SERIES: {nse_ex.get('series', 'EQ')} &nbsp;|&nbsp; "
            f"LISTED: {nse_ex.get('listing_date', 'N/A')} &nbsp;|&nbsp; {fno_txt} &nbsp;|&nbsp; "
            f"SURVEILLANCE: <span style='color:{surv_col} !important;'>{surv_txt}</span>"
            if nse_ex else ""
        )

        dossier_html = (
            '<div style="background:#0C1120; border:2px solid #38BDF8; border-radius:6px; padding:18px 22px; margin-bottom:14px;">'
            '<div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:12px; align-items:center;">'
            '<div>'
            f'<span style="font-size:1.45rem; font-weight:800; color:#FFFFFF !important;">{comp_name}</span>'
            f'<span style="font-size:0.95rem; font-weight:700; color:#38BDF8 !important; margin-left:10px;">[{selected_stock} • {exch_txt}]</span>'
            f'<div style="font-size:0.72rem; font-weight:700; color:#94A3B8 !important; margin-top:4px;">VERIFIED LIVE FEEDS: <span style="color:#00FF88 !important;">{src_badge}</span></div>'
            + (f'<div style="font-size:0.74rem; font-weight:700; color:#CBD5E1 !important; margin-top:3px;">{isin_line}</div>' if isin_line else "")
            + '</div>'
            '<div style="background:#0F291E; border:1px solid #00FF88; border-radius:4px; padding:6px 12px;">'
            f'<span style="font-size:0.85rem; font-weight:800; color:#00FF88 !important;">ANALYST RATING: {rec_key} &nbsp;|&nbsp; TARGET: {target_disp}{analysts_disp}</span>'
            '</div>'
            '</div>'
            '<div style="display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:10px; margin-top:14px; padding-top:12px; border-top:1px solid #24304D;">'
            f'<div><span style="color:#93C5FD !important; font-size:0.78rem; font-weight:700;">SECTOR &amp; INDUSTRY</span><br/><span style="color:#FFFFFF !important; font-size:0.92rem; font-weight:600;">{sector_txt} — {ind_txt}</span></div>'
            f'<div><span style="color:#93C5FD !important; font-size:0.78rem; font-weight:700;">HEADQUARTERS</span><br/><span style="color:#FFFFFF !important; font-size:0.92rem; font-weight:600;">{hq_txt}</span></div>'
            f'<div><span style="color:#93C5FD !important; font-size:0.78rem; font-weight:700;">LEADERSHIP</span><br/><span style="color:#FFFFFF !important; font-size:0.92rem; font-weight:600;">{ceo_txt}</span></div>'
            f'<div><span style="color:#93C5FD !important; font-size:0.78rem; font-weight:700;">EMPLOYEES &amp; WEBSITE</span><br/><span style="color:#FFFFFF !important; font-size:0.92rem; font-weight:600;">{emp_txt} &nbsp;|&nbsp; {web_txt}</span></div>'
            '</div>'
            '</div>'
        )
        st.markdown(dossier_html, unsafe_allow_html=True)

        # LIVE NSE EXCHANGE MICROSTRUCTURE STRIP (CIRCUITS, FFMC, VOLATILITY, IMPACT COST, FACE VALUE)
        if nse_ex:
            lcp = _fmt(nse_ex.get("lower_cp"))
            ucp = _fmt(nse_ex.get("upper_cp"))
            ffmc_s = f"₹{nse_ex['ffmc_cr']:,.2f} Cr" if nse_ex.get("ffmc_cr") else "N/A"
            imp_s = _fmt(nse_ex.get("impact_cost"), "%")
            vol_s = f"{_fmt(nse_ex.get('daily_vol'), '%')} / {_fmt(nse_ex.get('annual_vol'), '%')}"
            fv_s = f"₹{nse_ex['face_value']:,.2f}" if nse_ex.get("face_value") else "N/A"
            iss_s = f"{nse_ex['issued_shares'] / 1e7:,.2f} Cr" if nse_ex.get("issued_shares") else "N/A"
            micro_cards = [
                ("CIRCUIT BAND (L / U)", f"{cur_sym}{lcp} – {cur_sym}{ucp}" if lcp != "N/A" else "N/A", "#FACC15"),
                ("FREE-FLOAT MCAP", ffmc_s, "#00FF88"),
                ("NSE DAILY / ANN VOL", vol_s, "#38BDF8"),
                ("IMPACT COST (LIQ)", imp_s, "#C084FC"),
                ("FACE VALUE / ISSUED", f"{fv_s} | {iss_s}", "#FFFFFF"),
                ("NSE BENCHMARK", str(nse_ex.get("benchmark_index", "N/A")).strip(), "#38BDF8"),
            ]
            mc_html = "".join(
                f'<div style="background:#0F172A; border:1px solid #1E3A5F; border-radius:4px; padding:9px 12px;">'
                f'<div style="font-size:0.70rem; font-weight:700; color:#93C5FD !important;">{ml}</div>'
                f'<div style="font-size:0.95rem; font-weight:800; color:{mc} !important; margin-top:2px;">{mv}</div></div>'
                for ml, mv, mc in micro_cards
            )
            st.markdown(
                f'<div style="background:#070D19; border:1px solid #1E3A5F; border-radius:6px; padding:12px 14px; margin-bottom:14px;">'
                f'<div style="font-size:0.84rem; font-weight:800; color:#00FF88 !important; margin-bottom:8px;">📡 LIVE NSE INDIA EXCHANGE MICROSTRUCTURE ({nse_ex.get("last_update", "LIVE")})</div>'
                f'<div style="display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:8px;">{mc_html}</div></div>',
                unsafe_allow_html=True,
            )

        if info.get("longBusinessSummary"):
            with st.expander("🏢 ABOUT THE COMPANY (PLAIN-ENGLISH BUSINESS OVERVIEW)", expanded=True):
                st.markdown(
                    f'<div style="color:#F8FAFC !important; font-size:0.95rem; line-height:1.7; background:#0B101D; padding:14px 16px; border-radius:4px; border:1px solid #1E293B;">{info["longBusinessSummary"]}</div>',
                    unsafe_allow_html=True,
                )

        # 2. TRANSPARENT 5-PILLAR FUNDAMENTAL HEALTH SCORE + PROS & CONS
        score_pts, max_pts, plain_bullets = 0, 0, []
        if pe_val is not None and pe_val > 0:
            max_pts += 20
            ref_pe = sec_pe if (sec_pe is not None and sec_pe > 0) else 28.0
            if pe_val <= ref_pe:
                score_pts += 20
                plain_bullets.append(f"<b>Valuation (Attractive 🟢):</b> Stock P/E is <b>{pe_val:.1f}x</b>, cheaper than sector/benchmark <b>{ref_pe:.1f}x</b>.")
            elif pe_val <= ref_pe * 1.3:
                score_pts += 12
                plain_bullets.append(f"<b>Valuation (Fair 🟡):</b> Stock P/E is <b>{pe_val:.1f}x</b> vs. benchmark <b>{ref_pe:.1f}x</b>.")
            else:
                score_pts += 5
                plain_bullets.append(f"<b>Valuation (Expensive 🔴):</b> Stock trades at a premium P/E of <b>{pe_val:.1f}x</b> vs. <b>{ref_pe:.1f}x</b>.")

        roe_v = _to_float_safe(info.get("returnOnEquity"))
        if roe_v is not None:
            max_pts += 20
            roe_p = roe_v * 100.0
            if roe_p >= 15:
                score_pts += 20
                plain_bullets.append(f"<b>Profitability (Strong 🟢):</b> High Return on Equity (ROE) of <b>{roe_p:.1f}%</b> shows efficient capital compounding.")
            elif roe_p >= 10:
                score_pts += 12
                plain_bullets.append(f"<b>Profitability (Moderate 🟡):</b> ROE of <b>{roe_p:.1f}%</b> is steady.")
            else:
                score_pts += 5
                plain_bullets.append(f"<b>Profitability (Weak 🔴):</b> Low ROE of <b>{roe_p:.1f}%</b> indicates sub-par capital returns.")

        om_v = _to_float_safe(info.get("operatingMargins"))
        if om_v is not None:
            max_pts += 20
            om_p = om_v * 100.0
            score_pts += 20 if om_p >= 18 else (12 if om_p >= 10 else 5)
            plain_bullets.append(f"<b>Operating Efficiency:</b> Operating profit margin stands at <b>{om_p:.1f}%</b>.")

        de_v = _to_float_safe(info.get("debtToEquity"))
        if de_v is not None:
            max_pts += 20
            if de_v <= 50:
                score_pts += 20
                plain_bullets.append(f"<b>Balance Sheet Safety (Fortress 🟢):</b> Low Debt-to-Equity of <b>{de_v:.1f}%</b> keeps leverage risk minimal.")
            elif de_v <= 100:
                score_pts += 12
                plain_bullets.append(f"<b>Balance Sheet Safety (Manageable 🟡):</b> Moderate Debt-to-Equity of <b>{de_v:.1f}%</b>.")
            else:
                score_pts += 4
                plain_bullets.append(f"<b>Balance Sheet Safety (Leveraged 🔴):</b> Elevated Debt-to-Equity of <b>{de_v:.1f}%</b> increases interest sensitivity.")

        rg_v = _to_float_safe(info.get("revenueGrowth"))
        if rg_v is not None:
            max_pts += 20
            rg_p = rg_v * 100.0
            score_pts += 20 if rg_p >= 12 else (12 if rg_p >= 5 else 4)
            plain_bullets.append(f"<b>Growth Momentum:</b> Latest YoY revenue growth is <b>{rg_p:+.1f}%</b>.")

        health_score = round((score_pts / max_pts) * 100.0, 1) if max_pts > 0 else 50.0
        h_lbl, h_col = (
            ("STRONG INSTITUTIONAL QUALITY 🟢", "#00FF88") if health_score >= 75 else
            (("SOLID / BALANCED PROFILE 🟡", "#FACC15") if health_score >= 55 else ("CAUTIOUS / HIGHER RISK 🔴", "#FF5C8A"))
        )

        if plain_bullets:
            bullets_html = "".join(f"<li style='color:#FFFFFF !important; margin-bottom:5px;'>{b}</li>" for b in plain_bullets)
            verdict_html = (
                f'<div style="background:#0B1221; border:1px solid {h_col}; border-left:5px solid {h_col}; border-radius:5px; padding:14px 18px; margin-bottom:14px;">'
                f'<div style="font-size:0.95rem; font-weight:800; color:{h_col} !important; margin-bottom:8px;">✅ EASY-TO-READ FUNDAMENTAL VERDICT: {h_lbl} (SCORE: {health_score}/100)</div>'
                f'<ul style="margin:0; padding-left:20px; font-size:0.90rem; line-height:1.55;">{bullets_html}</ul>'
                '</div>'
            )
            st.markdown(verdict_html, unsafe_allow_html=True)

        if pros_list or cons_list:
            pc1, pc2 = st.columns(2)
            with pc1:
                p_items = "".join(f"<li style='color:#FFFFFF !important; margin-bottom:4px;'>{x}</li>" for x in pros_list) or "<li style='color:#94A3B8 !important;'>No automated strengths flagged.</li>"
                st.markdown(
                    f'<div style="background:#071A12; border:1px solid #00FF88; border-radius:5px; padding:12px 16px; margin-bottom:14px;">'
                    f'<div style="font-size:0.86rem; font-weight:800; color:#00FF88 !important; margin-bottom:6px;">🟢 FUNDAMENTAL STRENGTHS (PROS)</div>'
                    f'<ul style="margin:0; padding-left:18px; font-size:0.84rem; line-height:1.5;">{p_items}</ul></div>',
                    unsafe_allow_html=True,
                )
            with pc2:
                c_items = "".join(f"<li style='color:#FFFFFF !important; margin-bottom:4px;'>{x}</li>" for x in cons_list) or "<li style='color:#94A3B8 !important;'>No major red flags detected.</li>"
                st.markdown(
                    f'<div style="background:#1F0A14; border:1px solid #FF5C8A; border-radius:5px; padding:12px 16px; margin-bottom:14px;">'
                    f'<div style="font-size:0.86rem; font-weight:800; color:#FF5C8A !important; margin-bottom:6px;">🔴 FUNDAMENTAL RISKS (CONS)</div>'
                    f'<ul style="margin:0; padding-left:18px; font-size:0.84rem; line-height:1.5;">{c_items}</ul></div>',
                    unsafe_allow_html=True,
                )

        # 3. COMPLETE 28-CARD HIGH-CONTRAST A–Z MATRIX
        roce_disp = _fmt(info.get("rocePct"), "%")
        roe_disp = _fmt(info.get("returnOnEquity"), "%", 100.0)
        roe_roce_str = f"{roe_disp} / {roce_disp}" if roce_disp != "N/A" else roe_disp

        cards = [
            ("MARKET CAP", mkt_cap_str, "#00FF88", "Total company size"),
            ("ENTERPRISE VALUE", _fmt_big(info.get("enterpriseValue")), "#38BDF8", "Mkt Cap + Debt - Cash"),
            ("LIVE SPOT PRICE", ltp_str, "#FFFFFF", "Latest traded price"),
            ("NSE VWAP", f"{cur_sym}{vwap_val:,.2f}" if (vwap_val is not None and vwap_val > 0) else "N/A", "#38BDF8", "Volume-weighted avg"),
            ("NSE DELIVERY %", _fmt(deliv, "%"), "#00FF88", "Actual buyer delivery"),
            ("52-WEEK HIGH", _fmt(hi_52), "#FACC15", "1-year peak price"),
            ("52-WEEK LOW", _fmt(lo_52), "#FF5C8A", "1-year trough price"),
            ("STOCK P/E (TTM)", _fmt(pe_val), "#38BDF8", "Price per 1 unit profit"),
            ("FORWARD P/E", _fmt(fwd_pe), "#38BDF8", "Based on next-yr est."),
            ("SECTOR P/E (NSE)", _fmt(sec_pe), "#00FF88", "Industry avg P/E"),
            ("PRICE / BOOK (P/B)", _fmt(info.get("priceToBook")), "#FFFFFF", "Price vs net assets"),
            ("EV / EBITDA", _fmt(info.get("enterpriseToEbitda")), "#38BDF8", "Cash-earnings multiple"),
            ("PRICE / SALES (P/S)", _fmt(info.get("priceToSalesTrailing12Months")), "#FFFFFF", "Price per 1 unit sales"),
            ("PEG RATIO", _fmt(info.get("pegRatio")), "#FACC15", "P/E divided by growth"),
            ("ROE / ROCE", roe_roce_str, "#00FF88", "Equity / capital return"),
            ("RETURN ON ASSETS (ROA)", _fmt(info.get("returnOnAssets"), "%", 100.0), "#00FF88", "Profit on total assets"),
            ("GROSS MARGIN", _fmt(info.get("grossMargins"), "%", 100.0), "#38BDF8", "Revenue minus COGS"),
            ("OPERATING MARGIN", _fmt(info.get("operatingMargins"), "%", 100.0), "#00FF88", "Core business margin"),
            ("NET PROFIT MARGIN", _fmt(info.get("profitMargins"), "%", 100.0), "#00FF88", "Bottom-line margin"),
            ("REVENUE GROWTH (YoY)", _fmt(info.get("revenueGrowth"), "%", 100.0), "#00FF88", "Annual sales growth"),
            ("EARNINGS GROWTH (YoY)", _fmt(info.get("earningsGrowth"), "%", 100.0), "#00FF88", "Annual profit growth"),
            ("DEBT / EQUITY (%)", _fmt(info.get("debtToEquity")), "#FACC15", "Lower = safer balance"),
            ("CURRENT RATIO", _fmt(info.get("currentRatio")), "#38BDF8", "> 1.5 = strong liquidity"),
            ("TOTAL CASH", _fmt_big(info.get("totalCash")), "#00FF88", "Cash & liquid reserves"),
            ("TOTAL DEBT", _fmt_big(info.get("totalDebt")), "#FF5C8A", "Short + long-term debt"),
            ("FREE / OPERATING CF", _fmt_big(info.get("freeCashflow") or info.get("operatingCashflow")), "#00FF88", "Core cash generation"),
            ("EPS (TTM) / BOOK VAL", f"{_fmt(info.get('trailingEps'))} / {_fmt(info.get('bookValue'))}", "#FFFFFF", "Per-share profit / net worth"),
            ("DIVIDEND YIELD / BETA", f"{_fmt(info.get('dividendYield'), '%', 100.0)} / {_fmt(info.get('beta'))}", "#FACC15", "Payout % / 1Y beta"),
        ]
        populated_n = sum(1 for _, v, _, _ in cards if v not in ("N/A", "N/A / N/A"))
        st.caption(f"⚡ Loaded in **{ui_ms_f8:.0f} ms** | Coverage: **{populated_n}/{len(cards)}** metrics populated from **{src_badge}**")

        card_html = "".join(
            f'<div style="background:#111827; border:1px solid #334155; border-radius:5px; padding:11px 13px;">'
            f'<div style="font-size:0.74rem; font-weight:700; color:#E2E8F0 !important; letter-spacing:0.5px;">{lbl}</div>'
            f'<div style="font-size:1.10rem; font-weight:800; color:{col} !important; margin:3px 0;">{val}</div>'
            f'<div style="font-size:0.68rem; color:#94A3B8 !important;">{hint}</div></div>'
            for lbl, val, col, hint in cards
        )
        st.markdown(
            f'<div style="background:#080D1A; border:1px solid #24304D; border-radius:6px; padding:16px; margin-bottom:18px;">'
            f'<div style="font-size:1.0rem; font-weight:800; color:#38BDF8 !important; margin-bottom:10px;">📌 COMPLETE 28-METRIC A–Z STOCK &amp; FUNDAMENTAL MATRIX ({populated_n}/28 POPULATED)</div>'
            f'<div style="display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:10px;">{card_html}</div></div>',
            unsafe_allow_html=True,
        )

        _CHART_FONT = dict(family="JetBrains Mono, Segoe UI, sans-serif", size=12, color="#FFFFFF")

        # 4. ROW 1 VISUALS: HEALTH GAUGE + SHAREHOLDING PIE + CAPITAL STRUCTURE PIE
        st.markdown("#### 🥧 OWNERSHIP, CAPITAL STRUCTURE & HEALTH CHARTS")
        v1, v2, v3 = st.columns(3)

        with v1:
            fig_hlth = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=health_score,
                    number={"font": {"color": "#FFFFFF", "size": 34}},
                    title={"text": f"FUNDAMENTAL SCORE<br><span style='font-size:11px;color:{h_col};'>{h_lbl}</span>", "font": {"color": "#FFFFFF", "size": 13}},
                    gauge={"axis": {"range": [0, 100], "tickcolor": "#FFFFFF", "tickfont": {"color": "#FFFFFF"}}, "bar": {"color": h_col}, "bgcolor": "#111827"},
                )
            )
            fig_hlth.update_layout(template="plotly_dark", plot_bgcolor="#080D1A", paper_bgcolor="#080D1A", font=_CHART_FONT, height=320, margin=dict(l=15, r=15, t=55, b=10))
            st.plotly_chart(fig_hlth, use_container_width=True)

        with v2:
            sh_labels, sh_vals, sh_cols = [], [], []
            for k_s, lbl_s, col_s in [
                ("promoters", "Promoters / Insiders", "#00FF88"),
                ("fii", "FIIs / Foreign Inst.", "#38BDF8"),
                ("dii", "DIIs / Domestic Inst.", "#FACC15"),
                ("gov", "Government", "#FB923C"),
                ("public", "Public / Retail", "#C084FC"),
            ]:
                sv = _to_float_safe(sh_data.get(k_s)) if sh_data else None
                if sv is not None and sv > 0:
                    sh_labels.append(lbl_s)
                    sh_vals.append(round(sv, 2))
                    sh_cols.append(col_s)
            if sh_labels:
                fig_own = go.Figure(go.Pie(labels=sh_labels, values=sh_vals, hole=0.45, marker=dict(colors=sh_cols), textinfo="percent", textfont=dict(color="#020617", size=13)))
                fig_own.update_layout(
                    template="plotly_dark", plot_bgcolor="#080D1A", paper_bgcolor="#080D1A", font=_CHART_FONT,
                    height=320, title=dict(text="Shareholding Pattern (%)", font=dict(color="#FFFFFF", size=14)),
                    legend=dict(orientation="h", y=-0.12, font=dict(color="#FFFFFF", size=11)), margin=dict(l=10, r=10, t=45, b=35),
                )
                st.plotly_chart(fig_own, use_container_width=True)
            else:
                st.info("Shareholding breakdown unavailable for this symbol.")

        with v3:
            tot_debt = _to_float_safe(info.get("totalDebt")) or 0.0
            tot_cash = _to_float_safe(info.get("totalCash")) or 0.0
            eq_tot_v, _ = _latest_two_vals(_pick_row(bs_df, ["Stockholders Equity", "Total Stockholder Equity", "Common Stock Equity"]))
            if eq_tot_v is None:
                ec_v, _ = _latest_two_vals(_pick_row(bs_df, ["Equity Capital", "Common Stock"]))
                rs_v, _ = _latest_two_vals(_pick_row(bs_df, ["Reserves"]))
                if ec_v is not None or rs_v is not None:
                    eq_tot_v = (ec_v or 0.0) + (rs_v or 0.0)
            tot_eq = max(0.0, (eq_tot_v or 0.0) * bs_mult)
            if (tot_debt + tot_cash + tot_eq) > 0:
                fig_cap = go.Figure(
                    go.Pie(
                        labels=["Total Equity", "Total Debt", "Cash & Reserves"],
                        values=[tot_eq, max(0.0, tot_debt), max(0.0, tot_cash)],
                        hole=0.45, marker=dict(colors=["#00FF88", "#FF5C8A", "#38BDF8"]),
                        textinfo="percent", textfont=dict(color="#020617", size=13),
                    )
                )
                fig_cap.update_layout(
                    template="plotly_dark", plot_bgcolor="#080D1A", paper_bgcolor="#080D1A", font=_CHART_FONT,
                    height=320, title=dict(text="Capital Structure Mix", font=dict(color="#FFFFFF", size=14)),
                    legend=dict(orientation="h", y=-0.12, font=dict(color="#FFFFFF", size=11)), margin=dict(l=10, r=10, t=45, b=35),
                )
                st.plotly_chart(fig_cap, use_container_width=True)
            else:
                st.info("Balance sheet capital mix unavailable.")

        # 5. ROW 2 VISUALS: PROFITABILITY BAR + PRICE VS 52W / TARGETS BAR
        b1, b2 = st.columns(2)
        with b1:
            m_labels, m_vals, m_cols = [], [], []
            for lbl_m, val_m, col_m in [
                ("Gross Margin", (_to_float_safe(info.get("grossMargins")) or np.nan) * 100.0, "#38BDF8"),
                ("Op. Margin", (_to_float_safe(info.get("operatingMargins")) or np.nan) * 100.0, "#00FF88"),
                ("Net Margin", (_to_float_safe(info.get("profitMargins")) or np.nan) * 100.0, "#22C55E"),
                ("ROE", (_to_float_safe(info.get("returnOnEquity")) or np.nan) * 100.0, "#FACC15"),
                ("ROCE", _to_float_safe(info.get("rocePct")) if info.get("rocePct") is not None else np.nan, "#FB923C"),
                ("ROA", (_to_float_safe(info.get("returnOnAssets")) or np.nan) * 100.0, "#C084FC"),
            ]:
                if isinstance(val_m, (int, float)) and not np.isnan(val_m):
                    m_labels.append(lbl_m)
                    m_vals.append(round(float(val_m), 2))
                    m_cols.append(col_m)
            if m_labels:
                fig_mbar = go.Figure(go.Bar(x=m_labels, y=m_vals, marker_color=m_cols, text=[f"{v:.1f}%" for v in m_vals], textposition="outside", textfont=dict(color="#FFFFFF", size=12)))
                fig_mbar.update_layout(
                    template="plotly_dark", plot_bgcolor="#080D1A", paper_bgcolor="#080D1A", font=_CHART_FONT,
                    height=350, title=dict(text="Profitability & Return Ratios (%)", font=dict(color="#FFFFFF", size=14)),
                    yaxis=dict(title="Percent (%)", gridcolor="#1E293B", tickfont=dict(color="#FFFFFF")),
                    xaxis=dict(tickfont=dict(color="#FFFFFF")), margin=dict(l=10, r=10, t=45, b=10),
                )
                st.plotly_chart(fig_mbar, use_container_width=True)
            else:
                st.info("Profitability ratio series unavailable.")

        with b2:
            v_labels, v_vals, v_cols = [], [], []
            for lbl_v, val_v, col_v in [
                ("52W Low", lo_52, "#FF5C8A"),
                ("Target Low", target_low, "#FB923C"),
                ("Current LTP", ltp_num, "#38BDF8"),
                ("Target Mean", target_mean, "#00FF88"),
                ("52W High", hi_52, "#FACC15"),
                ("Target High", target_high, "#C084FC"),
            ]:
                if val_v is not None and val_v > 0:
                    v_labels.append(lbl_v)
                    v_vals.append(round(float(val_v), 2))
                    v_cols.append(col_v)
            if v_labels:
                fig_px = go.Figure(go.Bar(x=v_labels, y=v_vals, marker_color=v_cols, text=[f"{cur_sym}{v:,.1f}" for v in v_vals], textposition="outside", textfont=dict(color="#FFFFFF", size=12)))
                fig_px.update_layout(
                    template="plotly_dark", plot_bgcolor="#080D1A", paper_bgcolor="#080D1A", font=_CHART_FONT,
                    height=350, title=dict(text=f"Price vs. 52W Range & Analyst Targets ({cur_sym})", font=dict(color="#FFFFFF", size=14)),
                    yaxis=dict(title=f"Price ({cur_sym})", gridcolor="#1E293B", tickfont=dict(color="#FFFFFF")),
                    xaxis=dict(tickfont=dict(color="#FFFFFF")), margin=dict(l=10, r=10, t=45, b=10),
                )
                st.plotly_chart(fig_px, use_container_width=True)
            else:
                st.info("52-week price positioning unavailable.")

        # 6. ROW 3 VISUALS: REVENUE / NET INCOME / MARGIN TREND + CASH FLOW QUALITY
        target_div = 1e7 if cur_sym == "₹" else 1e6
        scale_lbl = "₹ Cr" if cur_sym == "₹" else f"{cur_sym} M"

        tr_col1, tr_col2 = st.columns(2)
        with tr_col1:
            fin_freq = st.radio("> REVENUE & PROFIT PERIOD", ["Annual", "Quarterly"], horizontal=True, key="f8_fin_freq")
            src_inc = inc_df if fin_freq == "Annual" else q_inc_df
            src_mult = inc_mult if fin_freq == "Annual" else q_inc_mult
            rev_row = _pick_row(src_inc, ["Total Revenue", "Operating Revenue", "Sales", "Revenue"])
            ni_row = _pick_row(src_inc, ["Net Income", "Net Income Common Stockholders", "Net Profit"])
            if rev_row is not None and ni_row is not None:
                yrs = list(src_inc.columns)[::-1][-10:]
                scale_factor = src_mult / target_div
                rev_v = [(_to_float_safe(rev_row[y]) or 0.0) * scale_factor for y in yrs]
                ni_v = [(_to_float_safe(ni_row[y]) or 0.0) * scale_factor for y in yrs]
                nm_v = [(n / r * 100.0) if r > 0 else 0.0 for r, n in zip(rev_v, ni_v)]
                fig_fin = make_subplots(specs=[[{"secondary_y": True}]])
                fig_fin.add_trace(go.Bar(x=yrs, y=rev_v, name=f"Revenue ({scale_lbl})", marker_color="#38BDF8"), secondary_y=False)
                fig_fin.add_trace(go.Bar(x=yrs, y=ni_v, name=f"Net Income ({scale_lbl})", marker_color="#00FF88"), secondary_y=False)
                fig_fin.add_trace(go.Scatter(x=yrs, y=nm_v, name="Net Margin (%)", mode="lines+markers", line=dict(color="#FACC15", width=2.8)), secondary_y=True)
                fig_fin.update_layout(
                    template="plotly_dark", plot_bgcolor="#080D1A", paper_bgcolor="#080D1A", font=_CHART_FONT,
                    barmode="group", height=370, title=dict(text=f"{fin_freq} Revenue, Net Income & Margin %", font=dict(color="#FFFFFF", size=14)),
                    legend=dict(orientation="h", y=1.12, font=dict(color="#FFFFFF", size=11)), margin=dict(l=10, r=10, t=48, b=10),
                )
                fig_fin.update_yaxes(title_text=scale_lbl, gridcolor="#1E293B", tickfont=dict(color="#FFFFFF"), secondary_y=False)
                fig_fin.update_yaxes(title_text="Margin (%)", tickfont=dict(color="#FACC15"), secondary_y=True)
                st.plotly_chart(fig_fin, use_container_width=True)
            else:
                st.info(f"{fin_freq} revenue/profit trajectory unavailable.")

        with tr_col2:
            st.markdown("<div style='height:42px;'></div>", unsafe_allow_html=True)
            ocf_row = _pick_row(cf_df, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities", "Cash from Operating Activity"])
            fcf_row = _pick_row(cf_df, ["Free Cash Flow", "Cash from Investing Activity"])
            cap_row = _pick_row(cf_df, ["Capital Expenditure", "Cash from Financing Activity"])
            if ocf_row is not None:
                c_yrs = list(cf_df.columns)[::-1][-10:]
                cf_scale = cf_mult / target_div
                ocf_v = [(_to_float_safe(ocf_row[y]) or 0.0) * cf_scale for y in c_yrs]
                fig_cf = go.Figure()
                fig_cf.add_trace(go.Bar(x=c_yrs, y=ocf_v, name=f"Operating CF ({scale_lbl})", marker_color="#38BDF8"))
                if fcf_row is not None:
                    fcf_lbl = "Free Cash Flow" if "free" in str(fcf_row.name).lower() else "Investing CF"
                    fig_cf.add_trace(go.Bar(x=c_yrs, y=[(_to_float_safe(fcf_row[y]) or 0.0) * cf_scale for y in c_yrs], name=f"{fcf_lbl} ({scale_lbl})", marker_color="#00FF88"))
                if cap_row is not None:
                    cap_lbl = "CapEx" if "capital" in str(cap_row.name).lower() else "Financing CF"
                    fig_cf.add_trace(go.Bar(x=c_yrs, y=[(_to_float_safe(cap_row[y]) or 0.0) * cf_scale for y in c_yrs], name=f"{cap_lbl} ({scale_lbl})", marker_color="#FF5C8A"))
                fig_cf.update_layout(
                    template="plotly_dark", plot_bgcolor="#080D1A", paper_bgcolor="#080D1A", font=_CHART_FONT,
                    barmode="group", height=370, title=dict(text=f"Cash Flow Quality Engine ({scale_lbl})", font=dict(color="#FFFFFF", size=14)),
                    yaxis=dict(gridcolor="#1E293B", tickfont=dict(color="#FFFFFF")),
                    legend=dict(orientation="h", y=1.12, font=dict(color="#FFFFFF", size=11)), margin=dict(l=10, r=10, t=48, b=10),
                )
                st.plotly_chart(fig_cf, use_container_width=True)
            else:
                st.info("Multi-year cash flow breakdown unavailable.")

        # 7. AUDITED FINANCIAL STATEMENTS + LIVE NSE CORPORATE ACTIONS & BOARD MEETINGS
        st.markdown("#### 📊 AUDITED FINANCIAL STATEMENTS & LIVE NSE CORPORATE ACTIONS")
        fin_tab1, fin_tab2, fin_tab3, fin_tab4, fin_tab5, fin_tab6 = st.tabs(
            ["Annual Income", "Quarterly Income", "Balance Sheet", "Cash Flow", "NSE Corporate Actions", "NSE Board Meetings"]
        )
        with fin_tab1:
            if not inc_df.empty:
                st.dataframe(inc_df, use_container_width=True)
                st.download_button("📥 DOWNLOAD INCOME (.CSV)", inc_df.to_csv(), f"{selected_stock}_Income.csv", "text/csv", key="f8_dl_inc")
            else:
                st.info("Unavailable.")
        with fin_tab2:
            if not q_inc_df.empty:
                st.dataframe(q_inc_df, use_container_width=True)
                st.download_button("📥 DOWNLOAD QUARTERLY (.CSV)", q_inc_df.to_csv(), f"{selected_stock}_Quarterly.csv", "text/csv", key="f8_dl_qinc")
            else:
                st.info("Unavailable.")
        with fin_tab3:
            if not bs_df.empty:
                st.dataframe(bs_df, use_container_width=True)
                st.download_button("📥 DOWNLOAD BALANCE SHEET (.CSV)", bs_df.to_csv(), f"{selected_stock}_BalanceSheet.csv", "text/csv", key="f8_dl_bs")
            else:
                st.info("Unavailable.")
        with fin_tab4:
            if not cf_df.empty:
                st.dataframe(cf_df, use_container_width=True)
                st.download_button("📥 DOWNLOAD CASHFLOW (.CSV)", cf_df.to_csv(), f"{selected_stock}_CashFlow.csv", "text/csv", key="f8_dl_cf")
            else:
                st.info("Unavailable.")
        with fin_tab5:
            if not corp_actions_df.empty:
                st.dataframe(corp_actions_df, use_container_width=True, hide_index=True)
                st.download_button("📥 DOWNLOAD CORP ACTIONS (.CSV)", corp_actions_df.to_csv(index=False), f"{selected_stock}_CorpActions.csv", "text/csv", key="f8_dl_ca")
            else:
                st.info("No recent NSE corporate actions listed.")
        with fin_tab6:
            if not board_meetings_df.empty:
                st.dataframe(board_meetings_df, use_container_width=True, hide_index=True)
            else:
                st.info("No recent NSE board meetings listed.")


# ------------------------------------------------------------------------------
# [9] RISK TAB — ZERO-LATENCY C++17 SIMD WALL STREET CRO RISK MANAGER
#     (TAIL VaR/CVaR | BETA & CAPTURE | STRESS-TEST | DRAWDOWNS | 5-STAGE DUPONT)
# ------------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def _compute_wallstreet_risk_cached(ticker: str, asset_class_val: str):
    """5-thread parallel fetch + C++17 SIMD risk kernel + benchmark Beta/Capture + DuPont (5m cache)."""
    t0 = time.perf_counter()
    bench_sym = "^NSEI" if (ticker.endswith(".NS") or ticker.endswith(".BO") or ticker.startswith("^NSE") or ticker.startswith("^CNX")) else "^GSPC"

    def _safe(fn, default):
        try:
            r = fn()
            return r if r is not None else default
        except Exception:
            return default

    with ThreadPoolExecutor(max_workers=5) as ex:
        f_raw = ex.submit(_safe, lambda: fetch_historical_data(ticker, period="2y"), pd.DataFrame())
        f_bmk = ex.submit(_safe, lambda: fetch_historical_data(bench_sym, period="2y"), pd.DataFrame())
        f_fin = ex.submit(_safe, lambda: yf.Ticker(ticker).financials, pd.DataFrame())
        f_bs = ex.submit(_safe, lambda: yf.Ticker(ticker).balance_sheet, pd.DataFrame())
        f_ltp = ex.submit(_safe, lambda: get_live_ltp(ticker, asset_class_val, fallback_close=None), (None, "CLOSE"))

        raw = _safe_future(f_raw, pd.DataFrame(), 18)
        bmk = _safe_future(f_bmk, pd.DataFrame(), 14)
        fin = _safe_future(f_fin, pd.DataFrame(), 12)
        bs = _safe_future(f_bs, pd.DataFrame(), 12)
        live_px, ltp_src = _safe_future(f_ltp, (None, "HISTORICAL CLOSE"), 8)

    if raw is None or raw.empty or "Close" not in raw.columns:
        return None

    c_ser = extract_series(raw, "Close").dropna()
    daily_ret = c_ser.pct_change().dropna()
    if len(daily_ret) < 15:
        return None

    r_np = daily_ret.values.astype(np.float64)
    spot_px = float(live_px) if (live_px is not None and not np.isnan(live_px) and float(live_px) > 0) else float(c_ser.iloc[-1])

    # C++17 SIMD Single-Pass Risk Kernel
    if run_risk_fast is not None:
        dd_curve, rm, rk_lbl = run_risk_fast(r_np)
        var_95 = rm["var95"] * 100.0
        var_99 = rm["var99"] * 100.0
        cvar_95 = rm["cvar95"] * 100.0
        skew_d = rm["skew"]
        ex_kurt = rm["ex_kurt"]
        max_dd_pct = rm["max_dd_pct"]
        ulcer_idx = rm["ulcer_idx"]
    else:
        cum = (1.0 + daily_ret).cumprod()
        dd_curve = ((cum / cum.cummax()) - 1.0).values * 100.0
        var_95 = float(np.percentile(r_np, 5) * 100.0)
        var_99 = float(np.percentile(r_np, 1) * 100.0)
        cvar_95 = float(r_np[r_np <= np.percentile(r_np, 5)].mean() * 100.0)
        mu_r, sig_r = float(np.mean(r_np)), float(np.std(r_np)) + 1e-8
        skew_d = float(np.mean(((r_np - mu_r) / sig_r) ** 3))
        ex_kurt = float(np.mean(((r_np - mu_r) / sig_r) ** 4) - 3.0)
        max_dd_pct = float(np.min(dd_curve))
        ulcer_idx = float(np.sqrt(np.mean(dd_curve ** 2)))
        rk_lbl = "NumPy Fallback"

    # Cornish-Fisher Fat-Tail Adjusted 95% VaR
    z_norm = -1.6448536
    z_cf = (
        z_norm
        + ((z_norm ** 2 - 1.0) * skew_d / 6.0)
        + ((z_norm ** 3 - 3.0 * z_norm) * ex_kurt / 24.0)
        - ((2.0 * (z_norm ** 3) - 5.0 * z_norm) * (skew_d ** 2) / 36.0)
    )
    cf_var_95 = (float(np.mean(r_np)) + z_cf * float(np.std(r_np))) * 100.0

    # Institutional Ratios (Sharpe, Sortino, Calmar, Tail Ratio, Win Day %)
    ann_ret = float(np.mean(r_np) * 252.0)
    ann_vol = float(np.std(r_np) * np.sqrt(252.0))
    rf_ann = 0.065 if bench_sym == "^NSEI" else 0.045
    sharpe = (ann_ret - rf_ann) / (ann_vol + 1e-8)
    down_r = r_np[r_np < 0]
    down_vol = float(np.std(down_r) * np.sqrt(252.0)) if len(down_r) > 2 else ann_vol
    sortino = (ann_ret - rf_ann) / (down_vol + 1e-8)
    calmar = (ann_ret * 100.0) / (abs(max_dd_pct) + 1e-8)
    p95_ret = float(np.percentile(r_np, 95))
    p05_ret = abs(float(np.percentile(r_np, 5))) + 1e-8
    tail_ratio = p95_ret / p05_ret

    # Benchmark-Relative Risk: Beta, Annualized Alpha, Upside / Downside Capture
    beta_val, alpha_ann_pct, up_cap, down_cap = np.nan, np.nan, np.nan, np.nan
    if bmk is not None and not bmk.empty and "Close" in bmk.columns:
        b_ret = extract_series(bmk, "Close").dropna().pct_change().dropna()
        aligned = pd.concat([daily_ret.rename("s"), b_ret.rename("b")], axis=1).dropna()
        if len(aligned) >= 30 and float(aligned["b"].var()) > 1e-10:
            cov_sb = float(np.cov(aligned["s"], aligned["b"])[0, 1])
            var_b = float(np.var(aligned["b"], ddof=1))
            beta_val = cov_sb / var_b
            b_ann = float(aligned["b"].mean() * 252.0)
            s_ann = float(aligned["s"].mean() * 252.0)
            alpha_ann_pct = (s_ann - (rf_ann + beta_val * (b_ann - rf_ann))) * 100.0
            up_m = aligned[aligned["b"] > 0]
            dn_m = aligned[aligned["b"] < 0]
            if not up_m.empty and float(up_m["b"].mean()) != 0:
                up_cap = float(up_m["s"].mean() / up_m["b"].mean() * 100.0)
            if not dn_m.empty and float(dn_m["b"].mean()) != 0:
                down_cap = float(dn_m["s"].mean() / dn_m["b"].mean() * 100.0)

    # Top 5 Historical Drawdown Episodes
    dd_ser = pd.Series(dd_curve, index=daily_ret.index)
    episodes = []
    in_dd = False
    pk_dt, tr_dt, tr_val = None, None, 0.0
    for dt_i, val_i in dd_ser.items():
        if val_i < -0.5 and not in_dd:
            in_dd = True
            pk_dt, tr_dt, tr_val = dt_i, dt_i, float(val_i)
        elif in_dd:
            if val_i < tr_val:
                tr_val, tr_dt = float(val_i), dt_i
            if val_i >= -0.05:
                episodes.append(
                    {
                        "Start Date": str(pk_dt)[:10],
                        "Trough Date": str(tr_dt)[:10],
                        "Recovery Date": str(dt_i)[:10],
                        "Depth (%)": round(tr_val, 2),
                        "Duration (Days)": int((dt_i - pk_dt).days),
                    }
                )
                in_dd = False
    if in_dd:
        episodes.append(
            {
                "Start Date": str(pk_dt)[:10],
                "Trough Date": str(tr_dt)[:10],
                "Recovery Date": "Ongoing",
                "Depth (%)": round(tr_val, 2),
                "Duration (Days)": int((dd_ser.index[-1] - pk_dt).days),
            }
        )
    df_episodes = pd.DataFrame(episodes).sort_values("Depth (%)").head(5).reset_index(drop=True) if episodes else pd.DataFrame()

    # Rolling Volatility Series
    roll_vol_20 = daily_ret.rolling(20).std() * np.sqrt(252) * 100.0
    roll_vol_60 = daily_ret.rolling(60).std() * np.sqrt(252) * 100.0

    # 5-Stage DuPont ROE Decomposition
    dupont_data = None
    if fin is not None and not fin.empty and bs is not None and not bs.empty:
        try:
            ni = float(fin.loc["Net Income"].iloc[0]) if "Net Income" in fin.index else np.nan
            ebt = float(fin.loc["Pretax Income"].iloc[0]) if "Pretax Income" in fin.index else (ni * 1.25 if pd.notna(ni) else np.nan)
            ebit = float(fin.loc["EBIT"].iloc[0]) if "EBIT" in fin.index else (ebt * 1.15 if pd.notna(ebt) else np.nan)
            rev = float(fin.loc["Total Revenue"].iloc[0]) if "Total Revenue" in fin.index else np.nan
            assets = float(bs.loc["Total Assets"].iloc[0]) if "Total Assets" in bs.index else np.nan
            eq_key = next((k for k in ["Stockholders Equity", "Total Stockholder Equity", "Common Stock Equity"] if k in bs.index), None)
            equity = float(bs.loc[eq_key].iloc[0]) if eq_key else np.nan
            if not any(np.isnan([ni, ebt, ebit, rev, assets, equity])) and abs(rev) > 0 and abs(assets) > 0 and abs(equity) > 0:
                tb = ni / (ebt + 1e-8)
                ib = ebt / (ebit + 1e-8)
                em = ebit / (rev + 1e-8)
                at = rev / (assets + 1e-8)
                lev = assets / (equity + 1e-8)
                roe_dp = tb * ib * em * at * lev * 100.0
                dupont_data = {
                    "tax_burden": tb,
                    "interest_burden": ib,
                    "ebit_margin_pct": em * 100.0,
                    "asset_turnover": at,
                    "leverage": lev,
                    "roe_pct": roe_dp,
                }
        except Exception:
            dupont_data = None

    return {
        "rk_lbl": rk_lbl,
        "spot_px": spot_px,
        "bench_sym": bench_sym,
        "n_sessions": len(r_np),
        "r_np": r_np,
        "dates": daily_ret.index,
        "dd_curve": dd_curve,
        "roll_vol_20": roll_vol_20,
        "roll_vol_60": roll_vol_60,
        "var_95": var_95,
        "var_99": var_99,
        "cf_var_95": cf_var_95,
        "cvar_95": cvar_95,
        "skew_d": skew_d,
        "ex_kurt": ex_kurt,
        "max_dd_pct": max_dd_pct,
        "ulcer_idx": ulcer_idx,
        "ann_vol_pct": ann_vol * 100.0,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "tail_ratio": tail_ratio,
        "beta": beta_val,
        "alpha_pct": alpha_ann_pct,
        "up_cap": up_cap,
        "down_cap": down_cap,
        "df_episodes": df_episodes,
        "dupont": dupont_data,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


with tab_quant_risk:
    t_rk0 = time.perf_counter()
    st.markdown("### 🔬 C++17 SIMD WALL STREET CRO RISK MANAGER & 5-STAGE DUPONT ENGINE")

    rc1, rc2, rc3 = st.columns([0.42, 0.34, 0.24])
    with rc1:
        auto_rk = st.toggle("⚡ ZERO-LATENCY AUTO-LOAD (C++17 SIMD + 5M CACHE)", value=True, key="rk_auto_v2")
    with rc2:
        pos_capital = st.number_input(
            f"> POSITION EXPOSURE FOR STRESS-TEST ({cur_sym or 'Units'})",
            min_value=1000.0, value=100000.0, step=10000.0, key="rk_pos_cap",
        )
    with rc3:
        st.markdown("<br>", unsafe_allow_html=True)
        force_rk = st.button("↻ FORCE LIVE REFRESH", type="primary", key="rk_force_v2")

    if force_rk:
        _compute_wallstreet_risk_cached.clear()

    if auto_rk or force_rk or st.session_state.get("rk_v2_tk") == selected_stock:
        res_rk = _compute_wallstreet_risk_cached(selected_stock, asset_class)
        st.session_state["rk_v2_tk"] = selected_stock

        if res_rk is None:
            st.error(f"Insufficient historical return data to compute risk surface for `{selected_stock}`.")
        else:
            ui_ms_rk = (time.perf_counter() - t_rk0) * 1000.0
            # Risk Resilience Score (0–100, higher = safer institutional profile)
            vol_pen = min(35.0, max(0.0, (res_rk["ann_vol_pct"] - 15.0) * 1.1))
            dd_pen = min(35.0, max(0.0, (abs(res_rk["max_dd_pct"]) - 10.0) * 0.85))
            tail_pen = min(20.0, max(0.0, res_rk["ex_kurt"] * 2.5))
            skew_pen = 10.0 if res_rk["skew_d"] < -0.5 else 0.0
            risk_safety_score = round(max(5.0, min(98.0, 100.0 - vol_pen - dd_pen - tail_pen - skew_pen)), 1)

            if risk_safety_score >= 72:
                cro_lbl, cro_col = "LOW-TO-MODERATE INSTITUTIONAL RISK 🟢", "#00FF66"
            elif risk_safety_score >= 48:
                cro_lbl, cro_col = "ELEVATED VOLATILITY / ACTIVE RISK 🟡", "#FFB000"
            else:
                cro_lbl, cro_col = "HIGH TAIL-RISK / SPECULATIVE PROFILE 🔴", "#FF3366"

            beta_str = f"{res_rk['beta']:.2f}" if pd.notna(res_rk["beta"]) else "N/A"
            alpha_str = f"{res_rk['alpha_pct']:+.2f}%" if pd.notna(res_rk["alpha_pct"]) else "N/A"
            up_str = f"{res_rk['up_cap']:.0f}%" if pd.notna(res_rk["up_cap"]) else "N/A"
            dn_str = f"{res_rk['down_cap']:.0f}%" if pd.notna(res_rk["down_cap"]) else "N/A"

            # Dynamic CRO Risk Verdict Banner
            st.markdown(
                f"""
                <div style="background:linear-gradient(90deg, rgba(255,51,102,0.08) 0%, #05060c 100%);
                            border:1px solid #1a1a2e; border-left:4px solid {cro_col}; padding:14px 18px; margin:6px 0 14px 0;">
                    <div style="font-size:0.78rem; font-weight:800; color:{cro_col}; letter-spacing:1px; margin-bottom:5px;">
                        🛡️ CRO RISK VERDICT: {cro_lbl} (SAFETY SCORE: {risk_safety_score}/100)
                    </div>
                    <div style="font-size:0.84rem; color:#D8DCE8; line-height:1.6;">
                        On a <b>{cur_sym}{pos_capital:,.0f}</b> position in <b>{selected_stock}</b>, 1-day 95% Cornish-Fisher tail risk is
                        <b>{cur_sym}{abs(res_rk['cf_var_95']/100.0)*pos_capital:,.0f}</b> (<b>{res_rk['cf_var_95']:.2f}%</b>),
                        while extreme tail Expected Shortfall (CVaR 95%) averages <b>{cur_sym}{abs(res_rk['cvar_95']/100.0)*pos_capital:,.0f}</b>
                        (<b>{res_rk['cvar_95']:.2f}%</b>). Benchmark Beta vs <b>{res_rk['bench_sym']}</b> is <b>{beta_str}</b>
                        (Upside/Downside Capture: <b>{up_str} / {dn_str}</b>).
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.caption(
                f"⚡ C++17 Kernel: **{res_rk['rk_lbl']}** | Total Tab Latency: **{ui_ms_rk:.1f} ms** | "
                f"Sessions: **{res_rk['n_sessions']}** | Benchmark: **{res_rk['bench_sym']}**"
            )

            # Row 1 KPIs: Tail Risk & Drawdown
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("1D 95% HIST VaR", f"{res_rk['var_95']:.2f}%", f"-{cur_sym}{abs(res_rk['var_95']/100)*pos_capital:,.0f} Risk")
            k2.metric("1D CORNISH-FISHER VaR", f"{res_rk['cf_var_95']:.2f}%", "Fat-Tail Adjusted")
            k3.metric("EXPECTED SHORTFALL", f"{res_rk['cvar_95']:.2f}%", f"99% VaR: {res_rk['var_99']:.2f}%")
            k4.metric("MAX DRAWDOWN", f"{res_rk['max_dd_pct']:.2f}%", f"Ulcer Index: {res_rk['ulcer_idx']:.2f}")
            k5.metric("ANNUALIZED VOL", f"{res_rk['ann_vol_pct']:.2f}%", f"Tail Ratio: {res_rk['tail_ratio']:.2f}x")

            # Row 2 KPIs: Factor & Risk-Adjusted Ratios
            f1, f2, f3, f4, f5 = st.columns(5)
            f1.metric(f"BETA vs {res_rk['bench_sym']}", beta_str, f"Alpha: {alpha_str}")
            f2.metric("UP / DOWN CAPTURE", f"{up_str} / {dn_str}")
            f3.metric("SHARPE / SORTINO", f"{res_rk['sharpe']:.2f} / {res_rk['sortino']:.2f}")
            f4.metric("CALMAR RATIO", f"{res_rk['calmar']:.2f}", "AnnRet / |MaxDD|")
            f5.metric("SKEW / EX. KURTOSIS", f"{res_rk['skew_d']:+.2f} / {res_rk['ex_kurt']:+.2f}")

            # Visual Row 1: Underwater Drawdown + Rolling Vol | Fat-Tail Return Distribution Histogram
            v1, v2 = st.columns([0.58, 0.42])
            with v1:
                fig_dd = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.55, 0.45])
                fig_dd.add_trace(
                    go.Scatter(
                        x=res_rk["dates"], y=res_rk["dd_curve"], fill="tozeroy",
                        fillcolor="rgba(255,51,102,0.22)", line=dict(color="#FF3366", width=1.8), name="Underwater DD (%)",
                    ),
                    row=1, col=1,
                )
                fig_dd.add_trace(go.Scattergl(x=res_rk["dates"], y=res_rk["roll_vol_20"], line=dict(color="#00F0FF", width=1.6), name="20D Vol (%)"), row=2, col=1)
                fig_dd.add_trace(go.Scattergl(x=res_rk["dates"], y=res_rk["roll_vol_60"], line=dict(color="#FFB000", width=1.6), name="60D Vol (%)"), row=2, col=1)
                fig_dd.update_layout(
                    template="plotly_dark", plot_bgcolor="#020204", paper_bgcolor="#020204",
                    height=440, title="Underwater Drawdown & Rolling Volatility Regimes", margin=dict(l=10, r=10, t=40, b=10),
                )
                st.plotly_chart(fig_dd, use_container_width=True)

            with v2:
                r_pct = res_rk["r_np"] * 100.0
                fig_dist = go.Figure(go.Histogram(x=r_pct, nbinsx=55, marker_color="#00F0FF", opacity=0.82, name="Daily Returns %"))
                fig_dist.add_vline(x=res_rk["var_95"], line_dash="dash", line_color="#FFB000", annotation_text="VaR 95%")
                fig_dist.add_vline(x=res_rk["cf_var_95"], line_dash="dot", line_color="#A855F7", annotation_text="CF-VaR")
                fig_dist.add_vline(x=res_rk["cvar_95"], line_dash="solid", line_color="#FF3366", annotation_text="CVaR 95%")
                fig_dist.update_layout(
                    template="plotly_dark", plot_bgcolor="#020204", paper_bgcolor="#020204",
                    height=440, title="Daily Return Fat-Tail Distribution (%)",
                    xaxis_title="Daily Return (%)", yaxis_title="Sessions", margin=dict(l=10, r=10, t=40, b=10),
                )
                st.plotly_chart(fig_dist, use_container_width=True)

            # Row 2: Macro Stress-Test Simulator + Top 5 Drawdown Episodes
            st_c1, st_c2 = st.columns(2)
            with st_c1:
                st.markdown("#### 💥 BETA-SCALED MACRO STRESS-TEST SIMULATOR")
                b_eff = float(res_rk["beta"]) if pd.notna(res_rk["beta"]) else 1.0
                shocks = [
                    ("Benchmark Pullback (-5%)", -5.0 * b_eff),
                    ("Market Correction (-10%)", -10.0 * b_eff),
                    ("Bear Market Crash (-20%)", -20.0 * b_eff),
                    ("1D 99% Tail Shock (Historical)", res_rk["var_99"]),
                    ("Worst 2Y Drawdown Replay", res_rk["max_dd_pct"]),
                ]
                stress_df = pd.DataFrame(
                    [
                        {
                            "Stress Scenario": nm,
                            "Est. Stock Impact (%)": f"{imp:.2f}%",
                            f"Est. P&L Impact ({cur_sym})": f"{(imp / 100.0) * pos_capital:+,.0f}",
                            f"Remaining Capital ({cur_sym})": f"{max(0.0, pos_capital * (1.0 + imp / 100.0)):,.0f}",
                        }
                        for nm, imp in shocks
                    ]
                )
                st.dataframe(stress_df, use_container_width=True, hide_index=True)

            with st_c2:
                st.markdown("#### 📉 TOP 5 HISTORICAL DRAWDOWN EPISODES (2Y)")
                if not res_rk["df_episodes"].empty:
                    st.dataframe(res_rk["df_episodes"], use_container_width=True, hide_index=True)
                else:
                    st.info("No major drawdown episodes > 0.5% recorded in lookback window.")

            # 5-Stage DuPont ROE Decomposition + Bar Visual
            if res_rk["dupont"] is not None:
                dp = res_rk["dupont"]
                st.markdown("#### 🧬 5-STAGE DUPONT ROE DECOMPOSITION")
                dp1, dp2 = st.columns([0.52, 0.48])
                with dp1:
                    dupont_df = pd.DataFrame(
                        {
                            "DuPont Component": [
                                "1. Tax Burden (NI / EBT)",
                                "2. Interest Burden (EBT / EBIT)",
                                "3. EBIT Margin (EBIT / Revenue)",
                                "4. Asset Turnover (Revenue / Assets)",
                                "5. Financial Leverage (Assets / Equity)",
                                "⇒ Decomposed ROE (%)",
                            ],
                            "Multiplier Value": [
                                f"{dp['tax_burden']:.3f}x",
                                f"{dp['interest_burden']:.3f}x",
                                f"{dp['ebit_margin_pct']:.2f}%",
                                f"{dp['asset_turnover']:.3f}x",
                                f"{dp['leverage']:.2f}x",
                                f"{dp['roe_pct']:.2f}%",
                            ],
                        }
                    )
                    st.dataframe(dupont_df, use_container_width=True, hide_index=True)
                with dp2:
                    fig_dp = go.Figure(
                        go.Bar(
                            x=["Tax Burden", "Int. Burden", "Asset Turn.", "Fin. Leverage"],
                            y=[dp["tax_burden"], dp["interest_burden"], dp["asset_turnover"], dp["leverage"]],
                            marker_color=["#00F0FF", "#38BDF8", "#00FF66", "#FFB000"],
                            text=[f"{v:.2f}x" for v in [dp["tax_burden"], dp["interest_burden"], dp["asset_turnover"], dp["leverage"]]],
                            textposition="outside",
                        )
                    )
                    fig_dp.update_layout(
                        template="plotly_dark", plot_bgcolor="#020204", paper_bgcolor="#020204",
                        height=250, title=f"DuPont Multipliers (EBIT Margin {dp['ebit_margin_pct']:.1f}% → ROE {dp['roe_pct']:.1f}%)",
                        margin=dict(l=10, r=10, t=38, b=10),
                    )
                    st.plotly_chart(fig_dp, use_container_width=True)
            else:
                st.info("Insufficient audited accounting rows for 5-Stage DuPont ROE decomposition.")

            with st.expander("📖 HOW TO READ THIS WALL STREET RISK ENGINE", expanded=False):
                st.markdown(
                    """
- **Historical VaR vs. Cornish-Fisher VaR:** Historical 95% VaR is the 5th-worst daily return in the sample; **Cornish-Fisher VaR** adjusts mathematically for negative skewness and fat tails (excess kurtosis) so crash risk isn't underestimated.
- **Expected Shortfall (CVaR 95%):** The average daily loss *when* returns breach the 95% VaR threshold — the primary Basel III institutional tail-risk metric.
- **Ulcer Index:** Measures both the **depth** and **duration** of drawdowns (lower is smoother; high Ulcer Index means prolonged underwater pain).
- **Upside / Downside Capture vs. Benchmark:** An institutional compounder captures **> 100%** of market rallies while suffering **< 85%** of market selloffs.
- **5-Stage DuPont ROE:** Breaks Return on Equity into operational profitability (**EBIT Margin**), efficiency (**Asset Turnover**), financing/tax drag (**Interest & Tax Burdens**), and debt amplification (**Financial Leverage**).
                    """
                )

# ------------------------------------------------------------------------------
# [10] PORTFOLIO TAB — ZERO-LATENCY C++17 OPENMP WALL STREET PORTFOLIO OPTIMIZER
#      (50,000 TRIALS | 4 STRATEGIES | EQUITY CURVE | PIE CHARTS | SHARE TICKET)
# ------------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def _run_wallstreet_portfolio_cached(
    basket_tuple: tuple,
    rf_rate_val: float,
    max_w_cap_val: float,
    n_trials_val: int,
):
    """8-thread parallel calendar alignment + 50,000-trial C++17 OpenMP frontier + 2Y backtest (5m cache)."""
    t0 = time.perf_counter()
    basket = list(basket_tuple)
    series_map = {}

    def _pull_close(sym: str):
        try:
            df_t = fetch_historical_data(sym, period="2y")
            if df_t is not None and not df_t.empty and "Close" in df_t.columns:
                return sym, extract_series(df_t, "Close").dropna()
        except Exception:
            pass
        return sym, None

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(basket)))) as ex:
        for sym, ser in ex.map(_pull_close, basket):
            if ser is not None and len(ser) >= 20:
                series_map[sym] = ser

    prices_df = pd.DataFrame(series_map).sort_index().ffill().dropna()
    if prices_df.empty or len(prices_df.columns) < 2 or len(prices_df) < 20:
        return None

    rets = prices_df.pct_change().dropna()
    mean_rets = (rets.mean() * 252.0).values.astype(np.float64)
    cov_mat = (rets.cov() * 252.0).values.astype(np.float64)
    actual_tickers = list(prices_df.columns)
    latest_prices = prices_df.iloc[-1].to_dict()
    n_assets = len(actual_tickers)

    # C++17 OpenMP 50,000-trial concentration-capped Markowitz frontier (~3 ms!)
    if run_markowitz_fast is not None:
        port_rets, port_vols, port_sharpes, w_sharpe, w_minvol, mk_lbl, _ = run_markowitz_fast(
            mean_rets, cov_mat, n_portfolios=n_trials_val, rf_rate=rf_rate_val, max_weight_cap=max_w_cap_val, seed=42
        )
    else:
        rng = np.random.default_rng(42)
        cap = max(max_w_cap_val, (1.0 / n_assets) + 0.01)
        w_mat = rng.dirichlet(np.ones(n_assets), size=n_trials_val)
        if cap < 0.999:
            for _ in range(6):
                w_mat = np.minimum(w_mat, cap)
                w_mat /= w_mat.sum(axis=1, keepdims=True)
        port_rets = w_mat @ mean_rets
        port_vols = np.sqrt(np.einsum("ij,jk,ik->i", w_mat, cov_mat, w_mat))
        port_sharpes = (port_rets - rf_rate_val) / (port_vols + 1e-8)
        w_sharpe = w_mat[int(np.argmax(port_sharpes))]
        w_minvol = w_mat[int(np.argmin(port_vols))]
        mk_lbl = "NumPy Fallback"

    # Institutional Baselines: Risk Parity (Inverse-Vol) & Equal Weight (1/N)
    asset_vols = np.sqrt(np.diag(cov_mat))
    w_rp = 1.0 / (asset_vols + 1e-8)
    w_rp /= w_rp.sum()
    w_eq = np.ones(n_assets, dtype=np.float64) / n_assets

    weights_dict = {
        "Max Sharpe (Tangency)": w_sharpe,
        "Min Variance": w_minvol,
        "Risk Parity (Inv-Vol)": w_rp,
        "Equal Weight (1/N)": w_eq,
    }

    # Compute exact backtest metrics & 2Y cumulative equity curves for all 4 strategies
    strat_rows = []
    eq_curves = {}
    dd_curves = {}
    rc_map = {}

    for s_name, w in weights_dict.items():
        r_ann = float(w @ mean_rets)
        v_ann = float(np.sqrt(w @ cov_mat @ w))
        sh = (r_ann - rf_rate_val) / (v_ann + 1e-8)
        # Diversification Ratio = weighted avg asset vol / portfolio vol (>1 = diversification benefit)
        div_ratio = float((w @ asset_vols) / (v_ann + 1e-8))

        p_daily = rets.values @ w
        cum = np.cumprod(1.0 + p_daily)
        dd = ((cum / np.maximum.accumulate(cum)) - 1.0) * 100.0
        max_dd = float(np.min(dd))
        down = p_daily[p_daily < 0]
        down_v = float(np.std(down) * np.sqrt(252.0)) if len(down) > 2 else v_ann
        sortino = (r_ann - rf_rate_val) / (down_v + 1e-8)
        var95_d = float(np.percentile(p_daily, 5) * 100.0)

        # Marginal Risk Contribution %
        mrc = (cov_mat @ w) / (v_ann + 1e-8)
        rc_pct = (w * mrc) / (v_ann + 1e-8) * 100.0

        eq_curves[s_name] = cum * 100.0
        dd_curves[s_name] = dd
        rc_map[s_name] = rc_pct
        strat_rows.append(
            {
                "Strategy": s_name,
                "Exp. Return (%)": round(r_ann * 100.0, 2),
                "Volatility (%)": round(v_ann * 100.0, 2),
                "Sharpe": round(sh, 2),
                "Sortino": round(sortino, 2),
                "Max DD (%)": round(max_dd, 2),
                "1D 95% VaR (%)": round(var95_d, 2),
                "Div. Ratio": round(div_ratio, 2),
            }
        )

    # Subsample frontier scatter to 3,500 points inside cache for instant browser WebGL rendering
    idx_sub = np.linspace(0, len(port_rets) - 1, min(3500, len(port_rets)), dtype=int)

    return {
        "mk_lbl": mk_lbl,
        "n_trials": n_trials_val,
        "tickers": actual_tickers,
        "latest_prices": latest_prices,
        "dates": rets.index,
        "corr": rets.corr(),
        "weights": weights_dict,
        "rc_map": rc_map,
        "strat_df": pd.DataFrame(strat_rows),
        "eq_curves": eq_curves,
        "dd_curves": dd_curves,
        "ef_vols": port_vols[idx_sub] * 100.0,
        "ef_rets": port_rets[idx_sub] * 100.0,
        "ef_sharpes": port_sharpes[idx_sub],
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


with tab_port_opt:
    t_p0 = time.perf_counter()
    st.markdown("### 📊 C++17 OPENMP WALL STREET PORTFOLIO OPTIMIZER & CAPITAL ALLOCATOR")

    expanded_universe = list(dict.fromkeys(nse_symbols + ["^NSEI", "^NSEBANK", "^CNXIT", "^CNXAUTO", "GC=F", "SI=F", "CL=F"]))
    presets_port = {
        "Core India + Gold Hedge": ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "^NSEI", "GC=F"],
        "NIFTY Blue-Chip Leaders": ["RELIANCE.NS", "TCS.NS", "ICICIBANK.NS", "BHARTIARTL.NS", "LT.NS", "SUNPHARMA.NS"],
        "Banking & IT Barbell": ["HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "TCS.NS", "INFY.NS", "HCLTECH.NS"],
        "All-Weather Multi-Asset": ["^NSEI", "^NSEBANK", "GC=F", "SI=F", "CL=F"],
        "Custom Basket": [],
    }

    p_top1, p_top2, p_top3 = st.columns([0.42, 0.32, 0.26])
    with p_top1:
        preset_choice = st.selectbox("> PORTFOLIO PRESET", list(presets_port.keys()), key="port_preset_v2")
    with p_top2:
        auto_port = st.toggle("⚡ ZERO-LATENCY AUTO-OPTIMIZE (C++17)", value=True, key="port_auto_v2")
    with p_top3:
        st.markdown("<br>", unsafe_allow_html=True)
        force_port = st.button("↻ FORCE RE-OPTIMIZE", type="primary", key="port_force_v2")

    if force_port:
        _run_wallstreet_portfolio_cached.clear()

    default_b = [t for t in presets_port[preset_choice] if t in expanded_universe]
    if len(default_b) < 2:
        default_b = [t for t in ["RELIANCE.NS", "TCS.NS", "^NSEI", "GC=F"] if t in expanded_universe] or expanded_universe[:4]

    c_p1, c_p2, c_p3, c_p4 = st.columns([0.44, 0.18, 0.18, 0.20])
    with c_p1:
        selected_basket = st.multiselect("> PORTFOLIO ASSETS (min 2)", expanded_universe, default=default_b, key=f"port_bask_{preset_choice}")
    with c_p2:
        rf_rate = st.number_input("> RISK-FREE (%)", min_value=0.0, max_value=15.0, value=6.5, step=0.25, key="port_rf_v2") / 100.0
    with c_p3:
        max_w_cap = st.slider("> MAX ASSET CAP (%)", min_value=20, max_value=100, value=45, step=5, key="port_cap_v2") / 100.0
    with c_p4:
        port_capital = st.number_input("> TOTAL CAPITAL", min_value=10000.0, value=1000000.0, step=50000.0, key="port_cap_amt")

    if len(selected_basket) < 2:
        st.warning("Please select at least 2 assets for portfolio optimization.")
    elif auto_port or force_port:
        n_trials_cfg = 50000 if CPP_ENABLED else 15000
        res_p = _run_wallstreet_portfolio_cached(tuple(selected_basket), float(rf_rate), float(max_w_cap), n_trials_cfg)
        if res_p is None:
            st.error("Failed to align sufficient historical pricing data for the selected basket.")
        else:
            ui_ms_p = (time.perf_counter() - t_p0) * 1000.0
            strat_df = res_p["strat_df"]
            best_row = strat_df.iloc[0]  # Max Sharpe
            mv_row = strat_df.iloc[1]    # Min Variance

            # Dynamic Portfolio Manager Verdict Banner
            st.markdown(
                f"""
                <div style="background:linear-gradient(90deg, rgba(0,255,102,0.08) 0%, #05060c 100%);
                            border:1px solid #1a1a2e; border-left:4px solid #00FF66; padding:14px 18px; margin:8px 0 14px 0;">
                    <div style="font-size:0.78rem; font-weight:800; color:#00FF66; letter-spacing:1px; margin-bottom:5px;">
                        🏛️ PORTFOLIO DESK VERDICT — {len(res_p['tickers'])} ASSETS OPTIMIZED ({res_p['n_trials']:,} FRONTIER TRIALS)
                    </div>
                    <div style="font-size:0.84rem; color:#D8DCE8; line-height:1.6;">
                        <b>Max Sharpe (Tangency)</b> achieves <b>{best_row['Exp. Return (%)']:.2f}%</b> annualized return at
                        <b>{best_row['Volatility (%)']:.2f}%</b> vol (<b>Sharpe {best_row['Sharpe']:.2f}</b>, Max DD <b>{best_row['Max DD (%)']:.2f}%</b>,
                        Diversification Ratio <b>{best_row['Div. Ratio']:.2f}x</b>). For capital preservation,
                        <b>Min Variance</b> trims volatility to <b>{mv_row['Volatility (%)']:.2f}%</b> with 1D 95% VaR of <b>{mv_row['1D 95% VaR (%)']:.2f}%</b>.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.caption(
                f"⚡ Total Latency: **{ui_ms_p:.1f} ms** | Frontier Kernel: **{res_p['mk_lbl']}** | "
                f"Portfolios: **{res_p['n_trials']:,}** | Single-Asset Cap: **{max_w_cap*100:.0f}%**"
            )

            # 4-Strategy Institutional Comparison Matrix
            st.markdown("#### 🏆 4-STRATEGY INSTITUTIONAL BENCHMARK COMPARISON")
            st.dataframe(strat_df, use_container_width=True, hide_index=True)

            # Interactive Strategy Selector for Capital Allocation & Pie Charts (0 ms!)
            active_strat = st.radio(
                "> ACTIVE STRATEGY FOR CAPITAL ALLOCATION, PIE CHARTS & ORDER TICKET",
                list(res_p["weights"].keys()),
                horizontal=True,
                key="port_active_strat_v2",
            )
            w_sel = res_p["weights"][active_strat]
            rc_sel = res_p["rc_map"][active_strat]

            # Build Exact Share-Order Allocation Ticket
            order_rows = []
            for tk_i, w_i, rc_i in zip(res_p["tickers"], w_sel, rc_sel):
                px_i = float(res_p["latest_prices"].get(tk_i, 0.0))
                alloc_amt = port_capital * float(w_i)
                shares_i = int(alloc_amt // px_i) if px_i > 0 else 0
                order_rows.append(
                    {
                        "Asset": tk_i,
                        "Weight (%)": round(float(w_i) * 100.0, 2),
                        "Risk Contrib (%)": round(float(rc_i), 2),
                        "Last Price": round(px_i, 2),
                        "Capital Allocation": round(alloc_amt, 2),
                        "Est. Shares": shares_i,
                    }
                )
            df_orders = pd.DataFrame(order_rows).sort_values("Weight (%)", ascending=False).reset_index(drop=True)

            # Row 1 Visuals: Capital Weight Pie + Risk Contribution Pie + Order Ticket Table
            pie1, pie2 = st.columns(2)
            with pie1:
                fig_wp = go.Figure(
                    go.Pie(
                        labels=df_orders["Asset"],
                        values=df_orders["Weight (%)"],
                        hole=0.48,
                        textinfo="label+percent",
                        marker=dict(colors=["#00FF66", "#00F0FF", "#FFB000", "#A855F7", "#FF3366", "#38BDF8", "#22C55E"]),
                    )
                )
                fig_wp.update_layout(
                    template="plotly_dark", plot_bgcolor="#020204", paper_bgcolor="#020204",
                    height=330, title=f"Capital Weight Allocation — {active_strat}", showlegend=False, margin=dict(l=10, r=10, t=40, b=10),
                )
                st.plotly_chart(fig_wp, use_container_width=True)

            with pie2:
                fig_rc = go.Figure(
                    go.Pie(
                        labels=df_orders["Asset"],
                        values=np.maximum(0.0, df_orders["Risk Contrib (%)"]),
                        hole=0.48,
                        textinfo="label+percent",
                        marker=dict(colors=["#FF3366", "#FFB000", "#00F0FF", "#A855F7", "#00FF66", "#38BDF8", "#F472B6"]),
                    )
                )
                fig_rc.update_layout(
                    template="plotly_dark", plot_bgcolor="#020204", paper_bgcolor="#020204",
                    height=330, title=f"True Risk Budget Contribution — {active_strat}", showlegend=False, margin=dict(l=10, r=10, t=40, b=10),
                )
                st.plotly_chart(fig_rc, use_container_width=True)

            st.markdown(f"#### 🎯 EXACT CAPITAL ALLOCATION & ORDER TICKET ({active_strat} — Capital: {port_capital:,.0f})")
            st.dataframe(
                df_orders,
                column_config={
                    "Weight (%)": st.column_config.ProgressColumn("Weight %", min_value=0, max_value=100, format="%.2f%%"),
                    "Risk Contrib (%)": st.column_config.ProgressColumn("Risk %", min_value=0, max_value=100, format="%.2f%%"),
                },
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "📥 EXPORT PORTFOLIO ORDER BASKET (.CSV)",
                df_orders.to_csv(index=False).encode("utf-8"),
                f"Quantrix_Portfolio_{active_strat.split(' ')[0]}.csv",
                "text/csv",
                key="port_dl_csv_v2",
            )

            # Row 2 Visuals: C++17 Efficient Frontier (WebGL) + Correlation Heatmap
            col_ef, col_corr = st.columns([0.58, 0.42])
            with col_ef:
                fig_ef = go.Figure()
                fig_ef.add_trace(
                    go.Scattergl(
                        x=res_p["ef_vols"],
                        y=res_p["ef_rets"],
                        mode="markers",
                        marker=dict(color=res_p["ef_sharpes"], colorscale="Viridis", showscale=True, size=4, opacity=0.72),
                        name="Simulated Frontier",
                    )
                )
                marker_styles = {
                    "Max Sharpe (Tangency)": ("#00FF66", "star", 15),
                    "Min Variance": ("#00F0FF", "diamond", 12),
                    "Risk Parity (Inv-Vol)": ("#FFB000", "square", 11),
                    "Equal Weight (1/N)": ("#A855F7", "circle", 10),
                }
                for _, sr in strat_df.iterrows():
                    sn = sr["Strategy"]
                    mc, ms, mz = marker_styles[sn]
                    fig_ef.add_trace(
                        go.Scatter(
                            x=[sr["Volatility (%)"]],
                            y=[sr["Exp. Return (%)"]],
                            mode="markers+text",
                            marker=dict(color=mc, size=mz, symbol=ms, line=dict(width=1, color="#FFFFFF")),
                            text=[sn.split(" (")[0]],
                            textposition="top center",
                            name=sn,
                        )
                    )
                fig_ef.update_layout(
                    template="plotly_dark", plot_bgcolor="#020204", paper_bgcolor="#020204",
                    height=430, title="C++17 OpenMP Efficient Frontier (All 4 Strategies)",
                    xaxis_title="Annualized Volatility (%)", yaxis_title="Expected Annual Return (%)",
                    legend=dict(orientation="h", y=1.12), margin=dict(l=10, r=10, t=42, b=10),
                )
                st.plotly_chart(fig_ef, use_container_width=True)

            with col_corr:
                corr = res_p["corr"]
                fig_corr = go.Figure(
                    go.Heatmap(
                        z=corr.values,
                        x=res_p["tickers"],
                        y=res_p["tickers"],
                        colorscale="RdBu",
                        zmin=-1,
                        zmax=1,
                        text=np.round(corr.values, 2),
                        texttemplate="%{text}",
                    )
                )
                fig_corr.update_layout(
                    template="plotly_dark", plot_bgcolor="#020204", paper_bgcolor="#020204",
                    height=430, title="Asset Return Correlation Matrix", margin=dict(l=10, r=10, t=42, b=10),
                )
                st.plotly_chart(fig_corr, use_container_width=True)

            # Row 3 Visual: 2-Year Historical Equity Curve Backtest (All 4 Strategies)
            fig_eq = go.Figure()
            eq_colors = {
                "Max Sharpe (Tangency)": "#00FF66",
                "Min Variance": "#00F0FF",
                "Risk Parity (Inv-Vol)": "#FFB000",
                "Equal Weight (1/N)": "#A855F7",
            }
            for s_nm, eq_arr in res_p["eq_curves"].items():
                fig_eq.add_trace(
                    go.Scattergl(
                        x=res_p["dates"],
                        y=(eq_arr / 100.0) * port_capital,
                        mode="lines",
                        line=dict(color=eq_colors[s_nm], width=2.4 if s_nm == active_strat else 1.5),
                        name=s_nm,
                    )
                )
            fig_eq.update_layout(
                template="plotly_dark", plot_bgcolor="#020204", paper_bgcolor="#020204",
                height=370, title=f"2-Year Historical Portfolio Growth Backtest (Starting Capital: {port_capital:,.0f})",
                xaxis_title="Date", yaxis_title="Portfolio Value",
                legend=dict(orientation="h", y=1.10), margin=dict(l=10, r=10, t=42, b=10),
            )
            st.plotly_chart(fig_eq, use_container_width=True)

            with st.expander("📖 HOW TO READ THIS WALL STREET PORTFOLIO ENGINE", expanded=False):
                st.markdown(
                    """
- **Max Sharpe (Tangency) vs. Min Variance:** **Max Sharpe** maximizes return per unit of risk above the risk-free rate; **Min Variance** minimizes total portfolio volatility regardless of expected return.
- **Weight % vs. Risk Contribution % (Two Pie Charts):** A 30% allocation to a high-volatility stock can secretly drive 60%+ of your portfolio's risk. Comparing the **Capital Weight Pie** against the **Risk Budget Pie** reveals hidden risk concentration; **Risk Parity** balances risk contribution more evenly across assets.
- **Diversification Ratio (`> 1.0x`):** Ratio of weighted average individual asset volatilities to actual combined portfolio volatility. Higher values prove stronger correlation hedging (e.g., combining Indian equities with Gold `GC=F`).
- **Concentration Cap (`MAX ASSET CAP %`):** Prevents Markowitz optimization from putting 90% into a single past winner by enforcing a hard ceiling per asset inside the C++17 OpenMP Dirichlet sampler.
                    """
                )