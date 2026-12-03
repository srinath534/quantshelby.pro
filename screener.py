from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

from data_fetcher import fetch_nse_data
from indicators import add_technical_indicators
from ml_model import QuantModel

try:
    from nse_feed import NSEDirectClient
except Exception:
    NSEDirectClient = None

_NSE_CLIENT = NSEDirectClient(timeout=6) if NSEDirectClient is not None else None


def _scan_single_ticker(tk: str, scan_period: str, interval: str, horizon: int) -> dict | None:
    """Evaluate a single ticker with an isolated QuantModel ensemble + volume anomaly telemetry."""
    try:
        raw = fetch_nse_data(tk, period=scan_period, interval=interval)
        if raw is None or len(raw) < (horizon + 35):
            return None

        df_ind = add_technical_indicators(raw)
        if df_ind is None or df_ind.empty:
            return None

        close_ser = pd.to_numeric(df_ind["Close"].squeeze(), errors="coerce").dropna()
        if close_ser.empty:
            return None
        cp = float(close_ser.iloc[-1])

        # Upgrade LTP with direct NSE live quote when available
        if _NSE_CLIENT is not None and tk.endswith(".NS"):
            try:
                q = _NSE_CLIENT.get_equity_quote(tk)
                if q and q.get("ltp", 0) > 0:
                    cp = float(q["ltp"])
            except Exception:
                pass

        quant = QuantModel()
        mae, r2, dir_acc, _ = quant.train_and_evaluate(df_ind, horizon=horizon)
        latest_row = df_ind.iloc[-1]
        pred = quant.predict_next_period(latest_row, cp, horizon=horizon)

        risk = abs(cp - float(pred["stop_loss"]))
        reward = abs(float(pred["take_profit"]) - cp)
        rr = (reward / risk) if risk > 0 else 0.0

        vol_ratio = float(latest_row.get("Vol_Ratio", 1.0))
        rsi_val = float(latest_row.get("RSI", 50.0))
        adx_val = float(latest_row.get("ADX_14", 20.0))
        win_pct = float(dir_acc * 100.0 if dir_acc <= 1.0 else dir_acc)
        move_pct = float(pred["expected_move_pct"])
        conf_pct = float(pred["ai_confidence"])

        if vol_ratio >= 2.2:
            vol_flag = "BLOCK SPIKE 🔥"
        elif vol_ratio >= 1.5:
            vol_flag = "ELEVATED ⚡"
        else:
            vol_flag = "NORMAL"

        # Composite Asymmetric Setup Score (0-100)
        move_pts = min(30.0, abs(move_pct) * 3.5)
        conf_pts = (conf_pct / 100.0) * 25.0
        rr_pts = min(20.0, rr * 10.0)
        win_pts = (win_pct / 100.0) * 15.0
        vol_pts = min(10.0, vol_ratio * 4.0)
        setup_score = round(move_pts + conf_pts + rr_pts + win_pts + vol_pts, 1)

        if np.isnan(setup_score):
            return None

        return {
            "Ticker": tk,
            "LTP": round(cp, 2),
            "Target": round(float(pred["predicted_close"]), 2),
            "Expected_Move_%": round(move_pct, 2),
            "Signal": pred["signal"],
            "Confidence_%": round(conf_pct, 1),
            "OOS_Win_%": round(win_pct, 1),
            "Risk_Reward": round(rr, 2),
            "Take_Profit": round(float(pred["take_profit"]), 2),
            "Stop_Loss": round(float(pred["stop_loss"]), 2),
            "RSI": round(rsi_val, 1),
            "ADX_14": round(adx_val, 1),
            "Vol_Ratio": round(vol_ratio, 2),
            "Volume_Flow": vol_flag,
            "Setup_Score": setup_score,
        }
    except Exception:
        return None


def run_batch_screener(
    tickers, period: str = "1y", interval: str = "1d", horizon: int = 5, max_scan: int = 20
) -> pd.DataFrame:
    """
    Parallel multi-threaded institutional screener.
    Scores and ranks liquid tickers by asymmetric Risk/Reward, 3-model ensemble conviction,
    OOS win rate, and abnormal volume flow.
    """
    scan_list = list(tickers)[:max_scan]
    if not scan_list:
        return pd.DataFrame()

    scan_period = "max" if horizon >= 126 else period
    results = []

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [
            executor.submit(_scan_single_ticker, tk, scan_period, interval, horizon)
            for tk in scan_list
        ]
        for fut in as_completed(futures):
            row = fut.result()
            if row is not None:
                results.append(row)

    if not results:
        return pd.DataFrame()

    return (
        pd.DataFrame(results)
        .sort_values(by="Setup_Score", ascending=False)
        .reset_index(drop=True)
    )