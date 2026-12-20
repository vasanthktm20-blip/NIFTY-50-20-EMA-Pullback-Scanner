import math
import pandas as pd
from config import SETTINGS

# --- Ultra-Selective 20 EMA Pullback (Long-Only, Refined) ---
ENTRY_START = "10:00"        # Skip 09:15-10:00 opening chop
ENTRY_CUTOFF = "13:00"       # Leave enough time for continuation before EOD
MIN_TREND_MOVE_PCT = 2.50    # Strong momentum day: >= 2.5% above day's open
MAX_TREND_MOVE_PCT = 4.00    # Skip exhausted 4%+ runners
MAX_STOCK_PRICE = 999999.0   # Remove the Rs 1,500 cap so BSE/TRENT/ADANIENT/TCS stay in
EMA_PERIOD = 20
VOL_MULTIPLIER = 1.30        # Bounce candle volume >= 1.3x prior 3-bar average
MIN_STOP_PCT = 0.25          # Avoid tiny stops that get wicked out
MAX_STOP_PCT = 1.00          # Avoid oversized stops
TARGET_R = 2.5               # 1:2.5 Risk-to-Reward


def add_session_vwap(day: pd.DataFrame) -> pd.DataFrame:
    day = day.copy()
    typical = (day["high"] + day["low"] + day["close"]) / 3.0
    vol = day["volume"].fillna(0).clip(lower=0)
    cum_vol = vol.cumsum()
    day["vwap"] = (typical * vol).cumsum() / cum_vol.replace(0, float("nan"))
    return day


def add_ema(day: pd.DataFrame, period: int = EMA_PERIOD) -> pd.DataFrame:
    day = day.copy()
    day["ema"] = day["close"].ewm(span=period, adjust=False).mean()
    return day


def position_size(entry: float, stop: float, side: str):
    risk_per_share = (entry - stop) if side == "BUY" else (stop - entry)
    if risk_per_share <= 0 or entry <= 0:
        return 0, 0.0, 0.0
    by_risk = math.floor(SETTINGS.risk_per_trade / risk_per_share)
    by_cash = math.floor(
        SETTINGS.capital * SETTINGS.max_cash_utilisation / entry
    )
    qty = max(0, min(by_risk, by_cash))
    planned_risk = qty * risk_per_share
    deployed = qty * entry
    return qty, planned_risk, deployed


def find_day_trade(day: pd.DataFrame, symbol: str, tick_size: float, daily_ema20: float | None = None):
    """
    Ultra-Selective 20 EMA Pullback (Long-Only, Refined):
    - Stock price <= Rs 1,500 and opens above Daily 20 EMA.
    - Up between 2.5% and 4.0% from today's open (momentum without exhaustion).
    - Pulls back to touch 5-min 20 EMA above VWAP and prints a green
      bounce candle with >= 1.3x prior 3-bar average volume.
    """
    day = day.sort_values("timestamp").reset_index(drop=True)
    if len(day) < EMA_PERIOD + 2:
        return None

    day_open = float(day.iloc[0]["open"])
    if day_open <= 0 or day_open > MAX_STOCK_PRICE:
        return None
    if daily_ema20 is not None and day_open <= daily_ema20:
        return None  # Only trade stocks in a daily uptrend

    day = add_session_vwap(day)
    day = add_ema(day)

    for i in range(EMA_PERIOD, len(day)):
        bar = day.iloc[i]
        prev = day.iloc[i - 1]
        hhmm = bar.timestamp.strftime("%H:%M")

        if hhmm < ENTRY_START:
            continue
        if hhmm > ENTRY_CUTOFF:
            break

        close = float(bar.close)
        if close > MAX_STOCK_PRICE:
            continue

        open_p = float(bar.open)
        vwap = float(bar.vwap) if pd.notna(bar.vwap) else None
        ema = float(bar.ema) if pd.notna(bar.ema) else None
        if vwap is None or ema is None:
            continue

        move_from_open_pct = 100.0 * (close - day_open) / day_open
        if move_from_open_pct < MIN_TREND_MOVE_PCT or move_from_open_pct > MAX_TREND_MOVE_PCT:
            continue

        # Must be aligned in an intraday uptrend and bounce off 20 EMA
        if not (
            close > ema > vwap
            and min(float(bar.low), float(prev.low)) <= ema * 1.001
            and close > open_p
        ):
            continue

        # Volume confirmation on the bounce candle
        prior_vol = day.iloc[i - 3: i]["volume"]
        avg_vol = float(prior_vol.mean())
        if avg_vol <= 0 or float(bar.volume) < VOL_MULTIPLIER * avg_vol:
            continue

        recent = day.iloc[i - 2: i + 1]
        swing_low = float(recent["low"].min())
        swing_high = float(recent["high"].max())

        entry = close
        stop = swing_low - tick_size
        risk_per_share = entry - stop
        stop_pct = 100.0 * risk_per_share / entry

        if stop_pct < MIN_STOP_PCT or stop_pct > MAX_STOP_PCT:
            continue

        qty, planned_risk, deployed = position_size(entry, stop, "BUY")
        if qty < 1:
            return None

        target = entry + TARGET_R * risk_per_share
        return {
            "date": bar.timestamp.date().isoformat(),
            "symbol": symbol,
            "side": "BUY",
            "signal_time": bar.timestamp.isoformat(),
            "entry": entry,
            "stop": float(stop),
            "target": float(target),
            "qty": int(qty),
            "planned_risk": float(planned_risk),
            "capital_used": float(deployed),
            "wick_pct": float(move_from_open_pct),
            "first_high": swing_high,
            "first_low": swing_low,
            "breakout_vwap": vwap,
            "entry_index": int(i),
        }
    return None


def simulate_exit(day: pd.DataFrame, trade: dict):
    """Pessimistic bar simulation: if SL and target touch in same bar, SL wins."""
    future = day[day["timestamp"] > pd.Timestamp(trade["signal_time"])].sort_values("timestamp")
    side = trade["side"]
    for _, bar in future.iterrows():
        if side == "BUY":
            sl_hit = float(bar.low) <= trade["stop"]
            tp_hit = float(bar.high) >= trade["target"]
        else:
            sl_hit = float(bar.high) >= trade["stop"]
            tp_hit = float(bar.low) <= trade["target"]

        if sl_hit:
            return trade["stop"], bar.timestamp, "SL"
        if tp_hit:
            return trade["target"], bar.timestamp, "TARGET"

    last = day.sort_values("timestamp").iloc[-1]
    return float(last.close), last.timestamp, "EOD"


def net_pnl(trade: dict, exit_price: float):
    """Exact Dhan NSE Equity Intraday charges (0.03% or Rs 20/order + statutory)."""
    qty = trade["qty"]
    entry = float(trade["entry"])
    exit_p = float(exit_price)

    if trade["side"] == "BUY":
        buy_val = entry * qty
        sell_val = exit_p * qty
        gross = sell_val - buy_val
    else:
        sell_val = entry * qty
        buy_val = exit_p * qty
        gross = sell_val - buy_val

    turnover = buy_val + sell_val
    brokerage = min(20.0, buy_val * 0.0003) + min(20.0, sell_val * 0.0003)
    stt = round(sell_val * 0.00025)            # 0.025% on sell side, rounded to nearest rupee
    nse_txn = turnover * 0.0000307             # 0.00307% NSE transaction charge
    sebi = turnover * 0.000001                 # Rs 10 per crore
    stamp = buy_val * 0.00003                  # 0.003% on buy side only
    gst = 0.18 * (brokerage + nse_txn + sebi)  # 18% GST on brokerage + exchange + SEBI

    costs = brokerage + stt + nse_txn + sebi + stamp + gst
    return gross, gross - costs, costs