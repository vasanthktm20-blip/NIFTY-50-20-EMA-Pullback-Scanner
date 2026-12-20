import os
import time
from datetime import timedelta
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

from config import REPORTS_DIR
from dhan_client import load_universe
from strategy import find_day_trade

load_dotenv()

IST = "Asia/Kolkata"
SCAN_START = "10:00"
SCAN_END = "13:05"


def send_telegram(message: str):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[Telegram skipped: missing token or chat_id]")
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": message, "parse_mode": "HTML"},
            timeout=15,
        )
        if resp.status_code != 200:
            print(f"[Telegram error {resp.status_code}]: {resp.text[:200]}")
    except Exception as exc:
        print(f"[Telegram exception]: {exc}")


def _clean_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    ts_col = "Datetime" if "Datetime" in df.columns else "Date"
    df = df.rename(columns={
        ts_col: "timestamp",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    })
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize(IST)
    else:
        df["timestamp"] = df["timestamp"].dt.tz_convert(IST)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["timestamp", "open", "high", "low", "close"]).sort_values("timestamp")


def compute_daily_ema20_map(universe: list, today_date) -> dict:
    """Fetches 3 months of daily candles from Yahoo Finance to compute prior-day Daily 20 EMA."""
    ema_map = {}
    for item in universe:
        sym = item["symbol"]
        try:
            raw = yf.download(f"{sym}.NS", period="3mo", interval="1d", progress=False, auto_adjust=False)
            df = _clean_yf_df(raw)
            if df.empty:
                continue
            df["session"] = df["timestamp"].dt.date
            df = df[df["session"] < today_date]
            if len(df) >= 20:
                ema_val = df["close"].ewm(span=20, min_periods=20, adjust=False).mean().iloc[-1]
                ema_map[sym] = float(ema_val)
        except Exception as exc:
            print(f"  Daily EMA error for {sym}: {exc}")
    return ema_map


def get_nifty_regime() -> str:
    """Checks whether NIFTY 50 index (^NSEI) is green or red today."""
    try:
        raw = yf.download("^NSEI", period="1d", interval="5m", progress=False, auto_adjust=False)
        df = _clean_yf_df(raw)
        if df.empty:
            return "Unknown"
        day_open = float(df.iloc[0]["open"])
        last_close = float(df.iloc[-1]["close"])
        chg_pct = 100.0 * (last_close - day_open) / day_open
        status = "🟢 GREEN" if chg_pct >= 0 else "🔴 RED"
        return f"{status} ({chg_pct:+.2f}%)"
    except Exception:
        return "Unknown"


def fetch_today_5m(symbol: str, today_date, bucket_start: pd.Timestamp) -> pd.DataFrame:
    raw = yf.download(f"{symbol}.NS", period="1d", interval="5m", progress=False, auto_adjust=False)
    df = _clean_yf_df(raw)
    if df.empty:
        return df
    df = df[(df["timestamp"].dt.date == today_date) & (df["timestamp"] < bucket_start)]
    return df.reset_index(drop=True)


def seconds_until_next_5min_close(now_ist: pd.Timestamp) -> float:
    next_min = ((now_ist.minute // 5) + 1) * 5
    if next_min == 60:
        target = now_ist.replace(minute=0, second=15, microsecond=0) + timedelta(hours=1)
    else:
        target = now_ist.replace(minute=next_min, second=15, microsecond=0)
    return max(1.0, (target - now_ist).total_seconds())


def format_alert(trade: dict, nifty_regime: str) -> str:
    return (
        f"<b>🟢 NIFTY 50 20-EMA PULLBACK (PAPER)</b>\n"
        f"<b>NIFTY 50 Regime:</b> {nifty_regime}\n"
        f"<b>Symbol:</b> {trade['symbol']} (BUY)\n"
        f"<b>Signal Time:</b> {trade['signal_time']}\n"
        f"<b>Entry:</b> ₹{trade['entry']:.2f}\n"
        f"<b>Stop-Loss:</b> ₹{trade['stop']:.2f}\n"
        f"<b>Target (2.5R):</b> ₹{trade['target']:.2f}\n"
        f"<b>Qty:</b> {trade['qty']} | <b>Risk:</b> ₹{trade['planned_risk']:.2f}\n"
        f"<b>Capital Used:</b> ₹{trade['capital_used']:.2f}\n"
        f"<b>Day Move:</b> +{trade['wick_pct']:.2f}%"
    )


def log_alert(trade: dict):
    REPORTS_DIR.mkdir(exist_ok=True)
    out_path = REPORTS_DIR / "live_alerts.csv"
    row = pd.DataFrame([trade])
    row.to_csv(out_path, mode="a", header=not out_path.exists(), index=False)


def main():
    universe = load_universe()
    now_ist = pd.Timestamp.now(tz=IST)
    today_date = now_ist.date()
    today_str = today_date.isoformat()

    print(f"[{now_ist.strftime('%H:%M:%S')}] Fetching Daily 20 EMA via Yahoo Finance...")
    ema_map = compute_daily_ema20_map(universe, today_date)
    print(f"Loaded Daily 20 EMA for {len(ema_map)}/{len(universe)} symbols.")

    send_telegram(
        f"🤖 <b>Cloud Scanner Started ({today_str})</b>\n"
        f"Strategy: Ultra-Selective 20 EMA Pullback (Long-Only)\n"
        f"Window: {SCAN_START}–{SCAN_END} IST | Symbols: {len(ema_map)}"
    )

    while True:
        now_ist = pd.Timestamp.now(tz=IST)
        hhmm = now_ist.strftime("%H:%M")

        if hhmm > SCAN_END:
            print(f"[{now_ist.strftime('%H:%M:%S')}] Past {SCAN_END} IST. No setup today. Exiting.")
            send_telegram(f"⏹ <b>Cloud Scanner Finished ({today_str})</b>\nNo A+ setup triggered today.")
            break

        if hhmm < SCAN_START:
            wait_s = seconds_until_next_5min_close(now_ist)
            print(f"[{now_ist.strftime('%H:%M:%S')}] Waiting for {SCAN_START} IST (sleeping {int(wait_s)}s)...")
            time.sleep(wait_s)
            continue

        bucket_start = now_ist.floor("5min")
        print(f"\n[{now_ist.strftime('%H:%M:%S')}] Scanning {len(universe)} stocks (bars < {bucket_start.strftime('%H:%M')})...")

        signals = []
        for item in universe:
            sym = item["symbol"]
            ema20 = ema_map.get(sym)
            if ema20 is None:
                continue
            try:
                day = fetch_today_5m(sym, today_date, bucket_start)
                if day.empty:
                    continue
                trade = find_day_trade(day, sym, float(item["tick_size"]), daily_ema20=ema20)
                if trade:
                    signals.append(trade)
            except Exception as exc:
                print(f"  Error scanning {sym}: {exc}")

        if signals:
            signals.sort(key=lambda x: (x["signal_time"], -x["wick_pct"], x["symbol"]))
            best = signals[0]
            nifty_regime = get_nifty_regime()
            msg = format_alert(best, nifty_regime)
            print("\n" + msg.replace("<b>", "").replace("</b>", ""))
            send_telegram(msg)
            log_alert(best)
            print("\nAlert sent and logged. Done for today.")
            break

        wait_s = seconds_until_next_5min_close(pd.Timestamp.now(tz=IST))
        print(f"No setup yet. Sleeping {int(wait_s)}s until next 5-min candle close...")
        time.sleep(wait_s)


if __name__ == "__main__":
    main()