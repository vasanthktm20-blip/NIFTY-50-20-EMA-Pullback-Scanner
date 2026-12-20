import json
import os
import subprocess
import time
from datetime import timedelta
from pathlib import Path
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

from config import SETTINGS
from dhan_client import load_universe
from strategy import find_day_trade, net_pnl

load_dotenv()

IST = "Asia/Kolkata"
SCAN_START = "10:00"
SCAN_END = "13:05"
EOD_SQUARE_OFF = "15:20"
PORTFOLIO_FILE = Path("portfolio.json")


def send_telegram(message: str):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": message, "parse_mode": "HTML"},
            timeout=15,
        )
    except Exception as exc:
        print(f"[Telegram error]: {exc}")


def load_portfolio() -> dict:
    if PORTFOLIO_FILE.exists():
        return json.loads(PORTFOLIO_FILE.read_text(encoding="utf-8"))
    return {
        "starting_capital": float(SETTINGS.capital),
        "cash": float(SETTINGS.capital),
        "last_updated": "",
        "status": "IDLE",
        "nifty_regime": "Unknown",
        "open_position": None,
        "orders": [],
        "closed_trades": [],
    }


def save_and_push_portfolio(portfolio: dict, commit_msg: str = "Update paper portfolio"):
    portfolio["last_updated"] = pd.Timestamp.now(tz=IST).strftime("%Y-%m-%d %H:%M:%S IST")
    PORTFOLIO_FILE.write_text(json.dumps(portfolio, indent=2), encoding="utf-8")
    if os.getenv("GITHUB_ACTIONS") == "true":
        try:
            subprocess.run(["git", "add", str(PORTFOLIO_FILE)], check=False)
            subprocess.run(["git", "commit", "-m", commit_msg], check=False)
            subprocess.run(["git", "push"], check=False)
        except Exception as exc:
            print(f"[Git push skipped]: {exc}")


def _clean_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    ts_col = "Datetime" if "Datetime" in df.columns else "Date"
    df = df.rename(columns={
        ts_col: "timestamp", "Open": "open", "High": "high",
        "Low": "low", "Close": "close", "Volume": "volume",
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
    ema_map = {}
    for item in universe:
        sym = item["symbol"]
        try:
            raw = yf.download(f"{sym}.NS", period="3mo", interval="1d", progress=False, auto_adjust=False)
            df = _clean_yf_df(raw)
            if df.empty:
                continue
            df = df[df["timestamp"].dt.date < today_date]
            if len(df) >= 20:
                ema_map[sym] = float(df["close"].ewm(span=20, min_periods=20, adjust=False).mean().iloc[-1])
        except Exception:
            pass
    return ema_map


def get_nifty_regime() -> str:
    try:
        raw = yf.download("^NSEI", period="1d", interval="5m", progress=False, auto_adjust=False)
        df = _clean_yf_df(raw)
        if df.empty:
            return "Unknown"
        chg = 100.0 * (float(df.iloc[-1]["close"]) - float(df.iloc[0]["open"])) / float(df.iloc[0]["open"])
        return f"{'GREEN' if chg >= 0 else 'RED'} ({chg:+.2f}%)"
    except Exception:
        return "Unknown"


def fetch_today_5m(symbol: str, today_date, bucket_start: pd.Timestamp | None = None) -> pd.DataFrame:
    raw = yf.download(f"{symbol}.NS", period="1d", interval="5m", progress=False, auto_adjust=False)
    df = _clean_yf_df(raw)
    if df.empty:
        return df
    df = df[df["timestamp"].dt.date == today_date]
    if bucket_start is not None:
        df = df[df["timestamp"] < bucket_start]
    return df.reset_index(drop=True)


def seconds_until_next_5min_close(now_ist: pd.Timestamp) -> float:
    next_min = ((now_ist.minute // 5) + 1) * 5
    if next_min == 60:
        target = now_ist.replace(minute=0, second=15, microsecond=0) + timedelta(hours=1)
    else:
        target = now_ist.replace(minute=next_min, second=15, microsecond=0)
    return max(1.0, (target - now_ist).total_seconds())


def monitor_open_position(portfolio: dict, today_date):
    """Tracks live 5-min candles until SL, 2.5R Target, or 15:20 IST EOD square-off."""
    pos = portfolio["open_position"]
    sym = pos["symbol"]
    print(f"Monitoring open position: {sym} (Entry ₹{pos['entry']:.2f}, SL ₹{pos['stop']:.2f}, Target ₹{pos['target']:.2f})")

    while True:
        now_ist = pd.Timestamp.now(tz=IST)
        hhmm = now_ist.strftime("%H:%M")
        df = fetch_today_5m(sym, today_date)

        exit_price = None
        exit_reason = None

        if not df.empty:
            last = df.iloc[-1]
            ltp = float(last["close"])
            pos["ltp"] = ltp
            pos["unrealized_pnl"] = round((ltp - pos["entry"]) * pos["qty"], 2)
            portfolio["nifty_regime"] = get_nifty_regime()

            # Check SL first (pessimistic), then Target, then EOD
            if float(last["low"]) <= pos["stop"]:
                exit_price = pos["stop"]
                exit_reason = "SL"
            elif float(last["high"]) >= pos["target"]:
                exit_price = pos["target"]
                exit_reason = "TARGET"
            elif hhmm >= EOD_SQUARE_OFF:
                exit_price = ltp
                exit_reason = "EOD"

        elif hhmm >= EOD_SQUARE_OFF:
            exit_price = pos.get("ltp", pos["entry"])
            exit_reason = "EOD"

        if exit_reason is not None:
            gross, net, costs = net_pnl(pos, exit_price)
            exit_time = now_ist.strftime("%Y-%m-%d %H:%M:%S IST")

            portfolio["cash"] = round(portfolio["cash"] + (pos["entry"] * pos["qty"]) + net, 2)
            portfolio["orders"].insert(0, {
                "time": exit_time,
                "symbol": sym,
                "side": "SELL",
                "qty": pos["qty"],
                "price": round(exit_price, 2),
                "tag": exit_reason,
                "status": "EXECUTED",
            })
            portfolio["closed_trades"].insert(0, {
                "date": pos["date"],
                "symbol": sym,
                "qty": pos["qty"],
                "entry": round(pos["entry"], 2),
                "exit": round(exit_price, 2),
                "exit_reason": exit_reason,
                "gross_pnl": round(gross, 2),
                "dhan_charges": round(costs, 2),
                "net_pnl": round(net, 2),
            })
            portfolio["open_position"] = None
            portfolio["status"] = f"CLOSED ({exit_reason})"
            save_and_push_portfolio(portfolio, f"Exit {sym} ({exit_reason})")

            emoji = "✅" if net > 0 else "❌"
            send_telegram(
                f"{emoji} <b>PAPER EXIT: {sym} ({exit_reason})</b>\n"
                f"<b>Entry:</b> ₹{pos['entry']:.2f} → <b>Exit:</b> ₹{exit_price:.2f}\n"
                f"<b>Gross P&L:</b> ₹{gross:+.2f} | <b>Dhan Charges:</b> ₹{costs:.2f}\n"
                f"<b>Net P&L:</b> ₹{net:+.2f}\n"
                f"<b>New Balance:</b> ₹{portfolio['cash']:.2f}"
            )
            break

        # Update dashboard with live LTP & unrealized P&L every 5 minutes
        save_and_push_portfolio(portfolio, f"Live mark {sym} @ {pos['ltp']:.2f}")
        time.sleep(seconds_until_next_5min_close(pd.Timestamp.now(tz=IST)))


def main():
    universe = load_universe()
    now_ist = pd.Timestamp.now(tz=IST)
    today_date = now_ist.date()
    today_str = today_date.isoformat()

    portfolio = load_portfolio()
    portfolio["status"] = "SCANNING"
    portfolio["nifty_regime"] = get_nifty_regime()
    save_and_push_portfolio(portfolio, f"Start scanner {today_str}")

    ema_map = compute_daily_ema20_map(universe, today_date)
    send_telegram(
        f"🤖 <b>Cloud Paper-Trader Started ({today_str})</b>\n"
        f"Capital: ₹{portfolio['cash']:.2f} | Symbols: {len(ema_map)}"
    )

    while True:
        now_ist = pd.Timestamp.now(tz=IST)
        hhmm = now_ist.strftime("%H:%M")

        if hhmm > SCAN_END:
            portfolio["status"] = "NO SETUP TODAY"
            save_and_push_portfolio(portfolio, f"No setup {today_str}")
            send_telegram(f"⏹ <b>Scanner Finished ({today_str})</b>\nNo A+ setup triggered today.")
            break

        if hhmm < SCAN_START:
            time.sleep(seconds_until_next_5min_close(now_ist))
            continue

        bucket_start = now_ist.floor("5min")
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
            except Exception:
                pass

        if signals:
            signals.sort(key=lambda x: (x["signal_time"], -x["wick_pct"], x["symbol"]))
            best = signals[0]
            best["ltp"] = best["entry"]
            best["unrealized_pnl"] = 0.0

            portfolio["cash"] = round(portfolio["cash"] - best["capital_used"], 2)
            portfolio["open_position"] = best
            portfolio["status"] = f"IN POSITION ({best['symbol']})"
            portfolio["nifty_regime"] = get_nifty_regime()
            portfolio["orders"].insert(0, {
                "time": now_ist.strftime("%Y-%m-%d %H:%M:%S IST"),
                "symbol": best["symbol"],
                "side": "BUY",
                "qty": best["qty"],
                "price": round(best["entry"], 2),
                "tag": "ENTRY",
                "status": "EXECUTED",
            })
            save_and_push_portfolio(portfolio, f"Entry {best['symbol']}")

            send_telegram(
                f"🟢 <b>PAPER BUY EXECUTED: {best['symbol']}</b>\n"
                f"<b>NIFTY 50:</b> {portfolio['nifty_regime']}\n"
                f"<b>Entry:</b> ₹{best['entry']:.2f} | <b>Qty:</b> {best['qty']}\n"
                f"<b>Stop-Loss:</b> ₹{best['stop']:.2f} | <b>Target:</b> ₹{best['target']:.2f}\n"
                f"<b>Risk:</b> ₹{best['planned_risk']:.2f}"
            )
            monitor_open_position(portfolio, today_date)
            break

        time.sleep(seconds_until_next_5min_close(pd.Timestamp.now(tz=IST)))


if __name__ == "__main__":
    main()
