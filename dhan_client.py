import os
import time
from datetime import date, timedelta
from urllib.parse import quote
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

UPSTOX_BASE = "https://api.upstox.com/v3"


class DhanClient:
    """Drop-in replacement using Upstox V3 free Historical & Intraday Candle APIs."""

    def __init__(self):
        self.token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
        if not self.token:
            raise RuntimeError("UPSTOX_ACCESS_TOKEN is missing. Add it to .env.")
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/json",
        })

    def _parse_candles(self, candles):
        if not candles:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
        frame = pd.DataFrame(
            candles,
            columns=["timestamp", "open", "high", "low", "close", "volume", "oi"],
        )[["timestamp", "open", "high", "low", "close", "volume"]]
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata")
        for col in ["open", "high", "low", "close", "volume"]:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        return frame.dropna(subset=["timestamp", "open", "high", "low", "close"])

    def _fetch_chunk(self, instrument_key: str, start_d: date, end_d: date, interval: str):
        encoded_key = quote(instrument_key, safe="")
        url = (
            f"{UPSTOX_BASE}/historical-candle/{encoded_key}/minutes/"
            f"{interval}/{end_d.isoformat()}/{start_d.isoformat()}"
        )
        response = self.session.get(url, timeout=30)
        if response.status_code != 200:
            raise RuntimeError(
                f"Upstox historical API HTTP {response.status_code}: {response.text[:500]}"
            )
        data = response.json()
        candles = data.get("data", {}).get("candles", [])
        return self._parse_candles(candles)

    def _fetch_today(self, instrument_key: str, interval: str):
        encoded_key = quote(instrument_key, safe="")
        url = f"{UPSTOX_BASE}/historical-candle/intraday/{encoded_key}/minutes/{interval}"
        response = self.session.get(url, timeout=30)
        if response.status_code != 200:
            raise RuntimeError(
                f"Upstox intraday API HTTP {response.status_code}: {response.text[:500]}"
            )
        data = response.json()
        candles = data.get("data", {}).get("candles", [])
        return self._parse_candles(candles)

    def intraday(self, security_id: str, from_dt: str, to_dt: str, interval="5"):
        start_d = pd.to_datetime(from_dt).date()
        end_d = pd.to_datetime(to_dt).date()
        today_ist = pd.Timestamp.now(tz="Asia/Kolkata").date()

        frames = []

        # Upstox V3 allows ~1 month per request for 5-min candles; chunk into 25-day windows.
        hist_end = min(end_d, today_ist - timedelta(days=1))
        cur = start_d
        while cur <= hist_end:
            chunk_end = min(cur + timedelta(days=25), hist_end)
            df_chunk = self._fetch_chunk(str(security_id), cur, chunk_end, str(interval))
            if not df_chunk.empty:
                frames.append(df_chunk)
            cur = chunk_end + timedelta(days=1)
            time.sleep(0.05)

        # If the requested range includes today, also fetch live intraday candles.
        if end_d >= today_ist:
            df_today = self._fetch_today(str(security_id), str(interval))
            if not df_today.empty:
                frames.append(df_today)

        if not frames:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        combined = pd.concat(frames, ignore_index=True)
        return combined.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)


def load_universe(path="universe.csv", constituents_path="ind_nifty50list.csv"):
    df = pd.read_csv(path, comment="#")
    required = {"symbol", "security_id", "tick_size"}
    if not required.issubset(df.columns):
        raise RuntimeError(f"universe.csv must contain columns: {sorted(required)}")

    df = df.dropna(subset=["symbol", "security_id", "tick_size"]).copy()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["tick_size"] = pd.to_numeric(df["tick_size"], errors="coerce")
    df = df.dropna(subset=["tick_size"])

    # Map each NIFTY 50 symbol to its Upstox instrument key (NSE_EQ|<ISIN>)
    if not os.path.exists(constituents_path):
        raise RuntimeError(
            f"{constituents_path} not found. Keep ind_nifty50list.csv in this folder."
        )
    nse_df = pd.read_csv(constituents_path)
    nse_df.columns = [c.strip() for c in nse_df.columns]
    isin_map = dict(
        zip(
            nse_df["Symbol"].astype(str).str.strip().str.upper(),
            nse_df["ISIN Code"].astype(str).str.strip().str.upper(),
        )
    )

    df["security_id"] = df["symbol"].map(
        lambda sym: f"NSE_EQ|{isin_map[sym]}" if sym in isin_map else ""
    )
    missing = df[df["security_id"] == ""]["symbol"].tolist()
    if missing:
        raise RuntimeError(f"ISIN not found in {constituents_path} for: {missing}")

    if df.empty:
        raise RuntimeError("universe.csv is empty.")
    if df["symbol"].duplicated().any():
        raise RuntimeError("Duplicate symbols found in universe.csv.")
    return df.to_dict("records")