from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
UNIVERSE_FILE = ROOT / "universe.csv"
DB_FILE = ROOT / "state.sqlite3"

@dataclass(frozen=True)
class Settings:
    capital: float = 7000.0
    risk_per_trade: float = 70.0
    wick_threshold_pct: float = 60.0
    reward_risk: float = 2.0
    max_positions_per_day: int = 1
    max_trades_per_day: int = 1
    max_cash_utilisation: float = 0.99
    entry_start: str = "09:20"
    entry_cutoff: str = "14:30"
    square_off: str = "15:15"
    timezone: str = "Asia/Kolkata"
    require_vwap: bool = True
    require_breakout_close: bool = True
    use_breakout_volume_filter: bool = False
    breakout_volume_lookback: int = 20
    estimated_round_trip_cost_bps: float = 10.0
    # Cost estimate is only a placeholder. Replace with current Dhan charges
    # and statutory levies before interpreting net P&L.
    api_base: str = "https://api.dhan.co/v2"
    intraday_endpoint: str = "/charts/intraday"
    request_pause_seconds: float = 0.25
    historical_chunk_days: int = 85

SETTINGS = Settings()
