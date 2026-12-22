from dataclasses import dataclass, field
import os
import socket
import urllib3.util.connection as urllib3_cn
from zoneinfo import ZoneInfo


def enforce_ipv4() -> None:
    """Paksa IPv4 untuk mencegah ConnectionResetError di GitHub Actions."""
    urllib3_cn.allowed_gai_family = lambda: socket.AF_INET


enforce_ipv4()

WIB = ZoneInfo("Asia/Jakarta")
UTC = ZoneInfo("UTC")

# Allowlist endpoint eksplisit (Demo Trading dan Testnet tidak saling menggantikan)
ALLOWED_DEMO_ENDPOINTS: tuple[str, ...] = ("https://api-demo.bybit.com",)
ALLOWED_LIVE_ENDPOINTS: tuple[str, ...] = ("https://api.bybit.com",)
TESTNET_ENDPOINTS: tuple[str, ...] = ("https://api-testnet.bybit.com",)


class LiveTradingGuardError(RuntimeError):
    """Dilemparkan jika ada upaya menyentuh endpoint Live/Testnet/unknown tanpa izin eksplisit."""


@dataclass(frozen=True)
class TradingConfig:
    # Mode & Safety Guards
    trading_mode: str = field(
        default_factory=lambda: os.getenv("TRADING_MODE", "BYBIT_DEMO").strip().upper()
    )
    enable_live_trading: bool = field(
        default_factory=lambda: os.getenv("ENABLE_LIVE_TRADING", "false").strip().lower() == "true"
    )
    live_explicit_approval: str = field(
        default_factory=lambda: os.getenv("LIVE_EXPLICIT_APPROVAL", "").strip()
    )

    # Bybit Endpoints (Terisolasi, dievaluasi dinamis saat instansiasi)
    bybit_demo_url: str = field(
        default_factory=lambda: os.getenv(
            "BYBIT_DEMO_URL", "https://api-demo.bybit.com"
        ).strip().rstrip("/")
    )
    bybit_live_url: str = "https://api.bybit.com"

    # Bybit Credentials (Terisolasi)
    bybit_demo_api_key: str = field(
        default_factory=lambda: os.getenv("BYBIT_DEMO_API_KEY", "").strip()
    )
    bybit_demo_api_secret: str = field(
        default_factory=lambda: os.getenv("BYBIT_DEMO_API_SECRET", "").strip()
    )
    bybit_live_api_key: str = field(
        default_factory=lambda: os.getenv("BYBIT_LIVE_API_KEY", "").strip()
    )
    bybit_live_api_secret: str = field(
        default_factory=lambda: os.getenv("BYBIT_LIVE_API_SECRET", "").strip()
    )

    # Google Sheets & Telegram
    gcp_sa_key: str = field(default_factory=lambda: os.getenv("GCP_SA_KEY", "").strip())
    gsheet_id: str = field(default_factory=lambda: os.getenv("GSHEET_ID", "").strip())
    telegram_bot_token: str = field(
        default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    )
    telegram_chat_id: str = field(
        default_factory=lambda: os.getenv("TELEGRAM_CHAT_ID", "").strip()
    )

    # Watchlist & Timeframe (USDT Perpetual Bybit)
    watchlist: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT")
    primary_timeframe: str = "60"      # 1h dalam format Bybit V5
    confirm_timeframe: str = "240"     # 4h dalam format Bybit V5
    kline_limit: int = 300             # Candle historis untuk fitur & inference
    min_candles_required: int = 60     # Minimum candle valid setelah pembersihan
    max_stale_intervals: int = 2       # Batas maksimal keterlambatan data

    # HTTP / API Config
    http_timeout_seconds: int = 15
    http_max_retries: int = 3

    # Threshold AI Awal
    long_prob_threshold: float = 62.0
    short_prob_threshold: float = 38.0
    prediction_horizon_days: int = field(
        default_factory=lambda: min(5, max(1, int(os.getenv("PREDICTION_HORIZON_DAYS", "3"))))
    )

    @property
    def prediction_horizon_hours(self) -> int:
        """Horizon prediksi dalam jam (1-5 hari -> 24-120 jam, default 72 jam)."""
        days = min(5, max(1, int(self.prediction_horizon_days)))
        return days * 24

    @property
    def purge_hours(self) -> int:
        """Purge gap walk-forward (horizon + 1 jam buffer)."""
        return self.prediction_horizon_hours + 1

    # AI Risk Guard Policy (Default: Fail-Closed)
    ai_guard_enabled: bool = field(
        default_factory=lambda: os.getenv("AI_GUARD_ENABLED", "true").strip().lower() == "true"
    )
    ai_guard_allow_skip_by_config: bool = field(
        default_factory=lambda: os.getenv("AI_GUARD_ALLOW_SKIP", "false").strip().lower() == "true"
    )
    ai_guard_require_news: bool = field(
        default_factory=lambda: os.getenv("AI_GUARD_REQUIRE_NEWS", "true").strip().lower() == "true"
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        or "gemini-3.5-flash-lite"
    )
    gemini_max_retries: int = field(
        default_factory=lambda: max(0, int(os.getenv("GEMINI_MAX_RETRIES", "2")))
    )
    gemini_initial_backoff_seconds: float = field(
        default_factory=lambda: max(0.0, float(os.getenv("GEMINI_INITIAL_BACKOFF_SECONDS", "2")))
    )
    gemini_max_backoff_seconds: float = field(
        default_factory=lambda: max(0.0, float(os.getenv("GEMINI_MAX_BACKOFF_SECONDS", "15")))
    )
    gemini_request_timeout_seconds: int = field(
        default_factory=lambda: max(1, int(os.getenv("GEMINI_REQUEST_TIMEOUT_SECONDS", "30")))
    )
    gemini_cooldown_seconds: int = field(
        default_factory=lambda: max(1, int(os.getenv("GEMINI_COOLDOWN_SECONDS", "300")))
    )
    gemini_max_total_duration_seconds: float = field(
        default_factory=lambda: max(1.0, float(os.getenv("GEMINI_MAX_TOTAL_DURATION_SECONDS", "45")))
    )

    # Hard Regime & Trend Filters
    block_high_vol_chop: bool = True
    require_trend_alignment: bool = True

    # Risk Management Parameters (Awal Simulasi Demo)
    initial_capital: float = 1000.0
    risk_per_trade_pct: float = 0.5          # 0.5% per trade
    max_aggregate_open_risk_pct: float = 1.0 # 1.0% total risiko terbuka seluruh posisi
    max_daily_loss_pct: float = 2.0          # 2.0% batas rugi harian
    max_total_drawdown_pct: float = 10.0     # 10.0% circuit breaker drawdown
    default_leverage: int = 1
    max_leverage: int = 2
    max_open_positions: int = 3
    max_position_per_symbol: int = 1
    max_altcoin_positions: int = 2
    max_total_notional_multiplier: float = 2.0  # Total notional <= 2x equity
    min_risk_reward_ratio: float = 1.5
    max_holding_time_hours: int = 4
    max_consecutive_losses: int = 3
    estimated_fee_rate: float = 0.00055      # 0.055% taker fee Bybit
    estimated_slippage_rate: float = 0.0005  # 0.05% buffer slippage

    # Execution Safety & Lock Parameters
    execution_lock_lease_seconds: int = 120
    sl_install_max_retries: int = 3
    emergency_close_max_retries: int = 2
    allow_order_execution: bool = field(
        default_factory=lambda: os.getenv("ALLOW_ORDER_EXECUTION", "true").strip().lower() == "true"
    )

    def validate_environment(self) -> tuple[str, str, str]:
        """
        Memvalidasi isolasi environment dengan allowlist eksplisit dan mengembalikan
        (base_url, api_key, api_secret).
        Menolak keras endpoint Live, Testnet, maupun unknown pada mode BYBIT_DEMO.
        """
        if self.trading_mode == "BYBIT_DEMO":
            allowed_demo_urls = {"https://api-demo.bybit.com"}

            # Baca allowlist tambahan dari env/secret jika ada (bisa dipisah koma)
            extra_allowlist = os.getenv("BYBIT_DEMO_ALLOWLIST", "").strip()
            if extra_allowlist:
                for item in extra_allowlist.split(","):
                    cleaned = item.strip().rstrip("/")
                    if cleaned.startswith("https://"):
                        allowed_demo_urls.add(cleaned)

            base_url = self.bybit_demo_url.rstrip("/")

            # Tetap blokir tegas endpoint live/testnet
            blocked_hosts = ("api.bybit.com", "api-testnet.bybit.com")
            if any(h in base_url for h in blocked_hosts):
                raise LiveTradingGuardError(
                    f"SAFETY GUARD: Endpoint live/testnet dilarang di mode DEMO ({base_url})."
                )

            if base_url not in allowed_demo_urls:
                raise LiveTradingGuardError(
                    f"SAFETY GUARD: Endpoint tidak dikenal ({base_url}). "
                    f"Allowlist Demo: {tuple(sorted(allowed_demo_urls))}"
                )

            if not self.bybit_demo_api_key or not self.bybit_demo_api_secret:
                raise ValueError("BYBIT_DEMO_API_KEY atau BYBIT_DEMO_API_SECRET belum diatur.")

            return base_url, self.bybit_demo_api_key, self.bybit_demo_api_secret



        if self.trading_mode == "BYBIT_LIVE":
            if not self.enable_live_trading:
                raise LiveTradingGuardError(
                    "SAFETY GUARD: TRADING_MODE=BYBIT_LIVE ditolak karena ENABLE_LIVE_TRADING=false."
                )
            if self.live_explicit_approval != "I_APPROVE_LIVE_TRADING":
                raise LiveTradingGuardError(
                    "SAFETY GUARD: LIVE_EXPLICIT_APPROVAL belum disetujui secara eksplisit."
                )
            if not self.bybit_live_api_key or not self.bybit_live_api_secret:
                raise ValueError("BYBIT_LIVE_API_KEY atau BYBIT_LIVE_API_SECRET belum diatur.")
            if (
                self.bybit_live_api_key == self.bybit_demo_api_key
                or self.bybit_live_api_secret == self.bybit_demo_api_secret
            ):
                raise LiveTradingGuardError(
                    "SAFETY GUARD: Credential Live dan Demo terdeteksi identik!"
                )
            return self.bybit_live_url, self.bybit_live_api_key, self.bybit_live_api_secret

        raise ValueError(f"TRADING_MODE tidak valid: {self.trading_mode}")
