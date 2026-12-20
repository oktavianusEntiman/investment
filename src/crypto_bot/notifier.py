from datetime import datetime
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from .config import TradingConfig, WIB, enforce_ipv4
from .predictor import SignalPrediction

enforce_ipv4()


class TelegramNotifier:
    """Pengirim notifikasi terstruktur (USD & IDR) dengan retry & proteksi duplikasi."""

    def __init__(self, cfg: TradingConfig):
        self.token = cfg.telegram_bot_token
        self.chat_id = cfg.telegram_chat_id
        self.mode = cfg.trading_mode
        self.gsheet_id = getattr(cfg, "gsheet_id", "").strip()
        self.session = requests.Session()
        retries = Retry(total=3, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
        self.session.mount("https://", HTTPAdapter(max_retries=retries))

    def _sheet_link_line(self) -> str:
        if not self.gsheet_id:
            return ""
        url = f"https://docs.google.com/spreadsheets/d/{self.gsheet_id}/edit"
        return f"\n📊 [Buka Google Sheets]({url})"

    def send_message(self, text: str) -> None:
        if not self.token or not self.chat_id:
            print(text)
            return

        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": "Markdown",
            "disable_web_page_preview": True,
        }
        try:
            resp = self.session.post(url, json=payload, timeout=15)
            if resp.status_code != 200:
                print(f"[Warning] Telegram status {resp.status_code}: {resp.text}")
                payload.pop("parse_mode", None)
                retry_resp = self.session.post(url, json=payload, timeout=15)
                if retry_resp.status_code != 200:
                    print(f"[Warning] Telegram fallback gagal {retry_resp.status_code}: {retry_resp.text}")
        except Exception as e:
            print(f"[Warning] Gagal kirim Telegram: {e}")

    def notify_market_analysis(
        self,
        ranked_signals: list[SignalPrediction],
        usd_idr: float,
        equity_usd: float,
        open_positions_count: int,
    ) -> None:
        now_wib = datetime.now(WIB).strftime("%d %b %Y %H:%M WIB")
        lines = [
            f"🤖 *AI QUANT CRYPTO — ANALYSIS & RANKING*",
            f"• Mode: `{self.mode}` | Waktu: `{now_wib}`",
            f"• Equity: `${equity_usd:,.2f}` (Rp{equity_usd * usd_idr:,.0f}) | Posisi Aktif: `{open_positions_count}`",
            f"• Kurs Acuan: `$1 = Rp{usd_idr:,.0f}`\n",
        ]

        for idx, s in enumerate(ranked_signals, start=1):
            badge = "🟢" if s.predicted_direction == "LONG" else ("🔴" if s.predicted_direction == "SHORT" else "⚪")
            price_idr = s.current_price * usd_idr
            sl_idr = s.stop_loss * usd_idr
            tp_idr = s.take_profit * usd_idr
            lines.append(
                f"*#{idx} {s.symbol} ({s.timeframe})* — Rank `{s.rank_score}`\n"
                f"• Harga: `${s.current_price:,.4f}` (Rp{price_idr:,.0f})\n"
                f"• Tren/Regime: `{s.trend_classification}` | `{s.market_regime}`\n"
                f"• AI Prob Up: `{s.prob_up:.2f}%` → {badge} *{s.predicted_direction}* ({s.signal_strength})\n"
                f"• Entry: `${s.recommended_entry:,.4f}` | SL: `${s.stop_loss:,.4f}` (Rp{sl_idr:,.0f}) | TP: `${s.take_profit:,.4f}` (Rp{tp_idr:,.0f})\n"
                f"• R/R: `1:{s.risk_reward}` | Model: `{s.model_version}`\n"
            )

        msg = "\n".join(lines).rstrip() + self._sheet_link_line()
        self.send_message(msg)

    def notify_trade_opened(self, trade: dict, usd_idr: float) -> None:
        side = trade.get("direction", "")
        emoji = "🟢" if side == "LONG" else "🔴"
        entry = float(trade.get("entry_price", 0.0))
        sl = float(trade.get("stop_loss", 0.0))
        tp = float(trade.get("take_profit", 0.0))
        equity = float(trade.get("current_equity", 0.0))
        ai_note = trade.get("ai_note", "PASSED")
        qty = trade.get("qty") or trade.get("quantity") or trade.get("order_qty") or trade.get("size") or 0
        risk_usd = float(
            trade.get("estimated_risk_usd")
            or trade.get("risk_usd")
            or trade.get("est_risk_usd")
            or trade.get("risk_amount")
            or 0.0
        )

        msg = (
            f"{emoji} *TRADE OPENED ({self.mode})*\n"
            f"• *OrderLinkID:* `{trade.get('order_link_id', '-')}`\n"
            f"• *Symbol:* *{trade.get('symbol', '-')}* ({side})\n"
            f"• *Entry:* `${entry:,.4f}` (Rp{entry * usd_idr:,.0f})\n"
            f"• *Qty:* `{qty}` | *Leverage:* `{trade.get('leverage', 1)}x`\n"
            f"• *Stop Loss:* `${sl:,.4f}` (Rp{sl * usd_idr:,.0f})\n"
            f"• *Take Profit:* `${tp:,.4f}` (Rp{tp * usd_idr:,.0f})\n"
            f"• *Est. Risk:* `${risk_usd:,.2f}` (Rp{risk_usd * usd_idr:,.0f})\n"
            f"• *Saldo Saat Ini:* `${equity:,.2f}` (Rp{equity * usd_idr:,.0f})\n"
            f"• *AI Guard:* {ai_note}"
            f"{self._sheet_link_line()}"
        )
        self.send_message(msg)

    def notify_trade_closed(self, close_info: dict, usd_idr: float) -> None:
        pnl = float(close_info.get("net_pnl", 0.0))
        fee = float(close_info.get("fees", 0.0))
        icon = "✅" if pnl >= 0 else "❌"
        msg = (
            f"{icon} *TRADE CLOSED ({self.mode})*\n"
            f"• Trade ID: `{close_info.get('trade_id', '-')}`\n"
            f"• Symbol: *{close_info.get('symbol')}* ({close_info.get('direction')})\n"
            f"• Exit Price: `${float(close_info.get('exit_price', 0)):,.4f}`\n"
            f"• Net PnL: `${pnl:+,.2f}` (Rp{pnl * usd_idr:+,.0f}) | Fee: `${fee:,.4f}`\n"
            f"• Alasan: _{close_info.get('reason', 'Closed')}_"
            f"{self._sheet_link_line()}"
        )
        self.send_message(msg)

    def notify_risk_alert(self, title: str, detail: str, risk_state: dict) -> None:
        eq = risk_state.get("current_equity", "-")
        losses = risk_state.get("consecutive_losses", "-")
        status = risk_state.get("trading_status", "PAUSED")
        msg = (
            f"🚨 *RISK ALERT — {title}*\n"
            f"• *Mode:* `{self.mode}`\n"
            f"• *Detail:* {detail}\n"
            f"• *Equity:* `${eq}` | *Consecutive Losses:* `{losses}`\n"
            f"• *Status:* *{status}*"
            f"{self._sheet_link_line()}"
        )
        self.send_message(msg)