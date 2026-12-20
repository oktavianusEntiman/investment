from datetime import datetime, timezone
import json
import time
from google.oauth2.service_account import Credentials
import gspread

from .config import WIB
from .logging_config import get_logger

logger = get_logger("crypto_bot.sheets_storage")

WORKSHEET_SCHEMAS: dict[str, list[str]] = {
    "CONFIG": ["Key", "Value", "Description", "Updated_At_UTC"],
    "MARKET_DATA": [
        "Timestamp_UTC", "Symbol", "Timeframe", "Open", "High", "Low", "Close",
        "Volume", "EMA_9", "EMA_21", "RSI_14", "MACD", "ATR_14", "BB_Width",
        "Volatility_Pct", "Trend_Class", "Market_Regime",
    ],
    "SIGNAL_HISTORY": [
        "Signal_ID", "Timestamp_UTC", "Symbol", "Timeframe", "Current_Price",
        "AI_Prob_Up", "AI_Prob_Down", "Predicted_Direction", "Signal_Strength",
        "Confidence", "Entry_Price", "Stop_Loss", "Take_Profit", "Risk_Reward",
        "Rank_Score", "Model_Version", "Executed_Status",
    ],
    "ORDER_HISTORY": [
        "Order_ID", "Order_Link_ID", "Signal_ID", "Symbol", "Side", "Order_Type",
        "Quantity", "Price", "Stop_Loss", "Take_Profit", "Status", "Timestamp_UTC",
    ],
    "TRADE_HISTORY": [
        "Trade_ID", "Order_Link_ID", "Symbol", "Direction", "Entry_Price",
        "Exit_Price", "Quantity", "Leverage", "Stop_Loss", "Take_Profit",
        "Fees", "Gross_PnL", "Net_PnL", "Holding_Duration_Min", "Closing_Reason",
        "Opened_At_UTC", "Closed_At_UTC",
    ],
    "POSITION_HISTORY": [
        "Snapshot_ID", "Timestamp_UTC", "Symbol", "Direction", "Status",
        "Entry_Price", "Mark_Price", "Quantity", "Unrealized_PnL",
        "Realized_PnL", "Leverage", "Stop_Loss", "Take_Profit", "Protected",
    ],
    "DAILY_PERFORMANCE": [
        "Date_UTC", "Starting_Equity", "Ending_Equity", "Daily_PnL",
        "Daily_PnL_Pct", "Total_Trades", "Win_Rate", "Profit_Factor",
        "Avg_Win", "Avg_Loss", "Max_Drawdown_Pct",
    ],
    "RISK_STATE": ["Key", "Value", "Updated_At_UTC"],
    "SIGNAL_OUTCOME": [
        "Signal_ID", "Symbol", "Timestamp_UTC", "Predicted_Direction",
        "Entry_Price", "Actual_Price_Horizon", "Actual_Direction",
        "TP_Reached", "SL_Reached", "Prediction_Correct", "Outcome_Label",
    ],
    "AI_PERFORMANCE": [
        "Eval_Timestamp_UTC", "Model_Version", "Sample_Count", "Accuracy",
        "Precision", "Recall", "F1_Score", "Brier_Score", "Win_Rate",
        "Profit_Factor", "Expectancy",
    ],
    "MODEL_REGISTRY": [
        "Model_ID", "Model_Version", "Training_Date_UTC", "Dataset_Period",
        "Num_Samples", "Validation_Metrics_JSON", "Hyperparameters_JSON",
        "Model_Status",
    ],
    "LEARNING_LOG": [
        "Execution_ID", "Timestamp_UTC", "Dataset_Size", "Evaluation_Summary",
        "Action", "Reason",
    ],
    "SYSTEM_LOG": [
        "Execution_ID", "Timestamp_UTC", "Workflow_Status", "Component",
        "Level", "Message",
    ],
}


class SheetsStorage:
    """
    Manajemen penyimpanan terpusat Google Sheets dengan range lock A:C & proteksi duplikasi.

    Catatan Arsitektur:
    Google Sheets `batch_update` BUKAN server-side compare-and-swap (CAS) atomik.
    Mekanisme execution lock & optimistic state_version di kelas ini bersifat
    best-effort coordination lintas GitHub Actions dan cron-job.org.
    """

    def __init__(self, gcp_sa_key: str, gsheet_id: str):
        if not gcp_sa_key or not gsheet_id:
            raise ValueError("GCP_SA_KEY dan GSHEET_ID wajib tersedia untuk persistensi state.")

        creds_dict = json.loads(gcp_sa_key)
        scopes = ["https://www.googleapis.com/auth/spreadsheets"]
        creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
        self.client = gspread.authorize(creds)
        self.spreadsheet = self.client.open_by_key(gsheet_id)
        self._ws_cache: dict[str, gspread.Worksheet] = {}

    def ensure_all_worksheets(self) -> None:
        """Memastikan seluruh 13 tab tersedia dengan header baku."""
        existing = {ws.title: ws for ws in self.spreadsheet.worksheets()}
        self._ws_cache.update(existing)

        for title, headers in WORKSHEET_SCHEMAS.items():
            if title not in self._ws_cache:
                ws = self.spreadsheet.add_worksheet(title=title, rows=500, cols=len(headers))
                ws.update(range_name="A1", values=[headers])
                self._ws_cache[title] = ws
        self.apply_master_dropdowns()

    def apply_master_dropdowns(self) -> None:
        """
        Memasang Data Validation (dropdown) pada sel parameter master di RISK_STATE & CONFIG
        tanpa menghapus nilai yang sudah tersimpan di Google Sheets.
        """
        dropdown_rules = {
            "RISK_STATE": {
                "trading_status": ["ACTIVE", "PAUSED", "RECOVERY_REVIEW", "ACTIVE_AFTER_APPROVAL"],
            },
            "CONFIG": {
                "TRADING_MODE": ["BYBIT_DEMO", "BYBIT_LIVE"],
                "ENABLE_LIVE_TRADING": ["false", "true"],
                "PRIMARY_TIMEFRAME": ["15", "30", "60", "240"],
                "CONFIRM_TIMEFRAME": ["60", "240", "D"],
            },
        }

        requests_payload: list[dict] = []

        for target_tab, key_options in dropdown_rules.items():
            try:
                ws = self.get_ws(target_tab)
                col_keys = [k.strip() for k in ws.col_values(1)]
            except Exception as exc:
                logger.warning("Gagal membaca key dropdown %s: %s", target_tab, exc)
                continue

            for key_name, allowed_values in key_options.items():
                if key_name not in col_keys:
                    continue
                row_idx = col_keys.index(key_name)
                requests_payload.append({
                    "setDataValidation": {
                        "range": {
                            "sheetId": ws.id,
                            "startRowIndex": row_idx,
                            "endRowIndex": row_idx + 1,
                            "startColumnIndex": 1,
                            "endColumnIndex": 2,
                        },
                        "rule": {
                            "condition": {
                                "type": "ONE_OF_LIST",
                                "values": [{"userEnteredValue": v} for v in allowed_values],
                            },
                            "showCustomUi": True,
                            "strict": True,
                        },
                    }
                })

        if requests_payload:
            try:
                self.spreadsheet.batch_update({"requests": requests_payload})
            except Exception as exc:
                logger.warning("Gagal memasang dropdown Google Sheets: %s", exc)

    def get_ws(self, title: str) -> gspread.Worksheet:
        if title not in self._ws_cache:
            self._ws_cache[title] = self.spreadsheet.worksheet(title)
        return self._ws_cache[title]

    def read_key_value_sheet(self, title: str) -> dict[str, str]:
        """Membaca worksheet bertipe Key-Value (RISK_STATE / CONFIG) sambil mengabaikan header kosong."""
        ws = self.get_ws(title)
        rows = ws.get_all_values()
        if len(rows) < 2:
            return {}
        header = [h.strip() for h in rows[0]]
        records = [
            {header[i]: (r[i] if i < len(r) else "") for i in range(len(header)) if header[i]}
            for r in rows[1:]
        ]
        return {str(r["Key"]).strip(): str(r["Value"]) for r in records if r.get("Key")}

    def upsert_key_values(self, title: str, updates: dict[str, str]) -> None:
        """
        Batch upsert dengan penguncian range kolom eksplisit (A:C untuk RISK_STATE, A:D untuk CONFIG)
        agar tidak pernah bergeser kolom akibat sel kosong atau karakter nyasar.
        """
        if not updates:
            return
        ws = self.get_ws(title)
        now_wib = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB")
        existing_keys = [k.strip() for k in ws.col_values(1)]

        is_config = title == "CONFIG"
        batch_data: list[dict] = []
        next_row = max(2, len(existing_keys) + 1)

        for k, v in updates.items():
            key_str = str(k).strip()
            val_str = str(v)
            if key_str in existing_keys:
                row_idx = existing_keys.index(key_str) + 1
                if is_config:
                    # Jaga kolom C (Description) tetap utuh
                    batch_data.append({"range": f"B{row_idx}", "values": [[val_str]]})
                    batch_data.append({"range": f"D{row_idx}", "values": [[now_wib]]})
                else:
                    batch_data.append({"range": f"B{row_idx}:C{row_idx}", "values": [[val_str, now_wib]]})
            else:
                if is_config:
                    batch_data.append({
                        "range": f"A{next_row}:D{next_row}",
                        "values": [[key_str, val_str, "", now_wib]],
                    })
                else:
                    batch_data.append({
                        "range": f"A{next_row}:C{next_row}",
                        "values": [[key_str, val_str, now_wib]],
                    })
                existing_keys.append(key_str)
                next_row += 1

        if batch_data:
            ws.batch_update(batch_data, value_input_option="RAW")
        if title in ("RISK_STATE", "CONFIG"):
            self.apply_master_dropdowns()

    # --- BEST-EFFORT EXECUTION LOCK & OPTIMISTIC VERSION CHECK ---
    def acquire_execution_lock(
        self,
        owner_id: str,
        lease_seconds: int = 120,
        verify_delay_seconds: float = 0.5,
        now_ts: int | None = None,
    ) -> tuple[bool, str]:
        """
        Best-effort distributed execution lock di RISK_STATE.
        PERINGATAN: Google Sheets tidak menjamin CAS atomik; fungsi ini memakai
        lease expiration + re-read verification dan menolak eksekusi bila kepemilikan ambigu.
        """
        ts = int(time.time()) if now_ts is None else int(now_ts)
        try:
            state = self.read_key_value_sheet("RISK_STATE")
        except Exception as exc:
            return False, f"LOCK_READ_ERROR: {exc}"

        current_owner = str(state.get("exec_lock_owner", "")).strip()
        try:
            expires_at = int(float(state.get("exec_lock_expires_at_ts", "0") or 0))
        except ValueError:
            return False, "LOCK_AMBIGUOUS: exec_lock_expires_at_ts tidak valid."

        if current_owner and current_owner != owner_id and expires_at > ts:
            return False, f"LOCK_HELD_BY_{current_owner}_UNTIL_{expires_at}"

        new_expires = ts + max(10, int(lease_seconds))
        acquired_iso = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        expires_iso = datetime.fromtimestamp(new_expires, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        try:
            self.upsert_key_values("RISK_STATE", {
                "exec_lock_owner": owner_id,
                "exec_lock_acquired_at_utc": acquired_iso,
                "exec_lock_expires_at_utc": expires_iso,
                "exec_lock_expires_at_ts": str(new_expires),
            })
        except Exception as exc:
            return False, f"LOCK_WRITE_ERROR: {exc}"

        if verify_delay_seconds > 0:
            time.sleep(verify_delay_seconds)

        try:
            verify_state = self.read_key_value_sheet("RISK_STATE")
        except Exception as exc:
            return False, f"LOCK_VERIFY_ERROR: {exc}"

        verified_owner = str(verify_state.get("exec_lock_owner", "")).strip()
        if verified_owner != owner_id:
            return False, f"LOCK_CONFLICT: owner saat verifikasi adalah '{verified_owner}'"

        return True, "LOCK_ACQUIRED"

    def release_execution_lock(self, owner_id: str) -> tuple[bool, str]:
        """Melepas lock hanya jika exec_lock_owner masih sama dengan owner_id."""
        try:
            state = self.read_key_value_sheet("RISK_STATE")
        except Exception as exc:
            return False, f"LOCK_RELEASE_READ_ERROR: {exc}"

        current_owner = str(state.get("exec_lock_owner", "")).strip()
        if current_owner and current_owner != owner_id:
            return False, f"LOCK_RELEASE_SKIPPED: milik '{current_owner}', bukan '{owner_id}'"

        self.upsert_key_values("RISK_STATE", {
            "exec_lock_owner": "",
            "exec_lock_expires_at_ts": "0",
            "exec_lock_expires_at_utc": "",
        })
        return True, "LOCK_RELEASED"

    def update_risk_state_if_version_matches(
        self,
        expected_version: str,
        updates: dict[str, str],
    ) -> tuple[bool, str]:
        """
        Optimistic state_version check (best-effort, bukan server-side CAS).
        Menolak overwrite bila state_version di Sheets sudah berubah.
        """
        try:
            current = self.read_key_value_sheet("RISK_STATE")
        except Exception as exc:
            return False, f"STATE_READ_ERROR: {exc}"

        current_ver = str(current.get("state_version", "0")).strip()
        if str(expected_version).strip() != current_ver:
            return False, f"STATE_VERSION_CONFLICT: expected={expected_version}, actual={current_ver}"

        self.upsert_key_values("RISK_STATE", updates)
        return True, "UPDATED"

    def append_unique_rows(self, title: str, rows: list[list], id_col_index: int = 0) -> int:
        """Menambahkan banyak baris sekaligus dengan table_range='A1' dan anti-duplikasi ID."""
        if not rows:
            return 0
        ws = self.get_ws(title)
        existing_ids = set(ws.col_values(id_col_index + 1)[1:])
        filtered = [r for r in rows if str(r[id_col_index]) not in existing_ids]
        if filtered:
            ws.append_rows(filtered, value_input_option="RAW", table_range="A1")
        return len(filtered)

    def read_recent_records(self, title: str, limit: int = 200) -> list[dict]:
        """Mengambil N baris terakhir tanpa membaca kolom header kosong."""
        ws = self.get_ws(title)
        all_values = ws.get_all_values()
        if len(all_values) <= 1:
            return []
        headers = [h.strip() for h in all_values[0]]
        data_rows = all_values[1:][-limit:]
        return [
            {headers[i]: (row[i] if i < len(row) else "") for i in range(len(headers)) if headers[i]}
            for row in data_rows
        ]

    def log_system_event(
        self, execution_id: str, status: str, component: str, level: str, message: str
    ) -> None:
        now_wib = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB")
        ws = self.get_ws("SYSTEM_LOG")
        ws.append_row(
            [execution_id, now_wib, status, component, level, message[:500]],
            value_input_option="RAW",
            table_range="A1",
        )
