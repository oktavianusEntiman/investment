import unittest
from unittest.mock import MagicMock

from src.crypto_bot.sheets_storage import SheetsStorage


class TestSheetsStorageRangeLock(unittest.TestCase):
    def _make_storage(self, ws_mock: MagicMock) -> SheetsStorage:
        storage = SheetsStorage.__new__(SheetsStorage)
        storage.spreadsheet = MagicMock()
        storage._ws_cache = {"RISK_STATE": ws_mock, "CONFIG": ws_mock}
        storage.apply_master_dropdowns = MagicMock()
        return storage

    def test_read_key_value_sheet_ignores_empty_headers(self):
        ws = MagicMock()
        ws.get_all_values.return_value = [
            ["Key", "Value", "Updated_At_UTC", "", ""],
            ["trading_status", "ACTIVE", "2026-12-19 10:00:00 WIB", "", ""],
            ["consecutive_losses", "0", "2026-12-19 10:00:00 WIB", "", ""],
        ]
        storage = self._make_storage(ws)
        res = storage.read_key_value_sheet("RISK_STATE")
        self.assertEqual(res["trading_status"], "ACTIVE")
        self.assertEqual(res["consecutive_losses"], "0")

    def test_upsert_risk_state_locks_range_to_columns_a_to_c(self):
        ws = MagicMock()
        ws.col_values.return_value = ["Key", "trading_status"]
        storage = self._make_storage(ws)

        storage.upsert_key_values(
            "RISK_STATE",
            {"trading_status": "ACTIVE", "ai_guard_XRPUSDT_SHORT": "{}"},
        )
        ws.batch_update.assert_called_once()
        batch_data = ws.batch_update.call_args[0][0]
        ranges = [item["range"] for item in batch_data]
        self.assertIn("B2:C2", ranges)
        self.assertIn("A3:C3", ranges)
        ws.append_rows.assert_not_called()

    def test_upsert_config_preserves_description_column_c(self):
        ws = MagicMock()
        ws.col_values.return_value = ["Key", "TRADING_MODE"]
        storage = self._make_storage(ws)

        storage.upsert_key_values("CONFIG", {"TRADING_MODE": "BYBIT_DEMO"})
        batch_data = ws.batch_update.call_args[0][0]
        ranges = [item["range"] for item in batch_data]
        self.assertEqual(ranges, ["B2", "D2"])


if __name__ == "__main__":
    unittest.main()
