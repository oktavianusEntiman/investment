import logging
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

WIB = ZoneInfo("Asia/Jakarta")


class WIBFormatter(logging.Formatter):
    """Formatter log terstruktur dengan timestamp WIB."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        dt = datetime.fromtimestamp(record.created, tz=WIB)
        if datefmt:
            return dt.strftime(datefmt)
        return dt.strftime("%Y-%m-%d %H:%M:%S WIB")


def get_logger(name: str = "crypto_bot", execution_id: str | None = None) -> logging.Logger:
    """
    Mengembalikan logger terstruktur (DEBUG/INFO/WARNING/ERROR/CRITICAL).
    Aman dipanggil berulang tanpa menduplikasi handler.
    """
    logger_name = f"{name}.{execution_id}" if execution_id else name
    logger = logging.getLogger(logger_name)

    if not logger.handlers:
        level_str = os.getenv("LOG_LEVEL", "INFO").strip().upper()
        level = getattr(logging, level_str, logging.INFO)
        logger.setLevel(level)

        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        exec_tag = f"[{execution_id}] " if execution_id else ""
        formatter = WIBFormatter(
            fmt=f"%(asctime)s | %(levelname)-8s | %(name)s | {exec_tag}%(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False

    return logger
