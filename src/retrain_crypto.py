from datetime import datetime
import uuid
from crypto_bot.config import UTC, TradingConfig
from crypto_bot.learning_engine import LearningEngine
from crypto_bot.notifier import TelegramNotifier
from crypto_bot.sheets_storage import SheetsStorage


def main() -> None:
    execution_id = f"TRAIN-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    cfg = TradingConfig()
    base_url, _, _ = cfg.validate_environment()
    storage = SheetsStorage(cfg.gcp_sa_key, cfg.gsheet_id)
    storage.ensure_all_worksheets()

    learner = LearningEngine(cfg, storage)
    eval_res = learner.evaluate_matured_signals(base_url)
    train_res = learner.run_walk_forward_retraining(base_url, execution_id)

    notifier = TelegramNotifier(cfg)
    metrics = train_res.get("metrics", {})
    msg = (
        f"🧠 *AI LEARNING & RETRAINING REPORT*\n"
        f"• Status: `{train_res.get('status')}`\n"
        f"• Candidate Version: `{train_res.get('version', '-')}`\n"
        f"• Dataset Size: `{train_res.get('samples', 0)}` | New Outcomes: `{eval_res.get('evaluated_new', 0)}`\n"
        f"• Out-of-Sample Accuracy: `{metrics.get('accuracy', 0) * 100:.2f}%`\n"
        f"• Brier Score: `{metrics.get('brier_score', 0)}` | F1: `{metrics.get('f1_score', 0)}`\n"
        f"• Expectancy (R): `{metrics.get('expectancy_r', 0):+.3f}R`"
    )
    notifier.send_message(msg)


if __name__ == "__main__":
    main()