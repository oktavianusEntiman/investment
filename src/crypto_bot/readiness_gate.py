from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
import uuid

from .config import TradingConfig

READY_FOR_DEMO = "READY_FOR_DEMO"
NOT_READY = "NOT_READY"
BLOCKED = "BLOCKED"


@dataclass
class ModelReadinessReport:
    status: str  # READY_FOR_DEMO | NOT_READY
    active_model_version: str
    inference_model_version: str
    checks: dict[str, bool] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    metrics_snapshot: dict = field(default_factory=dict)


@dataclass
class DemoReadinessReport:
    status: str  # READY_FOR_DEMO | NOT_READY | BLOCKED
    gates: dict[str, bool] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    model_report: ModelReadinessReport | None = None
    evaluated_at_utc: str = ""


def build_conditions_fingerprint(
    trading_mode: str,
    risk_state: dict[str, str],
    active_model_version: str,
) -> str:
    payload = {
        "trading_mode": str(trading_mode).strip().upper(),
        "consecutive_losses": str(risk_state.get("consecutive_losses", "0")).strip(),
        "active_model_version": str(active_model_version).strip(),
        "cb_event_timestamp_utc": str(risk_state.get("cb_event_timestamp_utc", "")).strip(),
        "cb_event_reason": str(risk_state.get("cb_event_reason", "")).strip(),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def apply_manual_recovery_approval(
    risk_state: dict[str, str],
    operator: str,
    reason: str,
    trading_mode: str,
    active_model_version: str,
    approval_id: str | None = None,
    now_iso: str | None = None,
) -> dict[str, str]:
    """
    Explicit manual approval action.
    - Never resets consecutive_losses or clears historical CB event metadata.
    - Binds approval to a conditions fingerprint so material state changes invalidate it.
    - Does NOT set DEMO_ONLY_ACTIVE directly; readiness gates must still pass.
    """
    if not str(operator or "").strip():
        raise ValueError("Manual approval membutuhkan operator yang valid.")
    if not str(reason or "").strip():
        raise ValueError("Manual approval membutuhkan alasan yang eksplisit.")

    updated = dict(risk_state)
    ts = now_iso or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    aid = approval_id or f"APR-{uuid.uuid4().hex[:10].upper()}"
    fingerprint = build_conditions_fingerprint(trading_mode, updated, active_model_version)

    updated["trading_status"] = "RECOVERY_APPROVED"
    updated["recovery_approval_id"] = aid
    updated["recovery_approved_by"] = str(operator).strip()
    updated["recovery_approval_reason"] = str(reason).strip()
    updated["recovery_approved_at_utc"] = ts
    updated["recovery_conditions_fingerprint"] = fingerprint
    updated["state_updated_at_utc"] = ts
    try:
        prev_ver = int(updated.get("state_version", "0") or 0)
    except ValueError:
        prev_ver = 0
    updated["state_version"] = str(prev_ver + 1)
    return updated


def evaluate_model_readiness(
    registry_path: str,
    inference_model_version: str,
    max_drawdown_limit_pct: float,
    require_calibration: bool = True,
) -> ModelReadinessReport:
    """
    Evaluasi 10 syarat wajib kesiapan model.
    Metrik yang hilang atau tidak dapat diverifikasi selalu menghasilkan NOT_READY.
    """
    reasons: list[str] = []
    checks: dict[str, bool] = {}

    if not os.path.exists(registry_path):
        return ModelReadinessReport(
            status=NOT_READY,
            active_model_version="",
            inference_model_version=inference_model_version,
            checks={"registry_exists": False},
            reasons=["MODEL_REGISTRY_MISSING"],
        )

    try:
        with open(registry_path, "r", encoding="utf-8") as f:
            registry = json.load(f)
    except Exception as exc:
        return ModelReadinessReport(
            status=NOT_READY,
            active_model_version="",
            inference_model_version=inference_model_version,
            checks={"registry_valid_json": False},
            reasons=[f"MODEL_REGISTRY_UNREADABLE:{exc}"],
        )

    active_ver = str(registry.get("active_version") or "").strip()
    meta = (registry.get("models") or {}).get(active_ver, {})
    metrics = meta.get("validation_metrics") or meta.get("metrics") or {}

    # 1. Walk-forward windows >= 2
    wf_windows = metrics.get("walk_forward_windows")
    checks["walk_forward_windows"] = isinstance(wf_windows, (int, float)) and wf_windows >= 2
    if not checks["walk_forward_windows"]:
        reasons.append(f"MODEL_WF_WINDOWS_INVALID:{wf_windows}")

    # 2. Eligible OOS trades >= 30
    oos_trades = metrics.get("oos_trades")
    checks["oos_trades_min_30"] = isinstance(oos_trades, (int, float)) and oos_trades >= 30
    if not checks["oos_trades_min_30"]:
        reasons.append(f"MODEL_OOS_TRADES_INSUFFICIENT:{oos_trades}")

    # 3. Positive net expectancy after costs
    expectancy = metrics.get("net_expectancy", metrics.get("expectancy_r"))
    checks["positive_net_expectancy"] = isinstance(expectancy, (int, float)) and expectancy > 0.0
    if not checks["positive_net_expectancy"]:
        reasons.append(f"MODEL_EXPECTANCY_NON_POSITIVE:{expectancy}")

    # 4. Profit factor > 1.0
    profit_factor = metrics.get("profit_factor")
    checks["profit_factor_gt_1"] = isinstance(profit_factor, (int, float)) and profit_factor > 1.0
    if not checks["profit_factor_gt_1"]:
        reasons.append(f"MODEL_PROFIT_FACTOR_INVALID:{profit_factor}")

    # 5. Max drawdown within configured limit
    max_dd = metrics.get("max_drawdown_pct")
    checks["max_drawdown_within_limit"] = (
        isinstance(max_dd, (int, float)) and 0.0 <= max_dd <= max_drawdown_limit_pct
    )
    if not checks["max_drawdown_within_limit"]:
        reasons.append(f"MODEL_MAX_DRAWDOWN_EXCEEDED_OR_MISSING:{max_dd}")

    # 6. Brier score < 0.250
    brier = metrics.get("brier_score")
    checks["brier_score_lt_0_250"] = isinstance(brier, (int, float)) and brier < 0.250
    if not checks["brier_score_lt_0_250"]:
        reasons.append(f"MODEL_BRIER_SCORE_FAILED_OR_MISSING:{brier}")

    # 7. ROC-AUC >= 0.52
    roc_auc = metrics.get("roc_auc")
    checks["roc_auc_ge_0_52"] = isinstance(roc_auc, (int, float)) and roc_auc >= 0.52
    if not checks["roc_auc_ge_0_52"]:
        reasons.append(f"MODEL_ROC_AUC_FAILED_OR_MISSING:{roc_auc}")

    # 8. Calibration artifact & production flag
    cal_path = str(meta.get("calibrator_path") or "").strip()
    cal_diag = meta.get("calibration_diagnostics") or {}
    cal_applied = bool(cal_diag.get("applied_to_production", False))
    if require_calibration:
        cal_ok = bool(cal_path) and os.path.exists(cal_path) and cal_applied
    else:
        cal_ok = (not cal_path) or os.path.exists(cal_path)
    checks["calibration_artifact_valid"] = cal_ok
    if not cal_ok:
        reasons.append("MODEL_CALIBRATION_MISSING_OR_NOT_APPLIED")

    # 9. Explicit no-leakage attestation flag from training pipeline
    no_leakage = metrics.get("no_leakage_verified")
    checks["no_leakage_verified"] = no_leakage is True
    if not checks["no_leakage_verified"]:
        reasons.append("MODEL_NO_LEAKAGE_NOT_VERIFIED")

    # 10. Active registry version matches production inference version
    checks["active_version_matches_inference"] = bool(active_ver) and active_ver == inference_model_version
    if not checks["active_version_matches_inference"]:
        reasons.append(f"MODEL_VERSION_MISMATCH:{active_ver}!={inference_model_version}")

    status = READY_FOR_DEMO if all(checks.values()) else NOT_READY
    return ModelReadinessReport(
        status=status,
        active_model_version=active_ver,
        inference_model_version=inference_model_version,
        checks=checks,
        reasons=reasons,
        metrics_snapshot=dict(metrics),
    )


def evaluate_demo_readiness(
    cfg: TradingConfig,
    risk_state: dict[str, str],
    model_report: ModelReadinessReport,
    risk_limits_ok: bool,
    persistence_ok: bool,
    market_data_ok: bool,
) -> DemoReadinessReport:
    """
    Evaluator terpusat 8-gate sebelum order entry baru diizinkan pada mode BYBIT_DEMO.
    """
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    reasons: list[str] = []
    gates: dict[str, bool] = {}

    # 1. Environment: BYBIT_DEMO only
    env_ok = cfg.trading_mode == "BYBIT_DEMO" and not cfg.enable_live_trading
    gates["environment"] = env_ok
    if not env_ok:
        reasons.append(f"ENV_NOT_DEMO_ONLY:{cfg.trading_mode}")

    # 2. Execution isolation: no live endpoint or live credential path active
    demo_url = (cfg.bybit_demo_url or "").lower()
    exec_isolated = (
        "api.bybit.com" not in demo_url
        and "api-testnet.bybit.com" not in demo_url
        and not cfg.enable_live_trading
    )
    gates["execution_isolation"] = exec_isolated
    if not exec_isolated:
        reasons.append("EXECUTION_LIVE_ENDPOINT_OR_FLAG_DETECTED")

    # 3. Circuit breaker / recovery review state
    status_str = str(risk_state.get("trading_status", "ACTIVE")).strip().upper()
    cb_ok = status_str in ("ACTIVE", "RECOVERY_APPROVED", "DEMO_ONLY_ACTIVE", "ACTIVE_AFTER_APPROVAL")
    gates["circuit_breaker"] = cb_ok
    if not cb_ok:
        reasons.append(f"CIRCUIT_BREAKER_NOT_REVIEWED:{status_str}")

    # 4. Explicit manual approval & fingerprint validity (required when coming from CB/recovery)
    needs_approval = (
        str(risk_state.get("circuit_breaker_tripped", "false")).strip().lower() == "true"
        or status_str in ("PAUSED", "RECOVERY_REVIEW", "RECOVERY_APPROVED", "DEMO_ONLY_ACTIVE", "ACTIVE_AFTER_APPROVAL")
    )
    if needs_approval:
        aid = str(risk_state.get("recovery_approval_id", "")).strip()
        op = str(risk_state.get("recovery_approved_by", "")).strip()
        stored_fp = str(risk_state.get("recovery_conditions_fingerprint", "")).strip()
        expected_fp = build_conditions_fingerprint(
            cfg.trading_mode, risk_state, model_report.active_model_version
        )
        approval_ok = bool(aid and op and stored_fp and stored_fp == expected_fp)
        if not (aid and op):
            reasons.append("MANUAL_APPROVAL_MISSING")
        elif stored_fp != expected_fp:
            reasons.append("MANUAL_APPROVAL_STALE_FINGERPRINT_MISMATCH")
    else:
        approval_ok = True
    gates["approval"] = approval_ok

    # 5. Model readiness
    model_ok = model_report.status == READY_FOR_DEMO
    gates["model"] = model_ok
    if not model_ok:
        reasons.extend(model_report.reasons)

    # 6. Risk limits
    gates["risk"] = bool(risk_limits_ok)
    if not risk_limits_ok:
        reasons.append("RISK_LIMITS_FAILED")

    # 7. Persistence integrity
    gates["persistence"] = bool(persistence_ok)
    if not persistence_ok:
        reasons.append("PERSISTENCE_NOT_VERIFIED")

    # 8. Market & model data validity
    gates["data"] = bool(market_data_ok)
    if not market_data_ok:
        reasons.append("MARKET_DATA_INVALID")

    if not env_ok or not exec_isolated:
        overall = BLOCKED
    elif all(gates.values()):
        overall = READY_FOR_DEMO
    else:
        overall = NOT_READY

    return DemoReadinessReport(
        status=overall,
        gates=gates,
        reasons=reasons,
        model_report=model_report,
        evaluated_at_utc=ts,
    )
