"""Risk-class constraint policy loader driven by config/rules.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from pms.domain.enums import AssetClass, CreditRating, RiskClass
from pms.domain.money import round_cash


@dataclass(frozen=True)
class RiskClassPolicy:
    """Regulatory and strategic limits for a single risk class."""

    risk_class: RiskClass
    allowed_asset_classes: frozenset[AssetClass]
    max_single_issuer_pct: float
    max_ex_ante_vol: float
    min_credit_rating: CreditRating
    asset_class_bands: dict[AssetClass, tuple[float, float]]


@dataclass(frozen=True)
class RulesConfig:
    """Full compliance rule configuration loaded from config/rules.yaml."""

    rules_version: str
    internal_buffer: float
    min_trade_notional_inr: Decimal
    max_daily_turnover_pct: float
    max_annual_cost_drag_pct: float
    round_trip_cooldown_days: int
    horizon_tolerance_days: int
    max_adv_participation: float
    max_price_jump_sigma: float
    max_stale_days: int
    max_price_band_pct: float
    risk_policies: dict[RiskClass, RiskClassPolicy]


def load_rules_config(path: Path = Path("config/rules.yaml")) -> RulesConfig:
    """Load and validate compliance rules and risk-class policies from YAML."""
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    anti = raw["anti_churn"]
    horizon = raw["horizon"]
    impact = raw["market_impact"]
    dq = raw["data_quality"]
    exe = raw["execution"]

    policies: dict[RiskClass, RiskClassPolicy] = {}
    for rc_name, rc_cfg in raw["risk_classes"].items():
        rc = RiskClass(rc_name)
        allowed = frozenset(AssetClass(ac) for ac in rc_cfg["allowed_asset_classes"])
        bands = {
            AssetClass(ac): (float(bounds[0]), float(bounds[1]))
            for ac, bounds in rc_cfg["asset_class_bands"].items()
        }
        policies[rc] = RiskClassPolicy(
            risk_class=rc,
            allowed_asset_classes=allowed,
            max_single_issuer_pct=float(rc_cfg["max_single_issuer_pct"]),
            max_ex_ante_vol=float(rc_cfg["max_ex_ante_vol"]),
            min_credit_rating=CreditRating(rc_cfg["min_credit_rating"]),
            asset_class_bands=bands,
        )

    return RulesConfig(
        rules_version=str(raw["rules_version"]),
        internal_buffer=float(raw["internal_buffer"]),
        min_trade_notional_inr=round_cash(str(anti["min_trade_notional_inr"])),
        max_daily_turnover_pct=float(anti["max_daily_turnover_pct"]),
        max_annual_cost_drag_pct=float(anti["max_annual_cost_drag_pct"]),
        round_trip_cooldown_days=int(anti["round_trip_cooldown_days"]),
        horizon_tolerance_days=int(horizon["tolerance_days"]),
        max_adv_participation=float(impact["max_adv_participation"]),
        max_price_jump_sigma=float(dq["max_price_jump_sigma"]),
        max_stale_days=int(dq["max_stale_days"]),
        max_price_band_pct=float(exe["max_price_band_pct"]),
        risk_policies=policies,
    )


def default_benchmark_mix(risk_class: RiskClass) -> dict[AssetClass, float]:
    """Return strategic benchmark asset-class mix for each risk class."""
    mixes: dict[RiskClass, dict[AssetClass, float]] = {
        RiskClass.CONSERVATIVE: {
            AssetClass.LARGE_CAP_EQUITY: 0.15,
            AssetClass.GOVT_BOND: 0.45,
            AssetClass.CORP_BOND_IG: 0.25,
            AssetClass.GOLD_ETF: 0.05,
            AssetClass.LIQUID_FUND_CASH: 0.10,
        },
        RiskClass.MODERATE_CONSERVATIVE: {
            AssetClass.LARGE_CAP_EQUITY: 0.25,
            AssetClass.INTL_EQUITY: 0.05,
            AssetClass.GOVT_BOND: 0.35,
            AssetClass.CORP_BOND_IG: 0.20,
            AssetClass.GOLD_ETF: 0.05,
            AssetClass.LIQUID_FUND_CASH: 0.10,
        },
        RiskClass.BALANCED: {
            AssetClass.LARGE_CAP_EQUITY: 0.35,
            AssetClass.MID_SMALL_CAP_EQUITY: 0.10,
            AssetClass.INTL_EQUITY: 0.10,
            AssetClass.GOVT_BOND: 0.20,
            AssetClass.CORP_BOND_IG: 0.15,
            AssetClass.GOLD_ETF: 0.05,
            AssetClass.LIQUID_FUND_CASH: 0.05,
        },
        RiskClass.GROWTH: {
            AssetClass.LARGE_CAP_EQUITY: 0.40,
            AssetClass.MID_SMALL_CAP_EQUITY: 0.20,
            AssetClass.INTL_EQUITY: 0.15,
            AssetClass.GOVT_BOND: 0.10,
            AssetClass.CORP_BOND_IG: 0.05,
            AssetClass.REIT: 0.05,
            AssetClass.LIQUID_FUND_CASH: 0.05,
        },
        RiskClass.AGGRESSIVE: {
            AssetClass.LARGE_CAP_EQUITY: 0.45,
            AssetClass.MID_SMALL_CAP_EQUITY: 0.25,
            AssetClass.INTL_EQUITY: 0.15,
            AssetClass.CORP_BOND_HY: 0.05,
            AssetClass.REIT: 0.05,
            AssetClass.LIQUID_FUND_CASH: 0.05,
        },
    }
    return mixes[risk_class]
