"""Client lifecycle helpers: flows, KYC freshness, re-profiling, and restrictions."""

from __future__ import annotations

from decimal import Decimal

from pms.domain.enums import RiskClass
from pms.domain.models import ClientProfile
from pms.domain.money import ZERO, round_cash
from pms.market.calendar import is_within_days

_DOWNGRADE_MAP: dict[RiskClass, RiskClass] = {
    RiskClass.AGGRESSIVE: RiskClass.GROWTH,
    RiskClass.GROWTH: RiskClass.BALANCED,
    RiskClass.BALANCED: RiskClass.MODERATE_CONSERVATIVE,
    RiskClass.MODERATE_CONSERVATIVE: RiskClass.CONSERVATIVE,
    RiskClass.CONSERVATIVE: RiskClass.CONSERVATIVE,
}


def scheduled_flow_on_day(client: ClientProfile, day: int) -> Decimal:
    """Sum all scheduled deposit/withdrawal cash flows occurring on `day`."""
    total = ZERO
    for flow_day, amount in client.monthly_flow_schedule:
        if flow_day == day:
            total = round_cash(total + amount)
    return total


def upcoming_withdrawals_within(
    client: ClientProfile,
    day: int,
    window_days: int = 30,
) -> Decimal:
    """Return total absolute value of scheduled withdrawals in [day, day + window_days]."""
    total = ZERO
    for flow_day, amount in client.monthly_flow_schedule:
        if amount < ZERO and is_within_days(day, flow_day, window_days):
            total = round_cash(total + (-amount))
    return total


def is_kyc_valid(client: ClientProfile, day: int) -> bool:
    """Return True if client's KYC/suitability profile is valid on `day`."""
    return day <= client.kyc_valid_until_day


def downgrade_risk_class(client: ClientProfile) -> ClientProfile:
    """Re-profile client one tier more conservative."""
    new_rc = _DOWNGRADE_MAP[client.risk_class]
    if new_rc == client.risk_class:
        return client
    return client.model_copy(update={"risk_class": new_rc})
