"""R11: KYC and suitability freshness."""

from __future__ import annotations

from pms.compliance.context import GateEvaluationContext, RuleViolation
from pms.domain.enums import OrderSide


def check_r11(ctx: GateEvaluationContext) -> RuleViolation | None:
    """When KYC is expired/stale, allow risk-reducing SELLs only and reject BUYs."""
    if ctx.market.day > ctx.client.kyc_valid_until_day and ctx.order.side == OrderSide.BUY:
        return RuleViolation(
            rule_id="R11",
            reason=(
                f"Stale KYC (expired day {ctx.client.kyc_valid_until_day} < {ctx.market.day}): "
                "BUY blocked"
            ),
            unsuitable=True,
            repairable=False,
        )
    return None
