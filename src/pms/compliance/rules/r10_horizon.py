"""R10: Bond horizon matching."""

from __future__ import annotations

from pms.compliance.context import GateEvaluationContext, RuleViolation
from pms.domain.enums import OrderSide


def check_r10(ctx: GateEvaluationContext) -> RuleViolation | None:
    """Reject BUY orders for bonds maturing past client investment horizon + tolerance."""
    if ctx.order.side == OrderSide.SELL or ctx.instrument.maturity_days <= 0:
        return None
    max_days = ctx.client.horizon_years * 365.0 + float(ctx.rules.horizon_tolerance_days)
    if float(ctx.instrument.maturity_days) > max_days:
        return RuleViolation(
            rule_id="R10",
            reason=(
                f"Maturity {ctx.instrument.maturity_days}d > client horizon limit {max_days:.0f}d"
            ),
            unsuitable=True,
            repairable=False,
        )
    return None
