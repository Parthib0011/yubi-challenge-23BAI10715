"""R07: No leverage, no short selling, and no negative cash post-trade."""

from __future__ import annotations

from pms.compliance.context import GateEvaluationContext, RuleViolation
from pms.domain.enums import OrderSide


def check_r07(ctx: GateEvaluationContext) -> RuleViolation | None:
    """Enforce cash >= 0 post-trade (incl. fee/impact) and shares <= held shares on SELL."""
    if ctx.order.side == OrderSide.BUY:
        if ctx.post_cash < -1e-9:
            return RuleViolation(
                rule_id="R07",
                reason=f"Insufficient cash post-trade: {ctx.post_cash:.2f} < 0",
                unsuitable=False,
                repairable=True,
            )
    else:
        if ctx.order.shares > ctx.held_shares:
            return RuleViolation(
                rule_id="R07",
                reason=f"Short sell blocked: order {ctx.order.shares} > held {ctx.held_shares}",
                unsuitable=False,
                repairable=True,
            )
    return None
