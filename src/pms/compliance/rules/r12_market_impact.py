"""R12: Market-impact ADV participation cap."""

from __future__ import annotations

from pms.compliance.context import GateEvaluationContext, RuleViolation


def check_r12(ctx: GateEvaluationContext) -> RuleViolation | None:
    """Cap single-order size at configured fraction of instrument ADV."""
    adv = ctx.market.adv_shares.get(ctx.instrument.instrument_id, ctx.instrument.adv_shares)
    max_shares = int(adv * ctx.rules.max_adv_participation)
    if ctx.order.shares > max_shares:
        return RuleViolation(
            rule_id="R12",
            reason=f"Order shares {ctx.order.shares} > ADV cap {max_shares}",
            unsuitable=False,
            repairable=True,
        )
    return None
