"""R03: Asset-class min/max strategic bands."""

from __future__ import annotations

from pms.compliance.context import GateEvaluationContext, RuleViolation
from pms.domain.enums import AssetClass, OrderIntent, OrderSide


def check_r03(ctx: GateEvaluationContext) -> RuleViolation | None:
    """Verify post-trade asset-class weights stay within (or move toward) strategic bands."""
    ac = ctx.instrument.asset_class
    band = ctx.policy.asset_class_bands.get(ac)
    if band is None:
        if ctx.order.side == OrderSide.SELL:
            return None
        return RuleViolation(
            rule_id="R03",
            reason=f"No strategic band defined for {ac.value} in {ctx.client.risk_class.value}",
            unsuitable=True,
            repairable=False,
        )

    min_w, max_w = band
    eff_max = max_w if ac == AssetClass.LIQUID_FUND_CASH else max_w * ctx.rules.internal_buffer
    pre_w = ctx.pre_class_weights.get(ac, 0.0)
    post_w = ctx.post_class_weights.get(ac, 0.0)

    if ctx.order.side == OrderSide.BUY:
        if post_w > eff_max + 1e-9 and post_w > pre_w + 1e-9:
            return RuleViolation(
                rule_id="R03",
                reason=f"{ac.value} post-trade weight {post_w:.4f} > band max {eff_max:.4f}",
                unsuitable=False,
                repairable=True,
            )
    elif (
        ctx.order.intent not in (OrderIntent.CURE, OrderIntent.FLOW)
        and post_w < min_w - 1e-9
        and post_w < pre_w - 1e-9
    ):
        return RuleViolation(
            rule_id="R03",
            reason=f"{ac.value} post-trade weight {post_w:.4f} < band min {min_w:.4f}",
            unsuitable=False,
            repairable=True,
        )
    return None
