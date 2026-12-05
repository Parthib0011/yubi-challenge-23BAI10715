"""R01: Asset-class eligibility by client risk class."""

from __future__ import annotations

from pms.compliance.context import GateEvaluationContext, RuleViolation
from pms.domain.enums import OrderSide


def check_r01(ctx: GateEvaluationContext) -> RuleViolation | None:
    """Reject BUY orders for asset classes ineligible under client's risk policy."""
    if ctx.order.side == OrderSide.SELL:
        return None
    if ctx.instrument.asset_class not in ctx.policy.allowed_asset_classes:
        return RuleViolation(
            rule_id="R01",
            reason=(
                f"Asset class {ctx.instrument.asset_class.value} ineligible for "
                f"{ctx.client.risk_class.value}"
            ),
            unsuitable=True,
            repairable=False,
        )
    if ctx.instrument.is_leveraged and ctx.client.risk_class.value != "AGGRESSIVE":
        return RuleViolation(
            rule_id="R01",
            reason="Leveraged instruments banned for non-AGGRESSIVE clients",
            unsuitable=True,
            repairable=False,
        )
    return None
