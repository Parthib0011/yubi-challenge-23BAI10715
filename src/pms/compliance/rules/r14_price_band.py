"""R14: Best-execution limit price band."""

from __future__ import annotations

from pms.compliance.context import GateEvaluationContext, RuleViolation
from pms.domain.enums import OrderType
from pms.domain.money import ZERO


def check_r14(ctx: GateEvaluationContext) -> RuleViolation | None:
    """Require LIMIT orders to stay within configured percentage band of reference price."""
    if ctx.order.order_type != OrderType.LIMIT:
        return None
    if ctx.order.limit_price is None:
        return RuleViolation(
            rule_id="R14",
            reason="LIMIT order missing limit_price",
            unsuitable=False,
            repairable=False,
        )
    ref = ctx.market.prices.get(ctx.instrument.instrument_id, ZERO)
    if ref <= ZERO:
        return None
    dev = abs(float(ctx.order.limit_price - ref)) / float(ref)
    if dev > ctx.rules.max_price_band_pct + 1e-9:
        return RuleViolation(
            rule_id="R14",
            reason=(
                f"Limit price {ctx.order.limit_price} deviates {dev:.2%} > band "
                f"{ctx.rules.max_price_band_pct:.2%} from ref {ref}"
            ),
            unsuitable=False,
            repairable=False,
        )
    return None
