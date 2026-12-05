"""R08: Minimum credit quality floor by risk class."""

from __future__ import annotations

from pms.compliance.context import GateEvaluationContext, RuleViolation
from pms.domain.enums import CreditRating, OrderSide, rating_rank


def check_r08(ctx: GateEvaluationContext) -> RuleViolation | None:
    """Reject BUY orders below client's minimum credit rating (or defaulted D)."""
    if ctx.order.side == OrderSide.SELL:
        return None
    live_rating = ctx.market.credit_ratings.get(
        ctx.instrument.instrument_id, ctx.instrument.credit_rating
    )
    if live_rating == CreditRating.D:
        return RuleViolation(
            rule_id="R08",
            reason=f"{ctx.instrument.instrument_id} is in default (D)",
            unsuitable=True,
            repairable=False,
        )
    if rating_rank(live_rating) < rating_rank(ctx.policy.min_credit_rating):
        return RuleViolation(
            rule_id="R08",
            reason=(
                f"Rating {live_rating.value} < min {ctx.policy.min_credit_rating.value} "
                f"for {ctx.client.risk_class.value}"
            ),
            unsuitable=True,
            repairable=False,
        )
    return None
