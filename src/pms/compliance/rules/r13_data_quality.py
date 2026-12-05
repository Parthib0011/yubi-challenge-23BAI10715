"""R13: Market data-quality gate (NaN, non-positive, stale, extreme jump)."""

from __future__ import annotations

import math

from pms.compliance.context import GateEvaluationContext, RuleViolation
from pms.domain.money import ZERO


def check_r13(ctx: GateEvaluationContext) -> RuleViolation | None:
    """Reject trading when price feed is missing, NaN, <=0, stale, or an unconfirmed >N-sigma jump."""  # noqa: E501
    inst_id = ctx.instrument.instrument_id
    if inst_id not in ctx.market.prices:
        return RuleViolation(
            rule_id="R13",
            reason=f"Missing market price for {inst_id}",
            unsuitable=False,
            repairable=False,
        )

    raw_p = ctx.market.raw_prices.get(inst_id)
    if raw_p is not None and (not math.isfinite(raw_p) or raw_p <= 0.0):
        return RuleViolation(
            rule_id="R13",
            reason=f"Invalid raw price {raw_p} for {inst_id}",
            unsuitable=False,
            repairable=False,
        )

    price = ctx.market.prices[inst_id]
    if price <= ZERO:
        return RuleViolation(
            rule_id="R13",
            reason=f"Non-positive price {price} for {inst_id}",
            unsuitable=False,
            repairable=False,
        )

    stale = ctx.market.stale_days.get(inst_id, 0)
    if stale > ctx.rules.max_stale_days:
        return RuleViolation(
            rule_id="R13",
            reason=f"Stale price for {inst_id}: {stale}d > {ctx.rules.max_stale_days}d",
            unsuitable=False,
            repairable=False,
        )

    prev = ctx.market.prev_prices.get(inst_id, price)
    if prev > ZERO:
        ret = abs(float(price - prev)) / float(prev)
        sigma = max(0.005, ctx.market.vol_sigma.get(inst_id, 0.015))
        if ret > ctx.rules.max_price_jump_sigma * sigma:
            return RuleViolation(
                rule_id="R13",
                reason=(
                    f"Anomalous jump {ret:.2%} > {ctx.rules.max_price_jump_sigma} sigma "
                    f"({sigma:.2%}) for {inst_id}"
                ),
                unsuitable=False,
                repairable=False,
            )
    return None
