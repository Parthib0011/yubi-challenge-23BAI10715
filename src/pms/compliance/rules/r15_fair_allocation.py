"""R15: Fair allocation / order-day & client binding check."""

from __future__ import annotations

from pms.compliance.context import GateEvaluationContext, RuleViolation


def check_r15(ctx: GateEvaluationContext) -> RuleViolation | None:
    """Ensure order belongs to target client and current trading day (no backdating)."""
    if ctx.order.client_id != ctx.client.client_id:
        return RuleViolation(
            rule_id="R15",
            reason=f"Order client {ctx.order.client_id} != portfolio client {ctx.client.client_id}",
            unsuitable=False,
            repairable=False,
        )
    if ctx.order.day != ctx.market.day:
        return RuleViolation(
            rule_id="R15",
            reason=f"Order day {ctx.order.day} != market day {ctx.market.day}",
            unsuitable=False,
            repairable=False,
        )
    return None
