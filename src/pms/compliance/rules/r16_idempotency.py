"""R16: Order idempotency / duplicate order_id guard (INV-09)."""

from __future__ import annotations

from pms.compliance.context import GateEvaluationContext, RuleViolation


def check_r16(ctx: GateEvaluationContext) -> RuleViolation | None:
    """Reject replayed or duplicate order_id."""
    if ctx.order.order_id in ctx.seen_order_ids:
        return RuleViolation(
            rule_id="R16",
            reason=f"Duplicate order_id {ctx.order.order_id} rejected",
            unsuitable=False,
            repairable=False,
        )
    return None
