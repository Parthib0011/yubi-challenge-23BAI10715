"""R04: Ex-ante portfolio volatility ceiling."""

from __future__ import annotations

from pms.compliance.context import GateEvaluationContext, RuleViolation
from pms.domain.enums import OrderIntent


def check_r04(ctx: GateEvaluationContext) -> RuleViolation | None:
    """Reject or repair trades that push ex-ante volatility above buffered ceiling."""
    if ctx.order.intent == OrderIntent.CURE:
        return None
    eff_vol_cap = ctx.policy.max_ex_ante_vol * ctx.rules.internal_buffer
    if ctx.post_vol > eff_vol_cap + 1e-9 and ctx.post_vol > ctx.pre_vol + 1e-9:
        return RuleViolation(
            rule_id="R04",
            reason=(
                f"Post-trade ex-ante vol {ctx.post_vol:.4f} > buffered ceiling "
                f"{eff_vol_cap:.4f}"
            ),
            unsuitable=False,
            repairable=True,
        )
    return None
