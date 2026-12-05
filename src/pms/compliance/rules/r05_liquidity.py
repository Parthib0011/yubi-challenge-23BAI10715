"""R05: Liquidity floor (T+0/T+1 weight >= liquidity_need + upcoming 30d withdrawals)."""

from __future__ import annotations

from pms.compliance.context import GateEvaluationContext, RuleViolation


def check_r05(ctx: GateEvaluationContext) -> RuleViolation | None:
    """Ensure post-trade T+0/T+1 settleable liquidity covers liquidity need and 30d outflows."""
    nav = max(ctx.post_nav, 1.0)
    base_req = ctx.client.liquidity_need_pct + float(ctx.portfolio.upcoming_30d_withdrawals) / nav
    hard_floor = min(1.0, base_req)
    eff_floor = 1.0 if hard_floor >= 1.0 else min(1.0, hard_floor / ctx.rules.internal_buffer)

    if ctx.post_liquid_weight < eff_floor - 1e-9 and (
        ctx.post_liquid_weight < ctx.pre_liquid_weight - 1e-9
    ):
        return RuleViolation(
            rule_id="R05",
            reason=(
                f"Post-trade liquid weight {ctx.post_liquid_weight:.4f} < floor {eff_floor:.4f}"
            ),
            unsuitable=False,
            repairable=True,
        )
    return None
