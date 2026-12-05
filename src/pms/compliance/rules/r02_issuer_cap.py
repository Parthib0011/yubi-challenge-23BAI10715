"""R02: Single-issuer concentration cap (with 90% internal buffer)."""

from __future__ import annotations

from pms.compliance.context import GateEvaluationContext, RuleViolation
from pms.domain.enums import AssetClass, OrderSide


def check_r02(ctx: GateEvaluationContext) -> RuleViolation | None:
    """Enforce single-issuer concentration limit on post-trade corporate/equity exposures.

    Sovereign GOVT_BOND (ISS_SOV) and LIQUID_FUND_CASH cash equivalents are exempt from
    corporate single-issuer concentration caps so conservative/100%-liquidity portfolios
    remain feasible under R03 and R05.
    """
    if ctx.order.side == OrderSide.SELL:
        return None
    if ctx.instrument.asset_class in (AssetClass.GOVT_BOND, AssetClass.LIQUID_FUND_CASH):
        return None

    issuer = ctx.instrument.issuer_id
    hard_cap = ctx.policy.max_single_issuer_pct
    if ctx.client.max_single_issuer_pct is not None:
        hard_cap = min(hard_cap, ctx.client.max_single_issuer_pct)
    eff_cap = hard_cap * ctx.rules.internal_buffer

    pre_w = ctx.pre_issuer_weights.get(issuer, 0.0)
    post_w = ctx.post_issuer_weights.get(issuer, 0.0)
    if post_w > eff_cap + 1e-9 and post_w > pre_w + 1e-9:
        return RuleViolation(
            rule_id="R02",
            reason=f"Issuer {issuer} post-trade weight {post_w:.4f} > cap {eff_cap:.4f}",
            unsuitable=False,
            repairable=True,
        )
    return None
