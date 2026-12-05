"""R06: Restricted list and ESG exclusions (time-varying)."""

from __future__ import annotations

from pms.compliance.context import GateEvaluationContext, RuleViolation
from pms.domain.enums import OrderSide


def check_r06(ctx: GateEvaluationContext) -> RuleViolation | None:
    """Reject BUY orders for restricted or ESG-excluded securities; allow SELL cures."""
    if ctx.order.side == OrderSide.SELL:
        return None
    inst = ctx.instrument
    if inst.instrument_id in ctx.market.restricted_instruments:
        return RuleViolation(
            rule_id="R06",
            reason=f"{inst.instrument_id} is on market restricted list",
            unsuitable=True,
            repairable=False,
        )
    if inst.instrument_id in ctx.portfolio.restricted_instruments:
        return RuleViolation(
            rule_id="R06",
            reason=f"{inst.instrument_id} is on portfolio restricted list",
            unsuitable=True,
            repairable=False,
        )
    if inst.issuer_id in ctx.client.restricted_issuers:
        return RuleViolation(
            rule_id="R06",
            reason=f"Issuer {inst.issuer_id} is restricted for client {ctx.client.client_id}",
            unsuitable=True,
            repairable=False,
        )
    if inst.sector in ctx.client.esg_exclusions or (
        "NON_ESG" in ctx.client.esg_exclusions and not inst.esg_flag
    ):
        return RuleViolation(
            rule_id="R06",
            reason=f"Sector/ESG exclusion breached by {inst.instrument_id} ({inst.sector})",
            unsuitable=True,
            repairable=False,
        )
    return None
