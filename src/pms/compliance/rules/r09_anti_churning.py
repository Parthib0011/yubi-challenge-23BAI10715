"""R09: Anti-churning (min notional, daily turnover, annual cost drag, cooldown)."""

from __future__ import annotations

from pms.compliance.context import GateEvaluationContext, RuleViolation
from pms.domain.enums import OrderIntent
from pms.domain.money import ZERO, compute_notional


def check_r09(ctx: GateEvaluationContext) -> RuleViolation | None:
    """Prevent excessive churning and cost drag while allowing CURE and FLOW trades."""
    if ctx.order.intent in (OrderIntent.CURE, OrderIntent.FLOW):
        return None

    price = ctx.market.prices.get(ctx.instrument.instrument_id, ZERO)
    if price <= ZERO:
        return None
    notional_dec = compute_notional(ctx.order.shares, price)
    notional = float(notional_dec)

    if notional_dec < ctx.rules.min_trade_notional_inr:
        return RuleViolation(
            rule_id="R09",
            reason=(
                f"Trade notional {notional_dec} < min {ctx.rules.min_trade_notional_inr}"
            ),
            unsuitable=False,
            repairable=False,
        )

    turnover_pct = (ctx.daily_turnover_used + notional) / max(ctx.pre_nav, 1.0)
    if turnover_pct > ctx.rules.max_daily_turnover_pct + 1e-9:
        return RuleViolation(
            rule_id="R09",
            reason=(
                f"Daily turnover {turnover_pct:.4f} > max {ctx.rules.max_daily_turnover_pct:.4f}"
            ),
            unsuitable=False,
            repairable=True,
        )

    annual_drag = (float(ctx.portfolio.ytd_costs) + ctx.est_fee) / max(
        float(ctx.portfolio.initial_nav), 1.0
    )
    if annual_drag > ctx.rules.max_annual_cost_drag_pct + 1e-9:
        return RuleViolation(
            rule_id="R09",
            reason=(
                f"Projected annual cost drag {annual_drag:.4f} > max "
                f"{ctx.rules.max_annual_cost_drag_pct:.4f}"
            ),
            unsuitable=False,
            repairable=True,
        )

    last_trade = ctx.portfolio.last_trade_day_by_instrument.get(ctx.instrument.instrument_id)
    if last_trade is not None:
        last_day, last_side = last_trade
        days_since = ctx.market.day - last_day
        if last_side != ctx.order.side and 0 <= days_since < ctx.rules.round_trip_cooldown_days:
            return RuleViolation(
                rule_id="R09",
                reason=(
                    f"Round-trip {last_side.value}->{ctx.order.side.value} within "
                    f"{days_since}d < {ctx.rules.round_trip_cooldown_days}d cooldown"
                ),
                unsuitable=False,
                repairable=False,
            )
    return None
