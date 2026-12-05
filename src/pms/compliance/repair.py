"""Deterministic projection/repair of infeasible order sizes to nearest feasible integer shares."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from pms.clients.profiles import RulesConfig
from pms.compliance.context import (
    GateEvaluationContext,
    PrecomputedPortfolioBase,
    RuleViolation,
    build_evaluation_context,
)
from pms.compliance.rules import ALL_RULES
from pms.domain.enums import OrderIntent, OrderSide
from pms.domain.models import ClientProfile, Instrument, MarketSnapshot, Order, PortfolioSnapshot
from pms.domain.money import ZERO


def evaluate_all_rules(ctx: GateEvaluationContext) -> tuple[RuleViolation, ...]:
    """Run every rule R01-R16 purely against the context and return all violations."""
    violations: list[RuleViolation] = []
    for check in ALL_RULES:
        v = check(ctx)
        if v is not None:
            violations.append(v)
    return tuple(violations)


def _analytical_upper_bound(
    order: Order,
    portfolio: PortfolioSnapshot,
    market: MarketSnapshot,
    inst: Instrument,
    rules: RulesConfig,
) -> int:
    hi = order.shares - 1
    adv = market.adv_shares.get(inst.instrument_id, inst.adv_shares)
    adv_cap = int(adv * rules.max_adv_participation)
    hi = min(hi, adv_cap)

    if order.side == OrderSide.SELL:
        pos = portfolio.positions.get(inst.instrument_id)
        held = pos.shares if pos is not None else 0
        hi = min(hi, held)
    else:
        price = float(market.prices.get(inst.instrument_id, ZERO))
        if price <= 0.0:
            return 0
        # Conservative fee buffer when bounding affordable shares
        max_afford = int(float(portfolio.cash) / (price * 1.005))
        hi = min(hi, max_afford)
    return max(0, hi)


def repair_order(
    order: Order,
    portfolio: PortfolioSnapshot,
    client: ClientProfile,
    market: MarketSnapshot,
    rules: RulesConfig,
    instruments_by_id: dict[str, Instrument],
    inst_list: list[Instrument],
    inst_to_idx: dict[str, int],
    cov_matrix: NDArray[np.float64] | None,
    seen_order_ids: frozenset[str],
    daily_turnover_used: float,
    base: PrecomputedPortfolioBase | None = None,
) -> Order | None:
    """Project an order with quantitative violations to the largest feasible share count >= 1."""
    inst = instruments_by_id[order.instrument_id]
    hi = _analytical_upper_bound(order, portfolio, market, inst, rules)
    if hi < 1:
        return None

    price = float(market.prices.get(inst.instrument_id, ZERO))
    if price <= 0.0:
        return None

    lo = 1
    if order.intent not in (OrderIntent.CURE, OrderIntent.FLOW):
        lo = max(1, math.ceil(float(rules.min_trade_notional_inr) / price))

    if lo > hi:
        return None

    best_shares: int | None = None
    left, right = lo, hi
    while left <= right:
        mid = (left + right) // 2
        candidate = order.model_copy(update={"shares": mid})
        ctx = build_evaluation_context(
            order=candidate,
            portfolio=portfolio,
            client=client,
            market=market,
            rules=rules,
            instruments_by_id=instruments_by_id,
            inst_list=inst_list,
            inst_to_idx=inst_to_idx,
            cov_matrix=cov_matrix,
            seen_order_ids=seen_order_ids,
            daily_turnover_used=daily_turnover_used,
            base=base,
        )
        violations = evaluate_all_rules(ctx)
        if not violations:
            best_shares = mid
            left = mid + 1
        else:
            right = mid - 1

    if best_shares is None:
        return None
    return order.model_copy(update={"shares": best_shares})
