"""Shared evaluation context and post-trade portfolio aggregate builder."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pms.clients.profiles import RiskClassPolicy, RulesConfig
from pms.domain.enums import AssetClass, OrderSide, SettlementType
from pms.domain.models import ClientProfile, Instrument, MarketSnapshot, Order, PortfolioSnapshot
from pms.domain.money import ZERO


@dataclass(frozen=True)
class RuleViolation:
    """Result of a single failed compliance rule check."""

    rule_id: str
    reason: str
    unsuitable: bool = False
    repairable: bool = False


@dataclass(frozen=True)
class PrecomputedPortfolioBase:
    """Cached pre-trade portfolio & market vectors reused across gate & repair steps."""

    prices_arr: NDArray[np.float64]
    pre_shares: NDArray[np.float64]
    pre_values: NDArray[np.float64]
    pre_cash: float
    pre_nav: float
    pre_weights: NDArray[np.float64]
    pre_vol: float
    pre_class_weights: dict[AssetClass, float]
    pre_issuer_weights: dict[str, float]
    pre_liquid_weight: float
    pre_cov_w: NDArray[np.float64] | None
    pre_var: float


@dataclass(frozen=True)
class GateEvaluationContext:
    """Pre-computed and post-trade metrics for evaluating an order in < 1 ms."""

    order: Order
    instrument: Instrument
    client: ClientProfile
    portfolio: PortfolioSnapshot
    market: MarketSnapshot
    rules: RulesConfig
    policy: RiskClassPolicy
    instruments_by_id: dict[str, Instrument]
    inst_to_idx: dict[str, int]
    cov_matrix: NDArray[np.float64] | None
    seen_order_ids: frozenset[str]
    daily_turnover_used: float
    est_fee: float
    pre_nav: float
    post_nav: float
    pre_weights: NDArray[np.float64]
    post_weights: NDArray[np.float64]
    pre_vol: float
    post_vol: float
    pre_class_weights: dict[AssetClass, float]
    post_class_weights: dict[AssetClass, float]
    pre_issuer_weights: dict[str, float]
    post_issuer_weights: dict[str, float]
    pre_liquid_weight: float
    post_liquid_weight: float
    held_shares: int
    post_cash: float


def estimate_order_fee(
    notional: float,
    spread_bps: float,
    shares: int,
    adv_shares: int,
    brokerage_bps: float = 2.0,
    statutory_bps: float = 3.0,
    impact_coeff: float = 0.15,
) -> float:
    """Estimate total transaction cost (half-spread + brokerage/statutory + sqrt impact)."""
    if notional <= 0.0 or shares <= 0:
        return 0.0
    half_spread = 0.5 * (spread_bps / 10_000.0)
    fixed_bps = (brokerage_bps + statutory_bps) / 10_000.0
    part = shares / max(1, adv_shares)
    impact = impact_coeff * float(np.sqrt(max(0.0, part))) * 0.01
    return notional * (half_spread + fixed_bps + impact)


def _portfolio_vol(
    weights: NDArray[np.float64],
    cov_matrix: NDArray[np.float64] | None,
    instruments: list[Instrument],
    market: MarketSnapshot,
) -> tuple[float, NDArray[np.float64] | None, float]:
    if cov_matrix is not None:
        cov_w = cov_matrix @ weights
        var = float(np.dot(weights, cov_w))
        return float(np.sqrt(max(0.0, var))), cov_w, var
    vols = np.array(
        [market.vol_sigma.get(inst.instrument_id, 0.015) * np.sqrt(252.0) for inst in instruments],
        dtype=np.float64,
    )
    var = float(np.sum((weights * vols) ** 2))
    return float(np.sqrt(max(0.0, var))), None, var


def precompute_portfolio_base(
    portfolio: PortfolioSnapshot,
    market: MarketSnapshot,
    inst_list: list[Instrument],
    inst_to_idx: dict[str, int],
    cov_matrix: NDArray[np.float64] | None = None,
    prices_arr: NDArray[np.float64] | None = None,
) -> PrecomputedPortfolioBase:
    """Compute pre-trade aggregates once for reuse across gate and repair steps."""
    n_inst = len(inst_list)
    if prices_arr is None:
        prices_arr = np.array(
            [max(0.0, float(market.prices.get(item.instrument_id, ZERO))) for item in inst_list],
            dtype=np.float64,
        )

    pre_shares = np.zeros(n_inst, dtype=np.float64)
    for inst_id, pos in portfolio.positions.items():
        if pos.shares > 0:
            idx = inst_to_idx.get(inst_id)
            if idx is not None:
                pre_shares[idx] = float(pos.shares)

    pre_values = pre_shares * prices_arr
    pre_cash = float(portfolio.cash)
    pre_nav = pre_cash + float(np.sum(pre_values))
    safe_pre_nav = max(pre_nav, 1e-9)
    pre_w = pre_values / safe_pre_nav

    pre_class: dict[AssetClass, float] = {
        AssetClass.LIQUID_FUND_CASH: max(0.0, pre_cash) / safe_pre_nav
    }
    pre_issuer: dict[str, float] = {}
    pre_liq = max(0.0, pre_cash) / safe_pre_nav

    for inst_id, pos in portfolio.positions.items():
        if pos.shares <= 0:
            continue
        idx = inst_to_idx.get(inst_id)
        if idx is None:
            continue
        w0 = float(pre_w[idx])
        if w0 == 0.0:
            continue
        item = inst_list[idx]
        pre_class[item.asset_class] = pre_class.get(item.asset_class, 0.0) + w0
        pre_issuer[item.issuer_id] = pre_issuer.get(item.issuer_id, 0.0) + w0
        if item.settlement in (SettlementType.T0, SettlementType.T1):
            pre_liq += w0

    pre_vol, pre_cov_w, pre_var = _portfolio_vol(pre_w, cov_matrix, inst_list, market)
    return PrecomputedPortfolioBase(
        prices_arr=prices_arr,
        pre_shares=pre_shares,
        pre_values=pre_values,
        pre_cash=pre_cash,
        pre_nav=pre_nav,
        pre_weights=pre_w,
        pre_vol=pre_vol,
        pre_class_weights=pre_class,
        pre_issuer_weights=pre_issuer,
        pre_liquid_weight=pre_liq,
        pre_cov_w=pre_cov_w,
        pre_var=pre_var,
    )


def build_evaluation_context(
    order: Order,
    portfolio: PortfolioSnapshot,
    client: ClientProfile,
    market: MarketSnapshot,
    rules: RulesConfig,
    instruments_by_id: dict[str, Instrument],
    inst_list: list[Instrument],
    inst_to_idx: dict[str, int],
    cov_matrix: NDArray[np.float64] | None = None,
    seen_order_ids: frozenset[str] = frozenset(),
    daily_turnover_used: float = 0.0,
    base: PrecomputedPortfolioBase | None = None,
) -> GateEvaluationContext:
    """Compute post-trade weights, NAV, issuer/class aggregates, and ex-ante vol incrementally."""
    if base is None:
        base = precompute_portfolio_base(
            portfolio=portfolio,
            market=market,
            inst_list=inst_list,
            inst_to_idx=inst_to_idx,
            cov_matrix=cov_matrix,
        )

    inst = instruments_by_id[order.instrument_id]
    policy = rules.risk_policies[client.risk_class]
    order_idx = inst_to_idx[order.instrument_id]
    order_price = float(base.prices_arr[order_idx])

    notional = float(order.shares) * order_price
    adv = market.adv_shares.get(order.instrument_id, inst.adv_shares)
    spread = market.bid_ask_bps.get(order.instrument_id, inst.bid_ask_bps)
    est_fee = estimate_order_fee(notional, spread, order.shares, adv)

    if order.side == OrderSide.BUY:
        delta_val = notional
        post_cash = base.pre_cash - (notional + est_fee)
    else:
        delta_val = -notional
        post_cash = base.pre_cash + (notional - est_fee)

    post_nav = base.pre_nav - est_fee
    safe_post_nav = max(post_nav, 1e-9)

    # Rescale pre_values -> post_weights in O(N) vector op, adjusting only order_idx
    inv_post_nav = 1.0 / safe_post_nav
    post_w = base.pre_values * inv_post_nav
    post_w[order_idx] = (float(base.pre_values[order_idx]) + delta_val) * inv_post_nav

    scale = base.pre_nav * inv_post_nav
    pre_cash_w = max(0.0, base.pre_cash) / max(base.pre_nav, 1e-9)
    post_cash_w = max(0.0, post_cash) * inv_post_nav

    # Update class/issuer/liquidity dicts by scaling and shifting only affected keys
    post_class: dict[AssetClass, float] = {
        ac: w * scale for ac, w in base.pre_class_weights.items()
    }
    # Replace scaled pre-cash contribution with post_cash contribution
    post_class[AssetClass.LIQUID_FUND_CASH] = (
        post_class.get(AssetClass.LIQUID_FUND_CASH, 0.0) - pre_cash_w * scale + post_cash_w
    )
    post_class[inst.asset_class] = post_class.get(inst.asset_class, 0.0) + delta_val * inv_post_nav

    post_issuer: dict[str, float] = {k: w * scale for k, w in base.pre_issuer_weights.items()}
    post_issuer[inst.issuer_id] = post_issuer.get(inst.issuer_id, 0.0) + delta_val * inv_post_nav

    post_liq = (base.pre_liquid_weight - pre_cash_w) * scale + post_cash_w
    if inst.settlement in (SettlementType.T0, SettlementType.T1):
        post_liq += delta_val * inv_post_nav

    if cov_matrix is not None:
        post_var = float(np.dot(post_w, cov_matrix @ post_w))
        post_vol = float(np.sqrt(max(0.0, post_var)))
    else:
        post_vol, _, _ = _portfolio_vol(post_w, None, inst_list, market)

    pos_held = portfolio.positions.get(order.instrument_id)
    held = pos_held.shares if pos_held is not None else 0

    return GateEvaluationContext(
        order=order,
        instrument=inst,
        client=client,
        portfolio=portfolio,
        market=market,
        rules=rules,
        policy=policy,
        instruments_by_id=instruments_by_id,
        inst_to_idx=inst_to_idx,
        cov_matrix=cov_matrix,
        seen_order_ids=seen_order_ids,
        daily_turnover_used=daily_turnover_used,
        est_fee=est_fee,
        pre_nav=base.pre_nav,
        post_nav=post_nav,
        pre_weights=base.pre_weights,
        post_weights=post_w,
        pre_vol=base.pre_vol,
        post_vol=post_vol,
        pre_class_weights=base.pre_class_weights,
        post_class_weights=post_class,
        pre_issuer_weights=base.pre_issuer_weights,
        post_issuer_weights=post_issuer,
        pre_liquid_weight=base.pre_liquid_weight,
        post_liquid_weight=post_liq,
        held_shares=held,
        post_cash=post_cash,
    )
